import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from . import config as C
from . import metrics as M


def _stationary_boot_1d(x: np.ndarray, B: int, avg_block_len: int, rng: np.random.Generator) -> np.ndarray:
    T = len(x)
    p = 1.0 / avg_block_len
    idx = np.empty((B, T), dtype=np.int32)
    idx[:, 0] = rng.integers(0, T, size=B)
    resets = rng.random((B, T - 1)) < p
    jumps = rng.integers(0, T, size=(B, T - 1))
    for t in range(1, T):
        idx[:, t] = np.where(resets[:, t - 1], jumps[:, t - 1], (idx[:, t - 1] + 1) % T)
    return x[idx]


def _bootstrap_diff_in_means_h4(r_show: np.ndarray, r_post: np.ndarray,
                                B: int = 5000, block_len: int = 5,
                                seed: int = 42) -> tuple:
    n1, n2 = len(r_show), len(r_post)
    if n1 < 5 or n2 < 5:
        return np.nan, np.nan, np.nan

    m1, m2 = float(r_show.mean()), float(r_post.mean())
    diff_obs = m1 - m2
    rng = np.random.default_rng(seed)

    x1_c = r_show - m1
    x2_c = r_post - m2
    b1 = _stationary_boot_1d(x1_c, B, min(block_len, max(1, n1 // 2)), rng).mean(axis=1)
    b2 = _stationary_boot_1d(x2_c, B, min(block_len, max(1, n2 // 2)), rng).mean(axis=1)
    diff_null = b1 - b2

    p_one = float((1.0 + np.sum(diff_null >= diff_obs)) / (B + 1.0))
    p_two = float((1.0 + np.sum(np.abs(diff_null) >= abs(diff_obs))) / (B + 1.0))
    return diff_obs * 10000.0, p_one, p_two


def _pooled_bootstrap_h4(pairs: list, B: int = 5000, block_len: int = 5, seed: int = 999) -> tuple:
    """Equal-weighted pooled H4 test across all valid (r_show, r_post) video pairs."""
    valid = [(r1, r2) for (r1, r2) in pairs if len(r1) >= 5 and len(r2) >= 5]
    if not valid:
        return np.nan, np.nan, np.nan

    rng = np.random.default_rng(seed)
    obs_diffs = []
    null_sum = np.zeros(B, dtype=float)
    for r1, r2 in valid:
        m1, m2 = float(r1.mean()), float(r2.mean())
        obs_diffs.append(m1 - m2)
        b1 = _stationary_boot_1d(r1 - m1, B, min(block_len, max(1, len(r1) // 2)), rng).mean(axis=1)
        b2 = _stationary_boot_1d(r2 - m2, B, min(block_len, max(1, len(r2) // 2)), rng).mean(axis=1)
        null_sum += (b1 - b2)

    diff_obs = float(np.mean(obs_diffs))
    diff_null = null_sum / len(valid)
    p_one = float((1.0 + np.sum(diff_null >= diff_obs)) / (B + 1.0))
    p_two = float((1.0 + np.sum(np.abs(diff_null) >= abs(diff_obs))) / (B + 1.0))
    return diff_obs * 10000.0, p_one, p_two


def _window_stats(res, tbill_daily: pd.Series, start=None, end=None, capital: float = C.CAPITAL) -> dict:
    p = M.perf(res, tbill_daily=tbill_daily, start=start, end=end, capital=capital)
    if not p:
        return dict(days=0, trades=0, cagr_gross=np.nan, cagr_net=np.nan,
                    tbill_cagr=np.nan, cagr_excess_tbill=np.nan,
                    sharpe_net=np.nan, max_dd_net=np.nan,
                    mean_daily_net=np.nan, r_net_arr=np.array([]))

    idx = res.daily_net.index
    rf = tbill_daily.reindex(idx).ffill().bfill()
    margin = getattr(res, "daily_margin", pd.Series(0.0, index=idx))
    fully_inv = getattr(res, "fully_invested", False)
    eq_net = M.compound_equity(res.daily_net, margin, rf, capital, fully_inv)
    r_net = M.daily_returns_from_equity(eq_net, capital)

    mask = pd.Series(True, index=idx)
    if start is not None:
        mask &= (idx >= pd.Timestamp(start))
    if end is not None:
        mask &= (idx <= pd.Timestamp(end))
    sub_r = r_net.loc[mask].to_numpy(dtype=float)

    return dict(
        days=len(sub_r),
        trades=p["trades"],
        cagr_gross=p["cagr_gross"],
        cagr_net=p["cagr_net"],
        tbill_cagr=p["tbill_cagr"],
        cagr_excess_tbill=p["cagr_excess_tbill"],
        sharpe_net=p["sharpe_net"],
        max_dd_net=p["max_dd_net"],
        mean_daily_net=float(sub_r.mean()) if len(sub_r) else np.nan,
        r_net_arr=sub_r,
    )


def run_h4_and_gap_decomposition(
    results: list,
    tbill_daily: pd.Series,
    meta_path: str,
    B: int = 5000,
    block_len: int = 5,
    seed: int = 42,
) -> tuple:
    meta = pd.read_csv(meta_path)
    res_map = {r.name: r for r in results}
    h4_rows = []
    gap_rows = []
    pooled_show_post = []
    pooled_pre_post = []

    for k, row in meta.iterrows():
        strat = str(row["strategy"]).strip()
        if strat not in res_map:
            continue
        res = res_map[strat]
        idx = res.daily_net.index
        sample_start, sample_end = idx[0], idx[-1]

        creator = row.get("creator", "")
        fidelity = row.get("fidelity", "") if pd.notna(row.get("fidelity", np.nan)) else ""
        claimed_pct = float(row["claimed_annual_return_pct"]) if pd.notna(row.get("claimed_annual_return_pct")) and str(row.get("claimed_annual_return_pct")).strip() else np.nan
        pub_dt = pd.to_datetime(row["pub_date"]) if pd.notna(row.get("pub_date")) and str(row.get("pub_date")).strip() else pd.NaT
        show_s = pd.to_datetime(row["showcase_start"]) if pd.notna(row.get("showcase_start")) and str(row.get("showcase_start")).strip() else pd.NaT
        show_e = pd.to_datetime(row["showcase_end"]) if pd.notna(row.get("showcase_end")) and str(row.get("showcase_end")).strip() else pd.NaT
        cap_base = float(row["claimed_capital_base"]) if pd.notna(row.get("claimed_capital_base")) and str(row.get("claimed_capital_base")).strip() else np.nan

        full_std = _window_stats(res, tbill_daily, capital=C.CAPITAL)

        show_in_sample = pd.notna(show_s) and pd.notna(show_e) and (show_e >= sample_start) and (show_s <= sample_end)
        if show_in_sample:
            show_stats = _window_stats(res, tbill_daily, start=max(show_s, sample_start),
                                       end=min(show_e, sample_end), capital=C.CAPITAL)
        else:
            show_stats = dict(days=0, trades=0, cagr_gross=np.nan, cagr_net=np.nan,
                              tbill_cagr=np.nan, cagr_excess_tbill=np.nan,
                              sharpe_net=np.nan, max_dd_net=np.nan, mean_daily_net=np.nan,
                              r_net_arr=np.array([]))

        post_in_sample = pd.notna(pub_dt) and (pub_dt < sample_end)
        if post_in_sample:
            post_stats = _window_stats(res, tbill_daily, start=pub_dt + pd.Timedelta(days=1),
                                       end=sample_end, capital=C.CAPITAL)
        else:
            post_stats = dict(days=0, trades=0, cagr_gross=np.nan, cagr_net=np.nan,
                              tbill_cagr=np.nan, cagr_excess_tbill=np.nan,
                              sharpe_net=np.nan, max_dd_net=np.nan, mean_daily_net=np.nan,
                              r_net_arr=np.array([]))

        pre_in_sample = pd.notna(pub_dt) and (pub_dt >= sample_start)
        if pre_in_sample:
            pre_stats = _window_stats(res, tbill_daily, start=sample_start,
                                      end=min(pub_dt, sample_end), capital=C.CAPITAL)
        else:
            pre_stats = dict(days=0, trades=0, cagr_gross=np.nan, cagr_net=np.nan,
                             tbill_cagr=np.nan, cagr_excess_tbill=np.nan,
                             sharpe_net=np.nan, max_dd_net=np.nan, mean_daily_net=np.nan,
                             r_net_arr=np.array([]))

        diff_bps, p_one, p_two = _bootstrap_diff_in_means_h4(
            show_stats["r_net_arr"], post_stats["r_net_arr"],
            B=B, block_len=block_len, seed=seed + k
        )
        pre_post_bps, pre_post_p1, _ = _bootstrap_diff_in_means_h4(
            pre_stats["r_net_arr"], post_stats["r_net_arr"],
            B=B, block_len=block_len, seed=seed + 100 + k
        )

        if not post_in_sample:
            status = "pub_date_after_sample_end"
        elif not show_in_sample:
            status = "showcase_window_outside_sample"
        elif show_stats["days"] < 5:
            status = "showcase_window_too_short"
        else:
            status = "ok"
            pooled_show_post.append((show_stats["r_net_arr"], post_stats["r_net_arr"]))
            pooled_pre_post.append((pre_stats["r_net_arr"], post_stats["r_net_arr"]))

        h4_rows.append(dict(
            strategy=strat,
            creator=creator,
            fidelity=fidelity,
            pub_date=pub_dt.strftime("%Y-%m-%d") if pd.notna(pub_dt) else "",
            showcase_start=show_s.strftime("%Y-%m-%d") if pd.notna(show_s) else "",
            showcase_end=show_e.strftime("%Y-%m-%d") if pd.notna(show_e) else "",
            status=status,
            showcase_days=show_stats["days"],
            showcase_cagr_net_pct=show_stats["cagr_net"] * 100.0 if pd.notna(show_stats["cagr_net"]) else np.nan,
            showcase_cagr_excess_tbill_pct=show_stats["cagr_excess_tbill"] * 100.0 if pd.notna(show_stats["cagr_excess_tbill"]) else np.nan,
            showcase_sharpe=show_stats["sharpe_net"],
            showcase_mean_daily_bps=show_stats["mean_daily_net"] * 10000.0 if pd.notna(show_stats["mean_daily_net"]) else np.nan,
            post_days=post_stats["days"],
            post_cagr_net_pct=post_stats["cagr_net"] * 100.0 if pd.notna(post_stats["cagr_net"]) else np.nan,
            post_cagr_excess_tbill_pct=post_stats["cagr_excess_tbill"] * 100.0 if pd.notna(post_stats["cagr_excess_tbill"]) else np.nan,
            post_sharpe=post_stats["sharpe_net"],
            post_mean_daily_bps=post_stats["mean_daily_net"] * 10000.0 if pd.notna(post_stats["mean_daily_net"]) else np.nan,
            diff_show_minus_post_bps=diff_bps,
            h4_pval_one_sided=p_one,
            h4_pval_two_sided=p_two,
            pre_pub_cagr_net_pct=pre_stats["cagr_net"] * 100.0 if pd.notna(pre_stats["cagr_net"]) else np.nan,
            pre_minus_post_bps=pre_post_bps,
            pre_vs_post_pval_one_sided=pre_post_p1,
        ))

        if pd.notna(claimed_pct):
            r_full_net = full_std["cagr_net"] * 100.0
            r_full_gross = full_std["cagr_gross"] * 100.0
            part_costs = r_full_gross - r_full_net

            active_m = res.daily_margin[res.daily_margin > 0]
            avg_margin = float(active_m.mean()) if len(active_m) > 0 else float(C.CAPITAL)
            ref_base = cap_base if (pd.notna(cap_base) and 0 < cap_base < C.CAPITAL) else avg_margin
            full_on_base = _window_stats(res, tbill_daily, capital=ref_base)
            r_full_gross_base = full_on_base["cagr_gross"] * 100.0 if pd.notna(full_on_base["cagr_gross"]) else np.nan
            part_base = (r_full_gross_base - r_full_gross) if pd.notna(r_full_gross_base) else np.nan

            if show_in_sample and show_stats["days"] >= 5:
                show_on_base = _window_stats(res, tbill_daily, start=max(show_s, sample_start),
                                             end=min(show_e, sample_end), capital=ref_base)
                r_show_gross_base = show_on_base["cagr_gross"] * 100.0 if pd.notna(show_on_base["cagr_gross"]) else np.nan
                part_window = (r_show_gross_base - r_full_gross_base) if (pd.notna(r_show_gross_base) and pd.notna(r_full_gross_base)) else np.nan
            else:
                part_window = np.nan

            total_gap = claimed_pct - r_full_net
            explained = part_costs + (0.0 if pd.isna(part_base) else part_base) + (0.0 if pd.isna(part_window) else part_window)
            residual = total_gap - explained

            gap_rows.append(dict(
                strategy=strat,
                creator=creator,
                fidelity=fidelity,
                claimed_annual_return_pct=claimed_pct,
                replicated_net_cagr_pct=r_full_net,
                replicated_excess_tbill_pct=full_std["cagr_excess_tbill"] * 100.0,
                total_gap_pp=total_gap,
                part1_return_base_pp=part_base,
                part2_omitted_costs_pp=part_costs,
                part3_window_selection_pp=part_window,
                residual_extrapolation_or_discretion_pp=residual,
                ref_capital_base_inr=ref_base,
                avg_active_margin_inr=avg_margin,
                stated_capital_base_note=row.get("capital_base_note", ""),
            ))

    # Append equal-weighted pooled H4 row across all valid videos
    if len(pooled_show_post) >= 2:
        p_diff, p_p1, p_p2 = _pooled_bootstrap_h4(pooled_show_post, B=B, block_len=block_len, seed=seed + 900)
        p_pre_diff, p_pre_p1, _ = _pooled_bootstrap_h4(pooled_pre_post, B=B, block_len=block_len, seed=seed + 950)
        ok_df = pd.DataFrame([r for r in h4_rows if r["status"] == "ok"])
        h4_rows.append(dict(
            strategy=f"POOLED ({len(pooled_show_post)} videos)",
            creator="All",
            fidelity="pooled",
            pub_date="",
            showcase_start="",
            showcase_end="",
            status="ok",
            showcase_days=int(ok_df["showcase_days"].sum()),
            showcase_cagr_net_pct=float(ok_df["showcase_cagr_net_pct"].mean()),
            showcase_cagr_excess_tbill_pct=float(ok_df["showcase_cagr_excess_tbill_pct"].mean()),
            showcase_sharpe=float(ok_df["showcase_sharpe"].mean()),
            showcase_mean_daily_bps=float(ok_df["showcase_mean_daily_bps"].mean()),
            post_days=int(ok_df["post_days"].sum()),
            post_cagr_net_pct=float(ok_df["post_cagr_net_pct"].mean()),
            post_cagr_excess_tbill_pct=float(ok_df["post_cagr_excess_tbill_pct"].mean()),
            post_sharpe=float(ok_df["post_sharpe"].mean()),
            post_mean_daily_bps=float(ok_df["post_mean_daily_bps"].mean()),
            diff_show_minus_post_bps=p_diff,
            h4_pval_one_sided=p_p1,
            h4_pval_two_sided=p_p2,
            pre_pub_cagr_net_pct=float(ok_df["pre_pub_cagr_net_pct"].mean()),
            pre_minus_post_bps=p_pre_diff,
            pre_vs_post_pval_one_sided=p_pre_p1,
        ))

    return pd.DataFrame(h4_rows), pd.DataFrame(gap_rows)


def main():
    from . import data_loader as dl
    from . import strategies as S

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    out = Path(a.out)
    meta_path = out / "video_metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}; create it first.")

    idx, fut, opt = dl.load_processed(a.data)
    idx = idx.loc[C.START:C.END]
    fut = fut[(fut["date"] >= C.START) & (fut["date"] <= C.END)]
    opt = opt[(opt["date"] >= C.START) & (opt["date"] <= C.END)]
    tbill_daily = M.load_tbill_daily(idx.index, strict=True)

    strats_1lot = [
        S.short_straddle_expiry_day(idx, opt, slip_mult=1.0, sizing="one_lot", tbill_daily=tbill_daily),
        S.weekly_short_strangle(idx, opt, slip_mult=1.0, sizing="one_lot", tbill_daily=tbill_daily),
        S.supertrend_futures(idx, fut, slip_mult=1.0, sizing="one_lot", tbill_daily=tbill_daily),
        S.ema_crossover_futures(idx, fut, slip_mult=1.0, sizing="one_lot", tbill_daily=tbill_daily),
    ]

    h4_df, gap_df = run_h4_and_gap_decomposition(strats_1lot, tbill_daily, str(meta_path))
    h4_df.to_csv(out / "11_h4_out_of_sample.csv", index=False)
    gap_df.to_csv(out / "12_gap_decomposition.csv", index=False)

    with pd.option_context("display.width", 240, "display.max_columns", 25,
                           "display.float_format", "{:,.3f}".format):
        print("\n=== H4: Showcase Window vs. Post-Publication (OOS) ===")
        print(h4_df[["strategy", "creator", "pub_date", "showcase_days", "showcase_cagr_net_pct", "showcase_cagr_excess_tbill_pct", "post_days", "post_cagr_net_pct", "post_cagr_excess_tbill_pct", "diff_show_minus_post_bps", "h4_pval_one_sided"]].to_string(index=False))
        print("\n=== Table 2 Gap Decomposition (Percentage Points) ===")
        print(gap_df[["strategy", "creator", "claimed_annual_return_pct", "replicated_net_cagr_pct", "total_gap_pp", "part1_return_base_pp", "part2_omitted_costs_pp", "part3_window_selection_pp", "residual_extrapolation_or_discretion_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
