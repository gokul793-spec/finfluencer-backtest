"""Run everything and write all result tables + charts into results/.

    python run_all.py --synthetic            # smoke test on fake data (numbers are meaningless)
    python run_all.py --data data/processed  # real run after placing TRI + T-bill CSVs
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from src import inference as INF
from src import config as C
from src import data_loader as dl
from src import metrics as M
from src import plots
from src import strategies as S
from src import robustness as ROB
from src import h4_test as H4

OPTION_STRATEGY_PREFIXES = ("Expiry-day short straddle", "Weekly short strangle")


def run_strategies(idx, fut, opt, slip_mult=1.0, sizing="one_lot", tbill_daily=None):
    return [
        S.short_straddle_expiry_day(idx, opt, slip_mult=slip_mult, sizing=sizing, tbill_daily=tbill_daily),
        S.weekly_short_strangle(idx, opt, slip_mult=slip_mult, sizing=sizing, tbill_daily=tbill_daily),
        S.supertrend_futures(idx, fut, slip_mult=slip_mult, sizing=sizing, tbill_daily=tbill_daily),
        S.ema_crossover_futures(idx, fut, slip_mult=slip_mult, sizing=sizing, tbill_daily=tbill_daily),
    ]


def _matched_benchmarks(idx, fut, strat_list, bh, tbill_daily):
    """Volatility-matched Nifty 50 TRI for option strategies; leverage-matched futures for futures strategies."""
    out = []
    for r in strat_list:
        if r.name.startswith(OPTION_STRATEGY_PREFIXES):
            out.append(S.volatility_matched_tri(idx, r, tri_result=bh, tbill_daily=tbill_daily))
        else:
            out.append(S.leverage_matched_futures(idx, fut, r, tbill_daily=tbill_daily))
    return out


def _eval_random_sims(strat_res, sims, tbill_daily, label):
    """Summarize 1,000 random simulations and compute empirical beat % and one-sided p-values."""
    actual = M.perf(strat_res, tbill_daily=tbill_daily)
    rtab = M.perf_table(sims, tbill_daily=tbill_daily)
    summary = dict(
        strategy=label,
        **{k: float(rtab[k].mean()) for k in rtab.columns if k != "strategy"},
    )
    pct_beaten = float((rtab["cagr_net"] < actual["cagr_net"]).mean() * 100.0)
    pval_cagr = float((rtab["cagr_net"] >= actual["cagr_net"]).mean())
    pval_sharpe = float((rtab["sharpe_net"] >= actual["sharpe_net"]).mean())
    return summary, pct_beaten, pval_cagr, pval_sharpe


def _log_external_sources(synthetic: bool):
    if synthetic:
        print("[external] synthetic mode: using synthetic index close and flat risk-free fallback")
        return
    tri_p = Path(C.NIFTY_TRI_PATH)
    tb_p = Path(C.TBILL_91D_PATH)
    if not tri_p.exists() or not tb_p.exists():
        raise FileNotFoundError(
            f"Missing required external files: TRI={tri_p.exists()} ({tri_p}), "
            f"T-bill={tb_p.exists()} ({tb_p}). Run `python fetch_external.py`."
        )
    tri_df = pd.read_csv(tri_p, parse_dates=["date"]).sort_values("date")
    tb_df = pd.read_csv(tb_p, parse_dates=["date"]).sort_values("date")
    print(
        f"[external] VERIFIED Nifty 50 TRI: {tri_p} "
        f"({len(tri_df)} rows, {tri_df['date'].min().date()} to {tri_df['date'].max().date()})"
    )
    print(
        f"[external] VERIFIED 91-day T-bill: {tb_p} "
        f"({len(tb_df)} rows, {tb_df['date'].min().date()} to {tb_df['date'].max().date()}, "
        f"mean={tb_df['yield_pct'].mean():.2f}%, NOT 6.50% fallback)"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--random-sims", type=int, default=C.N_RANDOM_SIMS)
    a = ap.parse_args()

    if a.synthetic:
        from src.synthetic import make_synthetic
        a.data = "data/synthetic"
        print("Generating synthetic data (pipeline test only) ...")
        make_synthetic(a.data)

    _log_external_sources(a.synthetic)

    out = Path(a.out)
    (out / "charts").mkdir(parents=True, exist_ok=True)
    idx, fut, opt = dl.load_processed(a.data)
    idx = idx.loc[C.START:C.END]
    fut = fut[(fut["date"] >= C.START) & (fut["date"] <= C.END)]
    opt = opt[(opt["date"] >= C.START) & (opt["date"] <= C.END)]
    print(f"index days={len(idx)}  futures rows={len(fut)}  option rows={len(opt)}")

    tbill_daily = M.load_tbill_daily(idx.index, strict=not a.synthetic)
    tri_path = None if a.synthetic else C.NIFTY_TRI_PATH
    bh = S.buy_and_hold_tri(idx, tri_path=tri_path, strict=not a.synthetic)

    # ---------------- base runs (1x slippage): 1-lot and constant-notional/margin
    strats_1lot = run_strategies(idx, fut, opt, slip_mult=1.0, sizing="one_lot", tbill_daily=tbill_daily)
    strats_const = run_strategies(idx, fut, opt, slip_mult=1.0, sizing="constant", tbill_daily=tbill_daily)

    for r in strats_1lot + strats_const:
        r.trades.to_csv(out / f"trades_{plots._slug(r.name)}.csv", index=False)

    # ---------------- 1 + 2: performance and cost drag (1-lot + constant-notional)
    perf_1lot = M.perf_table(strats_1lot + [bh], tbill_daily=tbill_daily)
    perf_1lot.to_csv(out / "1_performance.csv", index=False)
    perf_1lot[["strategy", "total_gross_pnl", "total_costs", "total_net_pnl", "cost_drag_pct"]] \
        .to_csv(out / "2_cost_drag.csv", index=False)

    bm_const = _matched_benchmarks(idx, fut, strats_const, bh, tbill_daily)
    perf_const = M.perf_table(strats_const + [bh] + bm_const, tbill_daily=tbill_daily)
    perf_const.to_csv(out / "1b_performance_const_notional.csv", index=False)

    # ---------------- 3: claimed vs actual (uses results/sources.csv)
    src_path = out / "sources.csv"
    if not src_path.exists():
        src_path = Path("results/sources.csv")
    if src_path.exists():
        claims = pd.read_csv(src_path)
        merged = claims.merge(
            perf_1lot[["strategy", "cagr_gross", "cagr_net", "cagr_excess_tbill"]],
            on="strategy", how="left"
        )
        merged["actual_net_cagr_pct"] = merged["cagr_net"] * 100.0
        merged["actual_excess_tbill_pct"] = merged["cagr_excess_tbill"] * 100.0
        merged["gap_pct_points"] = merged["claimed_annual_return_pct"] - merged["actual_net_cagr_pct"]
        merged.to_csv(out / "3_claimed_vs_actual.csv", index=False)
    else:
        pd.DataFrame(columns=["strategy", "url", "views", "claimed_annual_return_pct", "notes"]) \
            .to_csv(out / "sources_TEMPLATE.csv", index=False)
        print("[info] fill results/sources_TEMPLATE.csv, save as results/sources.csv, rerun for table 3")

    # ---------------- 4: rebased before vs after 20 Nov 2024 (1-lot and constant-notional)
    pre_end = C.SEBI_REFORM_DATE - pd.Timedelta(days=1)
    before_1lot = M.perf_table(strats_1lot + [bh], tbill_daily=tbill_daily, end=pre_end)
    after_1lot = M.perf_table(strats_1lot + [bh], tbill_daily=tbill_daily, start=C.SEBI_REFORM_DATE)
    before_1lot.insert(1, "period", "before")
    after_1lot.insert(1, "period", "after")
    pd.concat([before_1lot, after_1lot], ignore_index=True).to_csv(out / "4_before_after_sebi.csv", index=False)

    before_const = M.perf_table(strats_const + [bh], tbill_daily=tbill_daily, end=pre_end)
    after_const = M.perf_table(strats_const + [bh], tbill_daily=tbill_daily, start=C.SEBI_REFORM_DATE)
    before_const.insert(1, "period", "before")
    after_const.insert(1, "period", "after")
    pd.concat([before_const, after_const], ignore_index=True) \
        .to_csv(out / "4b_before_after_sebi_const_notional.csv", index=False)

    # ---------------- 5: slippage sensitivity (0.5x / 1x / 2x)
    sens = []
    for m in C.SLIPPAGE_MULTS:
        t = M.perf_table(run_strategies(idx, fut, opt, slip_mult=m, sizing="one_lot", tbill_daily=tbill_daily),
                         tbill_daily=tbill_daily)
        t.insert(1, "slippage_mult", m)
        sens.append(t)
    sens = pd.concat(sens, ignore_index=True)
    sens.to_csv(out / "5_slippage_sensitivity.csv", index=False)

    # ---------------- 6: benchmarks (TRI, vol-matched TRI for options, lev-matched fut for futures, 1000 random sims)
    print(f"Running {a.random_sims} random simulations per strategy ...")
    bm_1lot = _matched_benchmarks(idx, fut, strats_1lot, bh, tbill_daily)
    sim_generators = {
        "Expiry-day short straddle": lambda r: S.random_option_entry(
            idx, opt, kind="straddle", n_trades=len(r.trades), n_sims=a.random_sims,
            seed=10, sizing="one_lot", tbill_daily=tbill_daily),
        "Weekly short strangle": lambda r: S.random_option_entry(
            idx, opt, kind="strangle", n_trades=len(r.trades), n_sims=a.random_sims,
            seed=20, sizing="one_lot", tbill_daily=tbill_daily),
        "Supertrend": lambda r: S.random_entry(
            idx, fut, r.trades, n_sims=a.random_sims, seed=30, sizing="one_lot", tbill_daily=tbill_daily),
        "EMA 20/50": lambda r: S.random_entry(
            idx, fut, r.trades, n_sims=a.random_sims, seed=40, sizing="one_lot", tbill_daily=tbill_daily),
    }

    rnd_rows = []
    pctile_map, pval_cagr_map, pval_sharpe_map = {}, {}, {}
    for r in strats_1lot:
        sims = sim_generators[r.name](r)
        rsum, pct_b, pv_c, pv_s = _eval_random_sims(
            r, sims, tbill_daily, f"Random benchmark: {r.name} (mean of {len(sims)} sims)"
        )
        rnd_rows.append(rsum)
        pctile_map[r.name] = pct_b
        pval_cagr_map[r.name] = pv_c
        pval_sharpe_map[r.name] = pv_s

    bh_cagr = M.perf(bh, tbill_daily=tbill_daily)["cagr_net"]
    bench = pd.concat(
        [perf_1lot, M.perf_table(bm_1lot, tbill_daily=tbill_daily), pd.DataFrame(rnd_rows)],
        ignore_index=True,
    )
    bench["beats_buy_hold_tri_cagr"] = bench["cagr_net"] > bh_cagr
    bench["pct_of_random_sims_beaten"] = bench["strategy"].map(pctile_map)
    bench["pval_vs_random_cagr"] = bench["strategy"].map(pval_cagr_map)
    bench["pval_vs_random_sharpe"] = bench["strategy"].map(pval_sharpe_map)
    bench.to_csv(out / "6_benchmarks.csv", index=False)

    # ---------------- 7-10: inference, robustness, SPA/RC, DSR
    print("Running stationary block bootstrap Sharpe CIs and Ledoit-Wolf tests ...")
    inf_1lot = INF.inference_table(strats_1lot + [bh], bh, tbill_daily, sizing_label="one_lot")
    inf_const = INF.inference_table(strats_const + [bh], bh, tbill_daily, sizing_label="constant")
    inf_all = pd.concat([inf_1lot, inf_const], ignore_index=True)
    inf_all.to_csv(out / "7_inference.csv", index=False)

    print("Running Section 6 robustness checks ...")
    rob_df, universe_1lot = ROB.robustness_table(idx, fut, opt, strats_1lot, bh, tbill_daily)
    rob_df.to_csv(out / "8_robustness.csv", index=False)

    print("Running White Reality Check, Hansen SPA, and Deflated Sharpe Ratio ...")
    spa_df = INF.data_snooping_table(universe_1lot, bh, tbill_daily)
    spa_df.to_csv(out / "9_data_snooping_spa.csv", index=False)
    dsr_df = INF.deflated_sharpe_table(universe_1lot, tbill_daily)
    dsr_df.to_csv(out / "10_deflated_sharpe.csv", index=False)

    # ---------------- 11-12: H4 OOS & Table 2 gap decomposition
    meta_path = out / "video_metadata.csv"
    if not meta_path.exists():
        meta_path = Path("results/video_metadata.csv")
    h4_df, gap_df = None, None
    if meta_path.exists():
        print("Running H4 showcase vs. post-publication test & Table 2 gap decomposition ...")
        h4_df, gap_df = H4.run_h4_and_gap_decomposition(strats_1lot, tbill_daily, str(meta_path))
        h4_df.to_csv(out / "11_h4_out_of_sample.csv", index=False)
        gap_df.to_csv(out / "12_gap_decomposition.csv", index=False)
    else:
        print("[info] place results/video_metadata.csv to run H4 & gap decomposition")

    # ---------------- charts (exact compounded equity in Rs lakh, 300 dpi, no internal titles)
    for r in strats_1lot + [bh]:
        plots.plot_strategy(r, out / "charts", tbill_daily=tbill_daily)
    plots.plot_comparison(strats_1lot + [bh], out / "charts", tbill_daily=tbill_daily)
    plots.plot_slippage(sens, out / "charts")

    cols = ["strategy", "trades", "win_rate", "cagr_gross", "cagr_net", "cagr_excess_tbill", "sharpe_net", "max_dd_net", "cost_drag_pct"]
    with pd.option_context("display.width", 240, "display.max_columns", 25,
                           "display.float_format", "{:,.3f}".format):
        print("\n=== Sharpe 95% Bootstrap CIs & Ledoit-Wolf Test vs Nifty 50 TRI ===")
        print(inf_all[["strategy", "sizing", "sharpe_net", "ci_95_low", "ci_95_high", "diff_vs_bench", "lw_pval"]].to_string(index=False))
        print("\n=== 1-Lot Performance (Compounded + Daily T-Bill Idle Cash, 1x Slippage) ===")
        print(perf_1lot[cols].to_string(index=False))
        print("\n=== Constant-Notional / Constant-Margin Performance (1x Slippage) ===")
        print(perf_const[cols].to_string(index=False))
        print("\n=== Post-Nov 20, 2024 Rebased Performance (1-Lot) ===")
        print(after_1lot[["strategy", "trades", "cagr_net", "cagr_excess_tbill", "sharpe_net", "max_dd_net"]].to_string(index=False))
        print("\n=== Section 6 Robustness Summary ===")
        print(rob_df[["check", "variant", "strategy", "trades", "cagr_net", "cagr_excess_tbill", "sharpe_net", "max_dd_net", "cost_drag_pct"]].to_string(index=False))
        print("\n=== White Reality Check & Hansen SPA ===")
        print(spa_df[["pool", "benchmark", "best_model_tstat", "spa_tstat", "white_rc_pval", "hansen_spa_c_pval"]].to_string(index=False))
        print("\n=== Deflated Sharpe Ratio (M=16 Trials) ===")
        print(dsr_df[["strategy", "sharpe_ann", "skewness", "kurtosis", "expected_max_sr_ann", "dsr_prob"]].to_string(index=False))
        if h4_df is not None:
            print("\n=== H4: Showcase Window vs. Post-Publication (OOS) ===")
            print(h4_df[["strategy", "creator", "pub_date", "showcase_days", "showcase_cagr_net_pct", "showcase_cagr_excess_tbill_pct", "post_days", "post_cagr_net_pct", "post_cagr_excess_tbill_pct", "diff_show_minus_post_bps", "h4_pval_one_sided"]].to_string(index=False))
            print("\n=== Table 2 Gap Decomposition (Percentage Points) ===")
            print(gap_df[["strategy", "creator", "claimed_annual_return_pct", "replicated_net_cagr_pct", "total_gap_pp", "part1_return_base_pp", "part2_omitted_costs_pp", "part3_window_selection_pp", "residual_extrapolation_or_discretion_pp"]].to_string(index=False))
    print(f"\nAll outputs written to {out}/")


if __name__ == "__main__":
    main()
