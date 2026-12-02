"""Run everything and write all result tables + charts into results/.

    python run_all.py --synthetic            # smoke test on fake data (numbers are meaningless)
    python run_all.py --data data/processed  # real run after you've built the clean tables

Outputs (results/):
  trades_<strategy>.csv        trade log: date, entry, exit, gross, costs, net  (deliverable 8)
  1_performance.csv            CAGR, vol, Sharpe, max DD, win rate, trades, gross vs net  (1)
  2_cost_drag.csv              share of gross profit eaten by costs                      (2)
  3_claimed_vs_actual.csv      needs results/sources.csv filled in by you                (3)
  4_before_after_sebi.csv      same metrics split at the Nov-2024 reform date           (4)
  5_slippage_sensitivity.csv   0.5x / 1x / 2x slippage                                 (5)
  6_benchmarks.csv             strategies vs buy&hold vs random entry                   (6)
  charts/                      equity + drawdown per strategy, comparison, slippage     (7)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src import data_loader as dl
from src import metrics as M
from src import plots
from src import strategies as S


def run_strategies(idx, fut, opt, slip_mult=1.0):
    return [S.short_straddle_expiry_day(idx, opt, slip_mult=slip_mult),
            S.weekly_short_strangle(idx, opt, slip_mult=slip_mult),
            S.supertrend_futures(idx, fut, slip_mult=slip_mult),
            S.ema_crossover_futures(idx, fut, slip_mult=slip_mult)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--random-sims", type=int, default=100)
    a = ap.parse_args()

    if a.synthetic:
        from src.synthetic import make_synthetic
        a.data = "data/synthetic"
        print("Generating synthetic data (pipeline test only) ...")
        make_synthetic(a.data)

    out = Path(a.out)
    (out / "charts").mkdir(parents=True, exist_ok=True)
    idx, fut, opt = dl.load_processed(a.data)
    idx = idx.loc[C.START:C.END]
    fut = fut[(fut["date"] >= C.START) & (fut["date"] <= C.END)]
    opt = opt[(opt["date"] >= C.START) & (opt["date"] <= C.END)]
    print(f"index days={len(idx)}  futures rows={len(fut)}  option rows={len(opt)}")

    # ---------------- base run (1x slippage) + benchmarks
    strats = run_strategies(idx, fut, opt)
    bh = S.buy_and_hold(idx)
    for r in strats:
        r.trades.to_csv(out / f"trades_{plots._slug(r.name)}.csv", index=False)

    # ---------------- 1 + 2: performance and cost drag
    perf = M.perf_table(strats + [bh])
    perf.to_csv(out / "1_performance.csv", index=False)
    perf[["strategy", "total_gross_pnl", "total_costs", "total_net_pnl", "cost_drag_pct"]] \
        .to_csv(out / "2_cost_drag.csv", index=False)

    # ---------------- 3: claimed vs actual (user supplies claims)
    src_path = out / "sources.csv"
    if src_path.exists():
        claims = pd.read_csv(src_path)       # strategy,url,views,claimed_annual_return_pct,notes
        merged = claims.merge(perf[["strategy", "cagr_gross", "cagr_net"]], on="strategy", how="left")
        merged["actual_net_cagr_pct"] = merged["cagr_net"] * 100
        merged["gap_pct_points"] = merged["claimed_annual_return_pct"] - merged["actual_net_cagr_pct"]
        merged.to_csv(out / "3_claimed_vs_actual.csv", index=False)
    else:
        pd.DataFrame(columns=["strategy", "url", "views", "claimed_annual_return_pct", "notes"]) \
            .to_csv(out / "sources_TEMPLATE.csv", index=False)
        print("[info] fill results/sources_TEMPLATE.csv, save as results/sources.csv, rerun for table 3")

    # ---------------- 4: before vs after Nov 2024
    before = M.perf_table(strats + [bh], end=C.SEBI_REFORM_DATE - pd.Timedelta(days=1))
    after = M.perf_table(strats + [bh], start=C.SEBI_REFORM_DATE)
    before.insert(1, "period", "before")
    after.insert(1, "period", "after")
    pd.concat([before, after]).to_csv(out / "4_before_after_sebi.csv", index=False)

    # ---------------- 5: slippage sensitivity
    sens = []
    for m in C.SLIPPAGE_MULTS:
        t = M.perf_table(run_strategies(idx, fut, opt, slip_mult=m))
        t.insert(1, "slippage_mult", m)
        sens.append(t)
    sens = pd.concat(sens)
    sens.to_csv(out / "5_slippage_sensitivity.csv", index=False)

    # ---------------- 6: benchmarks (random entry matched to the EMA strategy's trade count)
    ref = next(r for r in strats if r.name == "EMA 20/50")
    rnd = S.random_entry(idx, fut, ref.trades, n_sims=a.random_sims)
    rtab = M.perf_table(rnd)
    rsum = dict(strategy=f"Random entry (mean of {len(rnd)} sims)",
                **{k: rtab[k].mean() for k in rtab.columns if k != "strategy"})
    pctile = {r.name: float((rtab["cagr_net"] < M.perf(r)["cagr_net"]).mean() * 100) for r in strats}
    bench = pd.concat([perf, pd.DataFrame([rsum])], ignore_index=True)
    bench["beats_buy_hold_net_cagr"] = bench["cagr_net"] > M.perf(bh)["cagr_net"]
    bench["pct_of_random_sims_beaten"] = bench["strategy"].map(pctile)
    bench.to_csv(out / "6_benchmarks.csv", index=False)

    # ---------------- 7: charts
    for r in strats + [bh]:
        plots.plot_strategy(r, out / "charts")
    plots.plot_comparison(strats + [bh], out / "charts")
    plots.plot_slippage(sens, out / "charts")

    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:,.3f}".format):
        print("\n=== Performance (1x slippage) ===")
        print(perf[["strategy", "trades", "win_rate", "cagr_gross", "cagr_net", "sharpe_net",
                    "max_dd_net", "cost_drag_pct"]].to_string(index=False))
    print(f"\nAll outputs written to {out}/")


if __name__ == "__main__":
    main()
