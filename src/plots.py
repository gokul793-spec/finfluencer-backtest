"""Equity curve + drawdown charts (matplotlib)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .metrics import drawdown_series, equity_curve


def _slug(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")


def plot_strategy(res, out_dir):
    """Per-strategy figure: gross vs net equity (top), net drawdown (bottom), SEBI-reform marker."""
    eq_g, eq_n = equity_curve(res.daily_gross), equity_curve(res.daily_net)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1.3]})
    a1.plot(eq_g.index, eq_g, lw=1.2, ls="--", label="Gross (before costs)")
    a1.plot(eq_n.index, eq_n, lw=1.6, label="Net (after costs)")
    a1.axhline(C.CAPITAL, color="grey", lw=0.7)
    a1.set_title(f"{res.name}: equity curve")
    a1.set_ylabel("Equity (Rs)")
    a1.legend()
    dd = drawdown_series(eq_n) * 100
    a2.fill_between(dd.index, dd, 0, color="tab:red", alpha=0.4)
    a2.set_ylabel("Drawdown %")
    for a in (a1, a2):
        a.axvline(C.SEBI_REFORM_DATE, color="black", lw=0.8, ls=":")
        a.grid(alpha=0.25)
    a1.annotate("SEBI Nov-2024", (C.SEBI_REFORM_DATE, eq_n.max()), fontsize=7, rotation=90, va="top")
    fig.tight_layout()
    p = Path(out_dir) / f"equity_dd_{_slug(res.name)}.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def plot_comparison(results, out_dir):
    """All strategies + benchmarks (net equity) on one chart."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for r in results:
        e = equity_curve(r.daily_net)
        ax.plot(e.index, e, lw=1.4, label=r.name)
    ax.axhline(C.CAPITAL, color="grey", lw=0.7)
    ax.axvline(C.SEBI_REFORM_DATE, color="black", lw=0.8, ls=":")
    ax.set_title("Net equity: strategies vs benchmarks (fixed Rs capital base)")
    ax.set_ylabel("Equity (Rs)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = Path(out_dir) / "comparison_net_equity.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def plot_slippage(sens_df, out_dir):
    """Net CAGR vs slippage multiplier, one line per strategy."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, g in sens_df.groupby("strategy"):
        g = g.sort_values("slippage_mult")
        ax.plot(g["slippage_mult"], g["cagr_net"] * 100, marker="o", label=name)
    ax.set_xlabel("Slippage multiplier")
    ax.set_ylabel("Net CAGR %")
    ax.set_title("Slippage sensitivity")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = Path(out_dir) / "slippage_sensitivity.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p
