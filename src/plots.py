"""Publication-grade equity curve, comparison, and slippage charts (300 dpi, Rs lakh,
no internal titles, unified strategy color palette, exact compounded equity).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .metrics import drawdown_series, equity_curve

# Consistent color mapping across every figure in the paper
STRATEGY_COLORS = {
    "Buy & hold Nifty TRI": "#222222",
    "Buy & hold Nifty": "#222222",
    "Expiry-day short straddle": "#1f77b4",
    "Weekly short strangle": "#d62728",
    "Supertrend": "#2ca02c",
    "EMA 20/50": "#ff7f0e",
}


def _slug(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")


def _color_for(name: str) -> str:
    if name in STRATEGY_COLORS:
        return STRATEGY_COLORS[name]
    for base, col in STRATEGY_COLORS.items():
        if name.startswith(base):
            return col
    return "#555555"


def _res_equity_lakh(res, series: str = "net", tbill_daily=None):
    """Compounded equity curve in Rs lakh using the strategy's exact margin & fully_invested flags."""
    pnl = res.daily_net if series == "net" else res.daily_gross
    eq = equity_curve(
        pnl,
        capital=C.CAPITAL,
        daily_margin=getattr(res, "daily_margin", None),
        tbill_daily=tbill_daily,
        fully_invested=getattr(res, "fully_invested", False),
    )
    return eq / 1e5


def plot_strategy(res, out_dir, tbill_daily=None):
    """Per-strategy figure: gross vs net compounded equity in Rs lakh (top), net drawdown (bottom)."""
    eq_g = _res_equity_lakh(res, "gross", tbill_daily=tbill_daily)
    eq_n = _res_equity_lakh(res, "net", tbill_daily=tbill_daily)
    col = _color_for(res.name)

    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(8.5, 5.4), sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.3]}
    )
    a1.plot(eq_g.index, eq_g, lw=1.2, ls="--", color=col, alpha=0.65, label="Gross (before costs)")
    a1.plot(eq_n.index, eq_n, lw=1.7, color=col, label="Net (after costs)")
    a1.axhline(C.CAPITAL / 1e5, color="grey", lw=0.7)
    a1.set_ylabel("Equity (Rs lakh)")
    a1.legend(frameon=False, fontsize=9)

    dd = drawdown_series(eq_n) * 100.0
    a2.fill_between(dd.index, dd, 0.0, color=col, alpha=0.35)
    a2.plot(dd.index, dd, lw=0.8, color=col, alpha=0.85)
    a2.set_ylabel("Drawdown (%)")

    for a in (a1, a2):
        a.axvline(C.SEBI_REFORM_DATE, color="black", lw=0.8, ls=":")
        a.grid(alpha=0.25)
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    a1.annotate(
        "SEBI Nov 2024",
        xy=(C.SEBI_REFORM_DATE, float(eq_g.max())),
        xytext=(4, -2),
        textcoords="offset points",
        fontsize=8,
        rotation=90,
        va="top",
        ha="left",
    )
    fig.tight_layout()
    p = Path(out_dir) / f"equity_dd_{_slug(res.name)}.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_comparison(results, out_dir, tbill_daily=None):
    """All strategies + Nifty 50 TRI (compounded net equity in Rs lakh) on one chart."""
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    y_max = 0.0
    for r in results:
        e = _res_equity_lakh(r, "net", tbill_daily=tbill_daily)
        y_max = max(y_max, float(e.max()))
        is_bh = r.name.startswith("Buy & hold")
        ax.plot(
            e.index, e,
            lw=1.9 if is_bh else 1.5,
            ls="--" if is_bh else "-",
            color=_color_for(r.name),
            label=r.name,
        )
    ax.axhline(C.CAPITAL / 1e5, color="grey", lw=0.7)
    ax.axvline(C.SEBI_REFORM_DATE, color="black", lw=0.8, ls=":")
    ax.annotate(
        "SEBI Nov 2024",
        xy=(C.SEBI_REFORM_DATE, y_max),
        xytext=(4, -2),
        textcoords="offset points",
        fontsize=8,
        rotation=90,
        va="top",
        ha="left",
    )
    ax.set_ylabel("Net equity (Rs lakh)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p = Path(out_dir) / "comparison_net_equity.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_slippage(sens_df, out_dir):
    """Net CAGR (%) vs slippage multiplier, one line per strategy with unified colors."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    order = ["EMA 20/50", "Expiry-day short straddle", "Weekly short strangle", "Supertrend"]
    names = [n for n in order if n in set(sens_df["strategy"])] + [
        n for n in sens_df["strategy"].unique() if n not in order
    ]
    for name in names:
        g = sens_df[sens_df["strategy"] == name].sort_values("slippage_mult")
        ax.plot(
            g["slippage_mult"], g["cagr_net"] * 100.0,
            marker="o", lw=1.6, color=_color_for(name), label=name
        )
    ax.set_xlabel("Slippage multiplier")
    ax.set_ylabel("Net CAGR (%)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    p = Path(out_dir) / "slippage_sensitivity.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return p
