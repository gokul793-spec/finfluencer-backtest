"""Performance metrics from a StrategyResult.

Method (state this in the report):
  * Fixed capital base C.CAPITAL; daily return = daily P&L / capital (no compounding).
  * Equity = capital + cumulative P&L.  CAGR from first to last equity value.
  * Sharpe = annualised mean excess return / annualised volatility (risk-free = C.RISK_FREE).
  * Max drawdown measured on the equity curve.
  * Win rate / trade count use the trade log (trades whose EXIT date falls in the period).
"""
import numpy as np
import pandas as pd

from . import config as C


def equity_curve(pnl: pd.Series, capital=C.CAPITAL) -> pd.Series:
    return capital + pnl.cumsum()


def max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1).min())


def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def _cagr(pnl: pd.Series, capital) -> float:
    years = max((pnl.index[-1] - pnl.index[0]).days / 365.25, 1e-9)
    end = capital + pnl.sum()
    return float((end / capital) ** (1 / years) - 1) if end > 0 else -1.0


def perf(res, start=None, end=None, capital=C.CAPITAL) -> dict:
    """Metrics for the whole sample or a [start, end] slice."""
    g, n = res.daily_gross, res.daily_net
    tr = res.trades
    if start is not None:
        g, n = g[g.index >= start], n[n.index >= start]
        tr = tr[tr["exit_date"] >= start]
    if end is not None:
        g, n = g[g.index <= end], n[n.index <= end]
        tr = tr[tr["exit_date"] <= end]
    if len(n) < 2:
        return {}

    r = n / capital
    ex = r - C.RISK_FREE / C.TRADING_DAYS
    vol = r.std() * np.sqrt(C.TRADING_DAYS)
    sharpe = ex.mean() / ex.std() * np.sqrt(C.TRADING_DAYS) if ex.std() > 0 else np.nan
    tot_g, tot_n = g.sum(), n.sum()
    return dict(
        strategy=res.name,
        trades=len(tr),
        win_rate=float((tr["net_pnl"] > 0).mean()) if len(tr) else np.nan,
        cagr_gross=_cagr(g, capital),
        cagr_net=_cagr(n, capital),
        vol_net=float(vol),
        sharpe_net=float(sharpe),
        max_dd_net=max_drawdown(equity_curve(n, capital)),
        total_gross_pnl=float(tot_g),
        total_costs=float(res.daily_cost.reindex(n.index).sum()),
        total_net_pnl=float(tot_n),
        cost_drag_pct=float((tot_g - tot_n) / tot_g * 100) if tot_g > 0 else np.nan,
    )


def perf_table(results, **kw) -> pd.DataFrame:
    rows = [perf(r, **kw) for r in results]
    return pd.DataFrame([r for r in rows if r])
