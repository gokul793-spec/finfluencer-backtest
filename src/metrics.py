"""Performance metrics with compounded equity, daily T-bill accrual on idle cash,
excess CAGR over 91-day T-bills, and rebased sub-period evaluation (Sections 4.2 & 4.5).
"""
from pathlib import Path
import numpy as np
import pandas as pd

from . import config as C


def load_tbill_daily(dates: pd.DatetimeIndex, path: str = C.TBILL_91D_PATH,
                     strict: bool = False) -> pd.Series:
    """Load Indian 91-day T-bill annual yields (%) and return daily rate indexed by trading days.
    If strict=True, raises FileNotFoundError instead of falling back to flat C.RISK_FREE.
    """
    p = Path(path)
    if p.exists():
        df = pd.read_csv(p, parse_dates=["date"]).sort_values("date").set_index("date")
        ann = df["yield_pct"].astype(float) / 100.0
        ann = ann.reindex(dates.union(ann.index)).ffill().bfill().reindex(dates)
    else:
        if strict:
            raise FileNotFoundError(
                f"Required T-bill file not found: {p}. Run `python fetch_external.py` first."
            )
        ann = pd.Series(C.RISK_FREE, index=dates, dtype=float)
    return (1.0 + ann) ** (1.0 / C.TRADING_DAYS) - 1.0


def compound_equity(daily_pnl: pd.Series, daily_margin: pd.Series,
                    tbill_daily: pd.Series, capital: float = C.CAPITAL,
                    fully_invested: bool = False) -> pd.Series:
    """Daily equity recursion:
        E_t = E_{t-1} + pnl_t + i_t * max(E_{t-1} - M_t, 0)
    For Buy & Hold TRI and volatility-matched TRI benchmarks (fully_invested=True),
    idle cash accrual is handled explicitly inside daily_pnl (idle = 0 here).
    """
    pnl = daily_pnl.to_numpy(dtype=float)
    mgn = daily_margin.reindex(daily_pnl.index).fillna(0.0).to_numpy(dtype=float)
    rate = tbill_daily.reindex(daily_pnl.index).ffill().bfill().to_numpy(dtype=float)

    eq = np.empty(len(pnl), dtype=float)
    prev = float(capital)
    for t in range(len(pnl)):
        idle = 0.0 if fully_invested else max(prev - mgn[t], 0.0)
        prev = prev + pnl[t] + rate[t] * idle
        eq[t] = prev
    return pd.Series(eq, index=daily_pnl.index)


def equity_curve(pnl: pd.Series, capital: float = C.CAPITAL,
                 daily_margin: pd.Series = None, tbill_daily: pd.Series = None,
                 fully_invested: bool = False) -> pd.Series:
    """Compounded equity curve helper."""
    if tbill_daily is None:
        tbill_daily = load_tbill_daily(pnl.index)
    if daily_margin is None:
        daily_margin = pd.Series(0.0, index=pnl.index)
    return compound_equity(pnl, daily_margin, tbill_daily, capital, fully_invested)


def daily_returns_from_equity(equity: pd.Series, start_capital: float = C.CAPITAL) -> pd.Series:
    """r_t = (E_t - E_{t-1}) / E_{t-1} with E_{-1} = start_capital."""
    prev = equity.shift(1).fillna(start_capital)
    return (equity - prev) / prev.replace(0.0, np.nan)


def max_drawdown(equity: pd.Series, start_equity: float = None) -> float:
    if start_equity is not None:
        s = pd.concat([pd.Series([start_equity]), equity.reset_index(drop=True)], ignore_index=True)
        return float((s / s.cummax() - 1.0).min())
    return float((equity / equity.cummax() - 1.0).min())


def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1.0


def _rebased_cagr(sub_eq: pd.Series, start_eq: float, start_date: pd.Timestamp) -> float:
    years = max((sub_eq.index[-1] - start_date).days / 365.25, 1e-9)
    end_eq = float(sub_eq.iloc[-1])
    if start_eq <= 0 or end_eq <= 0:
        return -1.0
    return float((end_eq / start_eq) ** (1.0 / years) - 1.0)


def _tbill_cagr(sub_rf: pd.Series, start_date: pd.Timestamp) -> float:
    """Compounded 91-day T-bill CAGR over the exact same window as _rebased_cagr."""
    years = max((sub_rf.index[-1] - start_date).days / 365.25, 1e-9)
    growth = float(np.prod(1.0 + sub_rf.to_numpy(dtype=float)))
    if growth <= 0:
        return -1.0
    return float(growth ** (1.0 / years) - 1.0)


def perf(res, tbill_daily: pd.Series = None, start=None, end=None,
         capital: float = C.CAPITAL) -> dict:
    """Compounded, T-bill-adjusted metrics for the full sample or a rebased [start, end] slice."""
    idx = res.daily_net.index
    if tbill_daily is None:
        tbill_daily = load_tbill_daily(idx)
    else:
        tbill_daily = tbill_daily.reindex(idx).ffill().bfill()

    fully_inv = getattr(res, "fully_invested", False)
    margin = getattr(res, "daily_margin", pd.Series(0.0, index=idx))

    # Build full-sample compounded equity first so sub-periods rebase cleanly
    eq_gross = compound_equity(res.daily_gross, margin, tbill_daily, capital, fully_inv)
    eq_net = compound_equity(res.daily_net, margin, tbill_daily, capital, fully_inv)
    r_net = daily_returns_from_equity(eq_net, capital)

    mask = pd.Series(True, index=idx)
    if start is not None:
        mask &= (idx >= pd.Timestamp(start))
    if end is not None:
        mask &= (idx <= pd.Timestamp(end))

    sub_idx = idx[mask]
    if len(sub_idx) < 2:
        return {}

    pos0 = idx.get_loc(sub_idx[0])
    start_eq_net = float(eq_net.iloc[pos0 - 1]) if pos0 > 0 else float(capital)
    start_eq_gross = float(eq_gross.iloc[pos0 - 1]) if pos0 > 0 else float(capital)
    cagr_start_dt = idx[pos0 - 1] if pos0 > 0 else sub_idx[0]

    sub_eq_net = eq_net.loc[sub_idx]
    sub_eq_gross = eq_gross.loc[sub_idx]
    sub_r = r_net.loc[sub_idx]
    sub_rf = tbill_daily.loc[sub_idx]
    ex = sub_r - sub_rf

    tr = res.trades
    if len(tr):
        if start is not None:
            tr = tr[tr["exit_date"] >= pd.Timestamp(start)]
        if end is not None:
            tr = tr[tr["exit_date"] <= pd.Timestamp(end)]

    cagr_gross = _rebased_cagr(sub_eq_gross, start_eq_gross, cagr_start_dt)
    cagr_net = _rebased_cagr(sub_eq_net, start_eq_net, cagr_start_dt)
    rf_cagr = _tbill_cagr(sub_rf, cagr_start_dt)
    cagr_excess_tbill = cagr_net - rf_cagr

    vol = float(sub_r.std(ddof=1) * np.sqrt(C.TRADING_DAYS))
    ex_std = float(ex.std(ddof=1))
    sharpe = float(ex.mean() / ex_std * np.sqrt(C.TRADING_DAYS)) if ex_std > 0 else np.nan

    tot_g = float(res.daily_gross.loc[sub_idx].sum())
    tot_c = float(res.daily_cost.loc[sub_idx].sum())
    tot_n = float(res.daily_net.loc[sub_idx].sum())

    return dict(
        strategy=res.name,
        trades=len(tr),
        win_rate=float((tr["net_pnl"] > 0).mean()) if len(tr) else np.nan,
        cagr_gross=cagr_gross,
        cagr_net=cagr_net,
        tbill_cagr=rf_cagr,
        cagr_excess_tbill=cagr_excess_tbill,
        vol_net=vol,
        sharpe_net=sharpe,
        max_dd_net=max_drawdown(sub_eq_net, start_eq_net),
        start_equity=start_eq_net,
        end_equity=float(sub_eq_net.iloc[-1]),
        total_gross_pnl=tot_g,
        total_costs=tot_c,
        total_net_pnl=tot_n,
        cost_drag_pct=float(tot_c / tot_g * 100.0) if tot_g > 0 else np.nan,
    )


def perf_table(results, tbill_daily: pd.Series = None, **kw) -> pd.DataFrame:
    rows = [perf(r, tbill_daily=tbill_daily, **kw) for r in results]
    return pd.DataFrame([r for r in rows if r])
