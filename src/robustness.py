from contextlib import contextmanager

import numpy as np
import pandas as pd

from . import config as C
from . import metrics as M
from . import strategies as S


@contextmanager
def brokerage_regime(flat: float, pct: float):
    old_flat = C.BROKERAGE_FLAT
    old_pct = getattr(C, "BROKERAGE_PCT", 0.0)
    C.BROKERAGE_FLAT = flat
    C.BROKERAGE_PCT = pct
    try:
        yield
    finally:
        C.BROKERAGE_FLAT = old_flat
        C.BROKERAGE_PCT = old_pct


def _perf_ex_window(res, tbill_daily: pd.Series, ex_start: str, ex_end: str,
                    capital: float = C.CAPITAL) -> dict:
    idx = res.daily_net.index
    rf = tbill_daily.reindex(idx).ffill().bfill()
    fully_inv = getattr(res, "fully_invested", False)
    margin = getattr(res, "daily_margin", pd.Series(0.0, index=idx))

    eq_gross = M.compound_equity(res.daily_gross, margin, rf, capital, fully_inv)
    eq_net = M.compound_equity(res.daily_net, margin, rf, capital, fully_inv)
    r_gross = M.daily_returns_from_equity(eq_gross, capital)
    r_net = M.daily_returns_from_equity(eq_net, capital)

    keep = ~((idx >= pd.Timestamp(ex_start)) & (idx <= pd.Timestamp(ex_end)))
    sub_idx = idx[keep]
    sub_rg = r_gross.loc[sub_idx]
    sub_rn = r_net.loc[sub_idx]
    sub_rf = rf.loc[sub_idx]
    ex = sub_rn - sub_rf

    total_years = max((idx[-1] - idx[0]).days / 365.25, 1e-9)
    years = total_years * (len(sub_idx) / len(idx))

    cum_gross = (1.0 + sub_rg).cumprod()
    cum_net = (1.0 + sub_rn).cumprod()
    end_g = float(cum_gross.iloc[-1])
    end_n = float(cum_net.iloc[-1])
    cagr_gross = float(end_g ** (1.0 / years) - 1.0) if end_g > 0 else -1.0
    cagr_net = float(end_n ** (1.0 / years) - 1.0) if end_n > 0 else -1.0

    vol = float(sub_rn.std(ddof=1) * np.sqrt(C.TRADING_DAYS))
    ex_std = float(ex.std(ddof=1))
    sharpe = float(ex.mean() / ex_std * np.sqrt(C.TRADING_DAYS)) if ex_std > 0 else np.nan

    tr = res.trades
    if len(tr):
        in_ex = (tr["exit_date"] >= pd.Timestamp(ex_start)) & (tr["exit_date"] <= pd.Timestamp(ex_end))
        tr = tr[~in_ex]

    tot_g = float(res.daily_gross.loc[sub_idx].sum())
    tot_c = float(res.daily_cost.loc[sub_idx].sum())
    tot_n = float(res.daily_net.loc[sub_idx].sum())

    return dict(
        strategy=res.name,
        trades=len(tr),
        win_rate=float((tr["net_pnl"] > 0).mean()) if len(tr) else np.nan,
        cagr_gross=cagr_gross,
        cagr_net=cagr_net,
        vol_net=vol,
        sharpe_net=sharpe,
        max_dd_net=M.max_drawdown(cum_net, start_equity=1.0),
        start_equity=float(capital),
        end_equity=float(capital * end_n),
        total_gross_pnl=tot_g,
        total_costs=tot_c,
        total_net_pnl=tot_n,
        cost_drag_pct=float(tot_c / tot_g * 100.0) if tot_g > 0 else np.nan,
    )


def build_strategy_universe(idx, fut, opt, tbill_daily: pd.Series, sizing: str = "one_lot") -> list:
    universe = [
        S.short_straddle_expiry_day(idx, opt, slip_mult=1.0, sizing=sizing, tbill_daily=tbill_daily),
    ]

    for pct in (0.01, 0.02, 0.03):
        r = S.weekly_short_strangle(idx, opt, otm_pct=pct, slip_mult=1.0, sizing=sizing, tbill_daily=tbill_daily)
        r.name = f"Weekly short strangle ({int(round(pct * 100))}% OTM)"
        universe.append(r)

    for ls in (True, False):
        mode = "L/S" if ls else "Long-only"
        for mult in (2.0, 3.0, 4.0):
            sig = S.supertrend_signal(idx, period=10, mult=mult, long_short=ls)
            r = S.run_futures_position(
                f"Supertrend (10, {int(mult)}) [{mode}]",
                sig, idx, fut, slip_mult=1.0, sizing=sizing, tbill_daily=tbill_daily,
            )
            universe.append(r)

    for ls in (True, False):
        mode = "L/S" if ls else "Long-only"
        for fast, slow in ((10, 30), (20, 50), (50, 200)):
            sig = S.ema_signal(idx, fast=fast, slow=slow, long_short=ls)
            r = S.run_futures_position(
                f"EMA {fast}/{slow} [{mode}]",
                sig, idx, fut, slip_mult=1.0, sizing=sizing, tbill_daily=tbill_daily,
            )
            universe.append(r)

    return universe


def _tag_rows(df: pd.DataFrame, check: str, variant: str) -> pd.DataFrame:
    df = df.copy()
    df.insert(0, "variant", variant)
    df.insert(0, "check", check)
    return df


def robustness_table(idx, fut, opt, base_1lot: list, bh, tbill_daily: pd.Series) -> tuple:
    blocks = []

    universe = build_strategy_universe(idx, fut, opt, tbill_daily, sizing="one_lot")

    param_names = {
        "Weekly short strangle (1% OTM)",
        "Weekly short strangle (2% OTM)",
        "Weekly short strangle (3% OTM)",
        "Supertrend (10, 2) [L/S]",
        "Supertrend (10, 3) [L/S]",
        "Supertrend (10, 4) [L/S]",
        "EMA 10/30 [L/S]",
        "EMA 20/50 [L/S]",
        "EMA 50/200 [L/S]",
    }
    param_res = [r for r in universe if r.name in param_names]
    blocks.append(_tag_rows(M.perf_table(param_res, tbill_daily=tbill_daily), "parameter_grid", "1-lot"))

    lo_names = {
        "Supertrend (10, 3) [L/S]",
        "Supertrend (10, 3) [Long-only]",
        "EMA 20/50 [L/S]",
        "EMA 20/50 [Long-only]",
    }
    lo_res = [r for r in universe if r.name in lo_names]
    blocks.append(_tag_rows(M.perf_table(lo_res, tbill_daily=tbill_daily), "long_only", "1-lot"))

    ex_covid_rows = [_perf_ex_window(r, tbill_daily, "2020-02-01", "2020-04-30") for r in base_1lot + [bh]]
    blocks.append(_tag_rows(pd.DataFrame(ex_covid_rows), "ex_covid_feb_apr_2020", "1-lot"))

    for label, b_flat, b_pct in (
        ("Rs 0 / order", 0.0, 0.0),
        ("Rs 20 / order (base)", 20.0, 0.0),
        ("0.03% of turnover", 0.0, 0.0003),
    ):
        if b_flat == 20.0 and b_pct == 0.0:
            runs = base_1lot
        else:
            with brokerage_regime(b_flat, b_pct):
                runs = [
                    S.short_straddle_expiry_day(idx, opt, slip_mult=1.0, sizing="one_lot", tbill_daily=tbill_daily),
                    S.weekly_short_strangle(idx, opt, slip_mult=1.0, sizing="one_lot", tbill_daily=tbill_daily),
                    S.supertrend_futures(idx, fut, slip_mult=1.0, sizing="one_lot", tbill_daily=tbill_daily),
                    S.ema_crossover_futures(idx, fut, slip_mult=1.0, sizing="one_lot", tbill_daily=tbill_daily),
                ]
        blocks.append(_tag_rows(M.perf_table(runs, tbill_daily=tbill_daily), "brokerage_regime", label))

    return pd.concat(blocks, ignore_index=True), universe