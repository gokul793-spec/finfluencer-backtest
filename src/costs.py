from functools import lru_cache

import pandas as pd

from . import config as C


@lru_cache(maxsize=None)
def _rates_for(date_key: str) -> dict:
    d = pd.Timestamp(date_key)
    merged: dict = {}
    for row in C.COST_SCHEDULE:
        if pd.Timestamp(row["eff"]) <= d:
            merged.update({k: v for k, v in row.items() if k != "eff"})
    return merged


def rates_on(d) -> dict:
    return _rates_for(pd.Timestamp(d).strftime("%Y-%m-%d"))


def leg_cost(date, instrument: str, side: str, price: float, qty: float,
             slip_mult: float = 1.0, brokerage_flat: float = None,
             brokerage_pct: float = None) -> dict:
    r = rates_on(date)
    inst = "fut" if instrument == "FUT" else "opt"
    turnover = price * qty

    b_flat = C.BROKERAGE_FLAT if brokerage_flat is None else brokerage_flat
    b_pct = getattr(C, "BROKERAGE_PCT", 0.0) if brokerage_pct is None else brokerage_pct
    brokerage = b_flat + b_pct * turnover

    stt = r[f"{inst}_stt_sell"] * turnover if side == "S" else 0.0
    exchange = r[f"{inst}_exch"] * turnover
    sebi = r["sebi"] * turnover
    stamp = r[f"stamp_{inst}"] * turnover if side == "B" else 0.0
    gst = r["gst"] * (brokerage + exchange + sebi)

    if inst == "fut":
        slip_per_unit = C.FUT_SLIP_POINTS
    else:
        slip_per_unit = max(C.OPT_SLIP_PCT * price, C.OPT_SLIP_MIN_POINTS)
    slippage = slip_per_unit * slip_mult * qty

    return dict(brokerage=brokerage, stt=stt, exchange=exchange, sebi=sebi,
                stamp=stamp, gst=gst, slippage=slippage)


def sum_costs(legs: list) -> dict:
    fees = sum(v for leg in legs for k, v in leg.items() if k != "slippage")
    slip = sum(leg["slippage"] for leg in legs)
    return dict(fees=fees, slippage=slip, total=fees + slip)