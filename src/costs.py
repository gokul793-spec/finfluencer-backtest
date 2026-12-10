"""Transaction-cost model for Nifty futures and options (one 'leg' = one order).

Gross P&L in this project is pure price P&L. Everything here is subtracted to get net P&L.
Slippage is kept separate from statutory fees so you can report both (and scale it 0.5x/1x/2x).

Notes
- STT: charged on the SELL side only (options: on premium).
- Stamp duty: charged on the BUY side only.
- GST applies to brokerage + exchange charges + SEBI fee (not to STT or stamp duty).
- Short options that expire are cash-settled: the seller pays no exit charges here.
  (Exercise STT is paid by the option BUYER, so it never hits our short legs.)
"""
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
             slip_mult: float = 1.0) -> dict:
    """Cost of ONE order. instrument: 'FUT' or 'OPT'. side: 'B' or 'S'. qty in units (lots x lot size)."""
    r = rates_on(date)
    inst = "fut" if instrument == "FUT" else "opt"
    turnover = price * qty

    brokerage = C.BROKERAGE_FLAT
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
    """Add up leg dicts -> fees (statutory + brokerage), slippage, total."""
    fees = sum(v for leg in legs for k, v in leg.items() if k != "slippage")
    slip = sum(leg["slippage"] for leg in legs)
    return dict(fees=fees, slippage=slip, total=fees + slip)
