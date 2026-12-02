"""Fake-but-structured Nifty data, ONLY for testing that the pipeline runs.

Results computed on this data are meaningless. It mimics the real layout: monthly futures,
weekly options (Thursday expiry, switching to Tuesday from Sep 2025) priced with Black-Scholes.
"""
import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import data_loader as dl


def _bs(S, K, T, sigma, is_call, r=0.06):
    T = np.maximum(T, 1e-8)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call = S * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)
    put = K * np.exp(-r * T) * ndtr(-d2) - S * ndtr(-d1)
    return np.where(is_call, call, put)


def make_synthetic(out_dir, seed=7, start="2019-01-01", end="2025-12-31"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)

    close = 10000 * np.exp(np.cumsum(rng.normal(0.0004, 0.009, n)))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n)))
    idx = pd.DataFrame(dict(date=dates, open=open_, high=high, low=low, close=close))

    cut = pd.Timestamp("2025-09-01")
    weekly = [d for d in dates if (d.weekday() == 3 and d < cut) or (d.weekday() == 1 and d >= cut)]
    wk = pd.Series(weekly)
    monthly = wk.groupby([wk.dt.year, wk.dt.month]).max().tolist()

    fut_rows, opt_rows = [], []
    for i, d in enumerate(dates):
        o, h, l, c = open_[i], high[i], low[i], close[i]
        for e in [m for m in monthly if m >= d][:2]:
            carry = 1 + 0.06 * (e - d).days / 365
            fut_rows.append((d, e, o * carry, h * carry, l * carry, c * carry, c * carry, 1e6))
        ref = close[i - 1] if i else c
        strikes = np.arange(np.floor(ref * 0.94 / 50) * 50, ref * 1.06 + 50, 50)
        for e in [w for w in weekly if w >= d][:2]:
            days = (e - d).days
            T_open, T_close = (days + 0.4) / 365, days / 365
            for typ in ("CE", "PE"):
                is_call = typ == "CE"
                po = _bs(o, strikes, T_open, 0.15, is_call)
                pc = _bs(c, strikes, T_close, 0.15, is_call)
                ph, pl = np.maximum(po, pc) * 1.05, np.minimum(po, pc) * 0.95
                part = pd.DataFrame(dict(date=d, expiry=e, strike=strikes, opt_type=typ,
                                         open=po.round(2), high=ph.round(2), low=pl.round(2),
                                         close=pc.round(2), settle=pc.round(2), oi=1000.0))
                opt_rows.append(part)

    fut = pd.DataFrame(fut_rows, columns=dl.STD_FUT)
    num = ["open", "high", "low", "close", "settle"]
    fut[num] = fut[num].round(2)
    idx[["open", "high", "low", "close"]] = idx[["open", "high", "low", "close"]].round(2)
    opt = pd.concat(opt_rows, ignore_index=True)
    opt = opt[opt["open"] > 0.05].reset_index(drop=True)
    dl.save_processed(out_dir, idx, fut, opt)
    return out_dir
