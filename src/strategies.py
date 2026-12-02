"""Strategies + benchmarks. Every function returns a StrategyResult.

NO-LOOK-AHEAD RULES (the brief's golden rule):
  * Trend signals use data up to the close of day t and are executed at the OPEN of day t+1.
  * Strike selection uses the index OPEN of the entry day (known when the order is placed).
  * Option strategies use that day's option OPEN as entry price and CLOSE/expiry value as exit.

Gross P&L = pure price P&L. Costs (fees + slippage) are kept in separate columns.
Daily series: daily_gross / daily_cost are indexed by trading day so equity curves and
drawdowns can be built. Trend strategies are marked-to-market daily. Option strategies
book P&L on the exit date (weekly strangle drawdowns are therefore understated intra-week).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C
from .costs import leg_cost, sum_costs

TRADE_COLS = ["strategy", "entry_date", "exit_date", "direction", "entry_price", "exit_price",
              "qty", "gross_pnl", "fees", "slippage", "costs", "net_pnl", "note"]


@dataclass
class StrategyResult:
    name: str
    trades: pd.DataFrame
    daily_gross: pd.Series
    daily_cost: pd.Series

    @property
    def daily_net(self) -> pd.Series:
        return self.daily_gross - self.daily_cost


def _trade_df(rows):
    return pd.DataFrame(rows, columns=TRADE_COLS)


# =================================================================== indicators (causal)
def supertrend_signal(df: pd.DataFrame, period=10, mult=3.0, long_short=True) -> pd.Series:
    """Position decided at each day's CLOSE: +1 long, -1 short (or 0 if long-only & down)."""
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    n = len(df)
    prev_c = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr).ewm(alpha=1 / period, adjust=False).mean().to_numpy()   # Wilder smoothing
    hl2 = (h + l) / 2
    ub, lb = hl2 + mult * atr, hl2 - mult * atr
    fub, flb = ub.copy(), lb.copy()
    trend = np.ones(n, dtype=int)
    for i in range(1, n):
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or c[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or c[i - 1] < flb[i - 1]) else flb[i - 1]
        if trend[i - 1] == -1 and c[i] > fub[i - 1]:
            trend[i] = 1
        elif trend[i - 1] == 1 and c[i] < flb[i - 1]:
            trend[i] = -1
        else:
            trend[i] = trend[i - 1]
    pos = trend.copy()
    if not long_short:
        pos[pos < 0] = 0
    pos[:period] = 0                                     # warm-up: no trades
    return pd.Series(pos, index=df.index)


def ema_signal(df: pd.DataFrame, fast=20, slow=50, long_short=True) -> pd.Series:
    c = df["close"]
    f, s = c.ewm(span=fast, adjust=False).mean(), c.ewm(span=slow, adjust=False).mean()
    pos = np.where(f > s, 1, -1 if long_short else 0)
    pos = pd.Series(pos, index=df.index)
    pos.iloc[:slow] = 0                                  # warm-up
    return pos


# =================================================================== futures engine
def run_futures_position(name, signal: pd.Series, idx: pd.DataFrame, fut: pd.DataFrame,
                         slip_mult=1.0) -> StrategyResult:
    """Trade Nifty futures to follow `signal` (decided at close of day t, executed at open of t+1).

    Contract used: nearest expiry strictly after the entry day. A position is rolled to the next
    contract at the close of the expiring contract's last day (both legs are charged).
    """
    dates = list(idx.index)
    target = signal.shift(1).fillna(0).astype(int)
    fut_i = fut.set_index(["date", "expiry"]).sort_index()
    exps_by_date = fut.groupby("date")["expiry"].apply(lambda s: sorted(s.unique())).to_dict()

    gross = pd.Series(0.0, index=idx.index)
    cost = pd.Series(0.0, index=idx.index)
    trades = []
    pos, cur = 0, None

    def px(d, e, col):
        try:
            v = fut_i.at[(d, e), col]
            return float(v) if v and v > 0 else np.nan
        except KeyError:
            return np.nan

    def charge(d, side, price):
        leg = leg_cost(d, "FUT", side, price, cur["qty"], slip_mult)
        s = sum_costs([leg])
        cost[d] += s["total"]
        cur["fees"] += s["fees"]
        cur["slip"] += s["slippage"]

    def close_trade(d, exit_price):
        trades.append([name, cur["entry_date"], d, "LONG" if cur["dir"] > 0 else "SHORT",
                       cur["entry_price"], exit_price, cur["qty"], cur["gross"],
                       cur["fees"], cur["slip"], cur["fees"] + cur["slip"],
                       cur["gross"] - cur["fees"] - cur["slip"], f"rolls={cur['rolls']}"])

    for d in dates:
        want = int(target[d])
        exps = exps_by_date.get(d, [])

        # ---- 1) trade at today's open
        if want != pos:
            if pos != 0:
                p = px(d, cur["exp"], "open")
                p = cur["mark"] if np.isnan(p) else p
                pnl = pos * cur["qty"] * (p - cur["mark"])
                gross[d] += pnl
                cur["gross"] += pnl
                charge(d, "S" if pos > 0 else "B", p)
                close_trade(d, p)
                pos, cur = 0, None
            if want != 0:
                nxt = [e for e in exps if e > d]
                p = px(d, nxt[0], "open") if nxt else np.nan
                if nxt and not np.isnan(p):
                    cur = dict(dir=want, exp=nxt[0], qty=C.lot_size_on(d), entry_date=d,
                               entry_price=p, mark=p, gross=0.0, fees=0.0, slip=0.0, rolls=0)
                    pos = want
                    charge(d, "B" if want > 0 else "S", p)

        # ---- 2) mark to today's close
        if pos != 0:
            c = px(d, cur["exp"], "close")
            if not np.isnan(c):
                pnl = pos * cur["qty"] * (c - cur["mark"])
                gross[d] += pnl
                cur["gross"] += pnl
                cur["mark"] = c

            # ---- 3) roll at expiry (close old contract, open next, same close)
            if d == cur["exp"]:
                charge(d, "S" if pos > 0 else "B", cur["mark"])
                nxt = [e for e in exps if e > d]
                newc = px(d, nxt[0], "close") if nxt else np.nan
                if nxt and not np.isnan(newc):
                    cur["exp"], cur["mark"] = nxt[0], newc
                    cur["rolls"] += 1
                    charge(d, "B" if pos > 0 else "S", newc)
                else:
                    close_trade(d, cur["mark"])
                    pos, cur = 0, None

    if pos != 0:                                         # still open at the end: close at last mark
        d = dates[-1]
        charge(d, "S" if pos > 0 else "B", cur["mark"])
        close_trade(d, cur["mark"])

    return StrategyResult(name, _trade_df(trades), gross, cost)


def supertrend_futures(idx, fut, slip_mult=1.0):
    sig = supertrend_signal(idx, long_short=C.LONG_SHORT, **C.SUPERTREND)
    return run_futures_position("Supertrend", sig, idx, fut, slip_mult)


def ema_crossover_futures(idx, fut, slip_mult=1.0):
    sig = ema_signal(idx, long_short=C.LONG_SHORT, **C.EMA)
    return run_futures_position("EMA 20/50", sig, idx, fut, slip_mult)


# =================================================================== option strategies
def _index_options(opt: pd.DataFrame) -> pd.DataFrame:
    return opt.set_index(["date", "expiry", "strike", "opt_type"]).sort_index()


def _row(opt_i, d, e, k, t):
    try:
        return opt_i.loc[(d, e, k, t)]
    except KeyError:
        return None


def _strikes(opt_i, d, e):
    try:
        return np.sort(opt_i.loc[(d, e)].index.get_level_values(0).unique().to_numpy())
    except KeyError:
        return np.array([])


def short_straddle_expiry_day(idx, opt, slip_mult=1.0) -> StrategyResult:
    """Expiry day: sell ATM call + put at the OPEN, buy both back at the CLOSE."""
    name = "Expiry-day short straddle"
    opt_i = _index_options(opt)
    gross = pd.Series(0.0, index=idx.index)
    cost = pd.Series(0.0, index=idx.index)
    rows = []
    for exp in sorted(opt["expiry"].unique()):
        exp = pd.Timestamp(exp)
        if exp not in idx.index:
            continue
        strikes = _strikes(opt_i, exp, exp)
        if len(strikes) == 0:
            continue
        spot = idx.at[exp, "open"]                       # known at entry time
        atm = strikes[np.abs(strikes - spot).argmin()]
        ce, pe = _row(opt_i, exp, exp, atm, "CE"), _row(opt_i, exp, exp, atm, "PE")
        if ce is None or pe is None or ce["open"] <= 0 or pe["open"] <= 0:
            continue
        qty = C.lot_size_on(exp)
        entry, exit_ = ce["open"] + pe["open"], ce["close"] + pe["close"]
        g = (entry - exit_) * qty
        legs = [leg_cost(exp, "OPT", "S", ce["open"], qty, slip_mult),
                leg_cost(exp, "OPT", "S", pe["open"], qty, slip_mult),
                leg_cost(exp, "OPT", "B", ce["close"], qty, slip_mult),
                leg_cost(exp, "OPT", "B", pe["close"], qty, slip_mult)]
        s = sum_costs(legs)
        gross[exp] += g
        cost[exp] += s["total"]
        rows.append([name, exp, exp, "SHORT", entry, exit_, qty, g, s["fees"], s["slippage"],
                     s["total"], g - s["total"], f"ATM {int(atm)}"])
    return StrategyResult(name, _trade_df(rows), gross, cost)


def weekly_short_strangle(idx, opt, otm_pct=None, slip_mult=1.0) -> StrategyResult:
    """First trading day of the expiry week: sell OTM call + put at the OPEN, hold to expiry.
    Exit value = intrinsic at the expiry-day index close (cash settled, no exit charges)."""
    otm_pct = C.STRANGLE_OTM_PCT if otm_pct is None else otm_pct
    name = "Weekly short strangle"
    opt_i = _index_options(opt)
    expiries = [pd.Timestamp(e) for e in sorted(opt["expiry"].unique())]
    gross = pd.Series(0.0, index=idx.index)
    cost = pd.Series(0.0, index=idx.index)
    rows = []
    for prev, exp in zip(expiries[:-1], expiries[1:]):
        if (exp - prev).days > C.STRANGLE_MAX_GAP_DAYS or exp not in idx.index:
            continue
        after = idx.index[idx.index > prev]
        if len(after) == 0 or after[0] >= exp:
            continue
        d0 = after[0]
        strikes = _strikes(opt_i, d0, exp)
        if len(strikes) == 0:
            continue
        spot = idx.at[d0, "open"]
        calls = strikes[strikes >= spot * (1 + otm_pct)]
        puts = strikes[strikes <= spot * (1 - otm_pct)]
        if len(calls) == 0 or len(puts) == 0:
            continue
        kc, kp = calls.min(), puts.max()
        ce, pe = _row(opt_i, d0, exp, kc, "CE"), _row(opt_i, d0, exp, kp, "PE")
        if ce is None or pe is None or ce["open"] <= 0 or pe["open"] <= 0:
            continue
        qty = C.lot_size_on(d0)
        s_t = idx.at[exp, "close"]
        payoff = max(s_t - kc, 0) + max(kp - s_t, 0)
        entry = ce["open"] + pe["open"]
        g = (entry - payoff) * qty
        s = sum_costs([leg_cost(d0, "OPT", "S", ce["open"], qty, slip_mult),
                       leg_cost(d0, "OPT", "S", pe["open"], qty, slip_mult)])
        gross[exp] += g
        cost[d0] += s["total"]
        rows.append([name, d0, exp, "SHORT", entry, payoff, qty, g, s["fees"], s["slippage"],
                     s["total"], g - s["total"], f"{int(kp)}PE/{int(kc)}CE"])
    return StrategyResult(name, _trade_df(rows), gross, cost)


# =================================================================== benchmarks
def buy_and_hold(idx, capital=C.CAPITAL) -> StrategyResult:
    """Buy Nifty with the full capital at the first open, hold to the end. No costs (generous)."""
    units = capital / idx["open"].iloc[0]
    g = (idx["close"].diff() * units)
    g.iloc[0] = (idx["close"].iloc[0] - idx["open"].iloc[0]) * units
    tr = _trade_df([["Buy & hold Nifty", idx.index[0], idx.index[-1], "LONG", idx["open"].iloc[0],
                     idx["close"].iloc[-1], units, g.sum(), 0, 0, 0, g.sum(), "unleveraged, no costs"]])
    return StrategyResult("Buy & hold Nifty", tr, g, pd.Series(0.0, index=idx.index))


def random_entry(idx, fut, ref_trades: pd.DataFrame, n_sims=100, seed=0, slip_mult=1.0):
    """Random-direction futures trades with the SAME number of trades and holding periods
    (in trading days) as `ref_trades`, placed at random times. Returns a list of results."""
    rng = np.random.default_rng(seed)
    pos_of = {d: i for i, d in enumerate(idx.index)}
    durs = np.array([max(1, pos_of[x] - pos_of[e]) for e, x in
                     zip(ref_trades["entry_date"], ref_trades["exit_date"])])
    n, N = len(durs), len(idx)
    free = N - 2 - durs.sum()
    if n == 0 or free < 0:
        raise ValueError("reference trades do not fit in the sample; pick another reference")
    out = []
    for _ in range(n_sims):
        order = rng.permutation(durs)
        cuts = np.sort(rng.integers(0, free + 1, size=n))
        gaps = np.diff(np.r_[0, cuts])
        sig = np.zeros(N, dtype=int)
        cursor = 1
        for g, dur in zip(gaps, order):
            start = cursor + g                           # first day we HOLD (executed at open)
            sig[start - 1:start - 1 + dur] = rng.choice([-1, 1])   # decided one day earlier
            cursor = start + dur
        out.append(run_futures_position("Random entry", pd.Series(sig, index=idx.index),
                                        idx, fut, slip_mult))
    return out
