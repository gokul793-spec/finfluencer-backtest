"""Strategies + benchmarks. Every function returns a StrategyResult.

NO-LOOK-AHEAD RULES:
  * Trend signals use data up to the close of day t and are executed at the OPEN of day t+1.
  * Strike selection uses the index OPEN of the entry day (known when the order is placed).
  * Option strategies use that day's option OPEN as entry price and CLOSE/expiry value as exit.
  * Weekly short strangle is marked to market daily using closing option prices from entry to expiry.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C
from .costs import leg_cost, sum_costs
from .metrics import compound_equity, load_tbill_daily

TRADE_COLS = ["strategy", "entry_date", "exit_date", "direction", "entry_price", "exit_price",
              "qty", "gross_pnl", "fees", "slippage", "costs", "net_pnl", "note"]


@dataclass
class StrategyResult:
    name: str
    trades: pd.DataFrame
    daily_gross: pd.Series
    daily_cost: pd.Series
    daily_margin: pd.Series = None
    daily_notional: pd.Series = None
    fully_invested: bool = False

    def __post_init__(self):
        if self.daily_margin is None:
            self.daily_margin = pd.Series(0.0, index=self.daily_gross.index)
        if self.daily_notional is None:
            self.daily_notional = pd.Series(0.0, index=self.daily_gross.index)

    @property
    def daily_net(self) -> pd.Series:
        return self.daily_gross - self.daily_cost


def _trade_df(rows):
    return pd.DataFrame(rows, columns=TRADE_COLS)


def _tbill_arr(dates: pd.DatetimeIndex, tbill_daily: pd.Series = None) -> np.ndarray:
    s = load_tbill_daily(dates) if tbill_daily is None else tbill_daily.reindex(dates).ffill().bfill()
    return s.to_numpy(dtype=float)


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
                         slip_mult=1.0, sizing: str = "one_lot",
                         notional_mult: float = C.FUT_CONST_NOTIONAL_MULT,
                         tbill_daily: pd.Series = None) -> StrategyResult:
    """Trade Nifty futures to follow `signal` (decided at close of day t, executed at open of t+1).

    sizing:
      * "one_lot": 1 Nifty lot per trade (retail follower sizing).
      * "constant": continuous quantity = (notional_mult * running_equity) / entry_price.
    """
    dates = list(idx.index)
    target = signal.shift(1).fillna(0).astype(int)
    rf = _tbill_arr(idx.index, tbill_daily)
    fut_i = fut.set_index(["date", "expiry"]).sort_index()
    exps_by_date = fut.groupby("date")["expiry"].apply(lambda s: sorted(s.unique())).to_dict()

    gross = pd.Series(0.0, index=idx.index)
    cost = pd.Series(0.0, index=idx.index)
    margin = pd.Series(0.0, index=idx.index)
    notional = pd.Series(0.0, index=idx.index)
    trades = []
    pos, cur = 0, None
    eq = float(C.CAPITAL)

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

    for i, d in enumerate(dates):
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
                    qty = float(C.lot_size_on(d)) if sizing == "one_lot" else max(eq, 0.0) * notional_mult / p
                    cur = dict(dir=want, exp=nxt[0], qty=qty, entry_date=d,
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

            notional[d] = abs(cur["qty"]) * cur["mark"]
            margin[d] = notional[d] * C.FUT_MARGIN_PCT

            # ---- 3) roll at expiry (close old contract, open next, same close)
            if d == cur["exp"]:
                charge(d, "S" if pos > 0 else "B", cur["mark"])
                nxt = [e for e in exps if e > d]
                newc = px(d, nxt[0], "close") if nxt else np.nan
                if nxt and not np.isnan(newc):
                    cur["exp"], cur["mark"] = nxt[0], newc
                    if sizing == "constant":
                        est_eq = eq + gross[d] - cost[d]
                        cur["qty"] = max(est_eq, 0.0) * notional_mult / newc
                        notional[d] = abs(cur["qty"]) * newc
                        margin[d] = notional[d] * C.FUT_MARGIN_PCT
                    cur["rolls"] += 1
                    charge(d, "B" if pos > 0 else "S", newc)
                else:
                    close_trade(d, cur["mark"])
                    pos, cur = 0, None

        idle = max(eq - margin[d], 0.0)
        eq = eq + gross[d] - cost[d] + rf[i] * idle

    if pos != 0:                                         # still open at the end: close at last mark
        d = dates[-1]
        charge(d, "S" if pos > 0 else "B", cur["mark"])
        close_trade(d, cur["mark"])

    return StrategyResult(name, _trade_df(trades), gross, cost, margin, notional)


def supertrend_futures(idx, fut, slip_mult=1.0, sizing="one_lot", tbill_daily=None):
    sig = supertrend_signal(idx, long_short=C.LONG_SHORT, **C.SUPERTREND)
    label = "Supertrend" if sizing == "one_lot" else "Supertrend (const-notional)"
    return run_futures_position(label, sig, idx, fut, slip_mult=slip_mult,
                                sizing=sizing, tbill_daily=tbill_daily)


def ema_crossover_futures(idx, fut, slip_mult=1.0, sizing="one_lot", tbill_daily=None):
    sig = ema_signal(idx, long_short=C.LONG_SHORT, **C.EMA)
    label = "EMA 20/50" if sizing == "one_lot" else "EMA 20/50 (const-notional)"
    return run_futures_position(label, sig, idx, fut, slip_mult=slip_mult,
                                sizing=sizing, tbill_daily=tbill_daily)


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


def _opt_margin_pct(d: pd.Timestamp, exp: pd.Timestamp) -> float:
    elm = C.SEBI_ELM_EXPIRY_PCT if (d == exp and exp >= C.SEBI_REFORM_DATE) else 0.0
    return C.OPT_SHORT_MARGIN_PCT + elm


def short_straddle_expiry_day(idx, opt, slip_mult=1.0, sizing: str = "one_lot",
                              tbill_daily: pd.Series = None) -> StrategyResult:
    """Expiry day: sell ATM call + put at the OPEN, buy both back at the CLOSE."""
    name = "Expiry-day short straddle" if sizing == "one_lot" else "Expiry-day short straddle (const-margin)"
    opt_i = _index_options(opt)
    rf = _tbill_arr(idx.index, tbill_daily)
    expiry_set = {pd.Timestamp(e) for e in opt["expiry"].unique()}

    gross = pd.Series(0.0, index=idx.index)
    cost = pd.Series(0.0, index=idx.index)
    margin = pd.Series(0.0, index=idx.index)
    notional = pd.Series(0.0, index=idx.index)
    rows = []
    eq = float(C.CAPITAL)

    for i, d in enumerate(idx.index):
        if d in expiry_set:
            strikes = _strikes(opt_i, d, d)
            if len(strikes) > 0:
                spot = float(idx.at[d, "open"])
                atm = strikes[np.abs(strikes - spot).argmin()]
                ce, pe = _row(opt_i, d, d, atm, "CE"), _row(opt_i, d, d, atm, "PE")
                if ce is not None and pe is not None and ce["open"] > 0 and pe["open"] > 0:
                    m_pct = _opt_margin_pct(d, d)
                    if sizing == "one_lot":
                        qty = float(C.lot_size_on(d))
                    else:
                        qty = (C.OPT_CONST_MARGIN_SHARE * max(eq, 0.0)) / (spot * m_pct)
                    entry, exit_ = float(ce["open"] + pe["open"]), float(ce["close"] + pe["close"])
                    g = (entry - exit_) * qty
                    legs = [leg_cost(d, "OPT", "S", ce["open"], qty, slip_mult),
                            leg_cost(d, "OPT", "S", pe["open"], qty, slip_mult),
                            leg_cost(d, "OPT", "B", ce["close"], qty, slip_mult),
                            leg_cost(d, "OPT", "B", pe["close"], qty, slip_mult)]
                    s = sum_costs(legs)
                    gross[d] += g
                    cost[d] += s["total"]
                    notional[d] = qty * spot
                    margin[d] = qty * spot * m_pct
                    rows.append([name, d, d, "SHORT", entry, exit_, qty, g, s["fees"], s["slippage"],
                                 s["total"], g - s["total"], f"ATM {int(atm)}"])
        idle = max(eq - margin[d], 0.0)
        eq = eq + gross[d] - cost[d] + rf[i] * idle

    return StrategyResult(name, _trade_df(rows), gross, cost, margin, notional)


def weekly_short_strangle(idx, opt, otm_pct=None, slip_mult=1.0, sizing: str = "one_lot",
                          tbill_daily: pd.Series = None) -> StrategyResult:
    """First trading day of the expiry week: sell OTM call + put at the OPEN, hold to expiry.
    Marked to market daily using closing option prices; settles at intrinsic at expiry close.
    """
    otm_pct = C.STRANGLE_OTM_PCT if otm_pct is None else otm_pct
    name = "Weekly short strangle" if sizing == "one_lot" else "Weekly short strangle (const-margin)"
    opt_i = _index_options(opt)
    rf = _tbill_arr(idx.index, tbill_daily)
    expiries = [pd.Timestamp(e) for e in sorted(opt["expiry"].unique())]

    # Map entry_date d0 -> expiry exp for eligible weekly cycles
    entry_to_exp = {}
    for prev, exp in zip(expiries[:-1], expiries[1:]):
        if (exp - prev).days > C.STRANGLE_MAX_GAP_DAYS or exp not in idx.index:
            continue
        after = idx.index[idx.index > prev]
        if len(after) == 0 or after[0] >= exp:
            continue
        entry_to_exp[after[0]] = exp

    gross = pd.Series(0.0, index=idx.index)
    cost = pd.Series(0.0, index=idx.index)
    margin = pd.Series(0.0, index=idx.index)
    notional = pd.Series(0.0, index=idx.index)
    rows = []
    active = []   # list of active strangle dicts
    eq = float(C.CAPITAL)

    for i, d in enumerate(idx.index):
        # 1) Open new weekly strangle if d is the first day of an expiry week
        if d in entry_to_exp:
            exp = entry_to_exp[d]
            strikes = _strikes(opt_i, d, exp)
            if len(strikes) > 0:
                spot = float(idx.at[d, "open"])
                calls = strikes[strikes >= spot * (1 + otm_pct)]
                puts = strikes[strikes <= spot * (1 - otm_pct)]
                if len(calls) > 0 and len(puts) > 0:
                    kc, kp = float(calls.min()), float(puts.max())
                    ce, pe = _row(opt_i, d, exp, kc, "CE"), _row(opt_i, d, exp, kp, "PE")
                    if ce is not None and pe is not None and ce["open"] > 0 and pe["open"] > 0:
                        m_pct0 = _opt_margin_pct(d, exp)
                        if sizing == "one_lot":
                            qty = float(C.lot_size_on(d))
                        else:
                            qty = (C.OPT_CONST_MARGIN_SHARE * max(eq, 0.0)) / (spot * m_pct0)
                        entry = float(ce["open"] + pe["open"])
                        s = sum_costs([leg_cost(d, "OPT", "S", ce["open"], qty, slip_mult),
                                       leg_cost(d, "OPT", "S", pe["open"], qty, slip_mult)])
                        cost[d] += s["total"]
                        active.append(dict(d0=d, exp=exp, kc=kc, kp=kp, qty=qty,
                                           entry=entry, prev_mark=entry,
                                           fees=s["fees"], slip=s["slippage"], total_cost=s["total"]))

        # 2) Mark all active strangles to today's close (or settle at expiry)
        still_active = []
        s_d = float(idx.at[d, "close"])
        for pos in active:
            exp = pos["exp"]
            qty = pos["qty"]
            notional[d] += qty * s_d
            margin[d] += qty * s_d * _opt_margin_pct(d, exp)

            if d == exp:
                curr_mark = max(s_d - pos["kc"], 0.0) + max(pos["kp"] - s_d, 0.0)
            else:
                ce_d = _row(opt_i, d, exp, pos["kc"], "CE")
                pe_d = _row(opt_i, d, exp, pos["kp"], "PE")
                if ce_d is not None and pe_d is not None and ce_d["close"] > 0 and pe_d["close"] > 0:
                    curr_mark = float(ce_d["close"] + pe_d["close"])
                else:
                    curr_mark = pos["prev_mark"]

            gross[d] += (pos["prev_mark"] - curr_mark) * qty
            pos["prev_mark"] = curr_mark

            if d == exp:
                g_tot = (pos["entry"] - curr_mark) * qty
                rows.append([name, pos["d0"], exp, "SHORT", pos["entry"], curr_mark, qty,
                             g_tot, pos["fees"], pos["slip"], pos["total_cost"],
                             g_tot - pos["total_cost"], f"{int(pos['kp'])}PE/{int(pos['kc'])}CE"])
            else:
                still_active.append(pos)
        active = still_active

        idle = max(eq - margin[d], 0.0)
        eq = eq + gross[d] - cost[d] + rf[i] * idle

    return StrategyResult(name, _trade_df(rows), gross, cost, margin, notional)


# =================================================================== benchmarks
def buy_and_hold(idx, capital=C.CAPITAL) -> StrategyResult:
    """Price-index Buy & Hold (kept for backward compatibility in unit tests)."""
    units = capital / idx["open"].iloc[0]
    g = (idx["close"].diff() * units)
    g.iloc[0] = (idx["close"].iloc[0] - idx["open"].iloc[0]) * units
    eq = capital + g.cumsum()
    tr = _trade_df([["Buy & hold Nifty", idx.index[0], idx.index[-1], "LONG", idx["open"].iloc[0],
                     idx["close"].iloc[-1], units, g.sum(), 0, 0, 0, g.sum(), "price index, no costs"]])
    return StrategyResult("Buy & hold Nifty", tr, g, pd.Series(0.0, index=idx.index),
                          daily_margin=eq.copy(), daily_notional=eq.copy(), fully_invested=True)


def buy_and_hold_tri(idx: pd.DataFrame, tri_path: str = C.NIFTY_TRI_PATH,
                     capital: float = C.CAPITAL) -> StrategyResult:
    """Passive Nifty 50 Total Return Index (dividends reinvested), bought at first close and held.
    If tri_path is None (e.g., --synthetic mode), falls back to idx['close'].
    """
    if tri_path is None:
        tri = idx["close"].astype(float)
        note = "synthetic close fallback"
    else:
        tri = (pd.read_csv(tri_path, parse_dates=["date"])
                 .sort_values("date").set_index("date")["close"].astype(float)
                 .reindex(idx.index).ffill().bfill())
        note = "Nifty 50 TRI, dividends reinvested"
    units = capital / float(tri.iloc[0])
    eq = tri * units
    g = eq.diff().fillna(0.0)
    tr = _trade_df([["Buy & hold Nifty TRI", idx.index[0], idx.index[-1], "LONG",
                     float(tri.iloc[0]), float(tri.iloc[-1]), units, float(g.sum()),
                     0.0, 0.0, 0.0, float(g.sum()), note]])
    return StrategyResult("Buy & hold Nifty TRI", tr, g, pd.Series(0.0, index=idx.index),
                          daily_margin=eq.copy(), daily_notional=eq.copy(), fully_invested=True)


def leverage_matched_futures(idx: pd.DataFrame, fut: pd.DataFrame,
                             ref_result: StrategyResult, tbill_daily: pd.Series = None,
                             slip_mult: float = 1.0) -> StrategyResult:
    """Always-long Nifty futures scaled to match ref_result's average notional / equity ratio."""
    rf_s = load_tbill_daily(idx.index) if tbill_daily is None else tbill_daily
    ref_eq = compound_equity(ref_result.daily_net, ref_result.daily_margin,
                             rf_s, C.CAPITAL, ref_result.fully_invested)
    avg_lev = float((ref_result.daily_notional / ref_eq.replace(0.0, np.nan)).fillna(0.0).mean())
    sig = pd.Series(1, index=idx.index)
    return run_futures_position(f"Lev-matched fut ({ref_result.name})", sig, idx, fut,
                                slip_mult=slip_mult, sizing="constant",
                                notional_mult=avg_lev, tbill_daily=rf_s)


def random_entry(idx, fut, ref_trades: pd.DataFrame, n_sims=C.N_RANDOM_SIMS, seed=0,
                 slip_mult=1.0, sizing="one_lot", tbill_daily=None):
    """Random-direction futures trades with the SAME number of trades and holding periods
    (in trading days) as `ref_trades`, placed at random times.
    """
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
            start = cursor + g
            sig[start - 1:start - 1 + dur] = rng.choice([-1, 1])
            cursor = start + dur
        out.append(run_futures_position("Random entry", pd.Series(sig, index=idx.index),
                                        idx, fut, slip_mult=slip_mult, sizing=sizing,
                                        tbill_daily=tbill_daily))
    return out


def random_option_entry(idx: pd.DataFrame, opt: pd.DataFrame, kind: str,
                        n_trades: int, n_sims: int = C.N_RANDOM_SIMS, seed: int = 0,
                        slip_mult: float = 1.0, sizing: str = "one_lot",
                        tbill_daily: pd.Series = None) -> list:
    """Fast 1,000-simulation random-timing benchmark for short option structures.
    Pre-computes candidate straddles (1-day) or ~2% OTM strangles (nearest weekly expiry)
    across eligible trading days, then samples `n_trades` random entries per simulation.
    """
    rng = np.random.default_rng(seed)
    opt_i = _index_options(opt)
    expiries = np.array(sorted(pd.Timestamp(e) for e in opt["expiry"].unique()))
    dates = idx.index
    N = len(dates)
    pos_of = {d: i for i, d in enumerate(dates)}

    candidates = []
    for i, d in enumerate(dates):
        fut_exps = expiries[expiries >= d]
        if len(fut_exps) == 0:
            continue
        if kind == "straddle":
            exp = fut_exps[0]
            if exp not in pos_of:
                continue
            strikes = _strikes(opt_i, d, exp)
            if len(strikes) == 0:
                continue
            spot = float(idx.at[d, "open"])
            atm = strikes[np.abs(strikes - spot).argmin()]
            ce, pe = _row(opt_i, d, exp, atm, "CE"), _row(opt_i, d, exp, atm, "PE")
            if ce is None or pe is None or ce["open"] <= 0 or pe["open"] <= 0:
                continue
            unit_g = float((ce["open"] + pe["open"]) - (ce["close"] + pe["close"]))
            unit_c = sum_costs([leg_cost(d, "OPT", "S", ce["open"], 1.0, slip_mult),
                                leg_cost(d, "OPT", "S", pe["open"], 1.0, slip_mult),
                                leg_cost(d, "OPT", "B", ce["close"], 1.0, slip_mult),
                                leg_cost(d, "OPT", "B", pe["close"], 1.0, slip_mult)])["total"]
            m_pct = _opt_margin_pct(d, exp)
            candidates.append(dict(i0=i, i1=i, d0=d, spot=spot, m_pct=m_pct,
                                   g_path=np.array([unit_g]), c0=unit_c,
                                   s_path=np.array([float(idx.at[d, "close"])]),
                                   m_path=np.array([m_pct])))
        elif kind == "strangle":
            valid = [e for e in fut_exps if 1 <= (e - d).days <= C.STRANGLE_MAX_GAP_DAYS and e in pos_of]
            if not valid:
                continue
            exp = valid[0]
            strikes = _strikes(opt_i, d, exp)
            if len(strikes) == 0:
                continue
            spot = float(idx.at[d, "open"])
            calls = strikes[strikes >= spot * (1 + C.STRANGLE_OTM_PCT)]
            puts = strikes[strikes <= spot * (1 - C.STRANGLE_OTM_PCT)]
            if len(calls) == 0 or len(puts) == 0:
                continue
            kc, kp = float(calls.min()), float(puts.max())
            ce, pe = _row(opt_i, d, exp, kc, "CE"), _row(opt_i, d, exp, kp, "PE")
            if ce is None or pe is None or ce["open"] <= 0 or pe["open"] <= 0:
                continue
            i1 = pos_of[exp]
            L = i1 - i + 1
            g_path = np.zeros(L)
            s_path = np.zeros(L)
            m_path = np.zeros(L)
            prev_m = float(ce["open"] + pe["open"])
            for k_idx in range(L):
                dk = dates[i + k_idx]
                sk = float(idx.at[dk, "close"])
                s_path[k_idx] = sk
                m_path[k_idx] = _opt_margin_pct(dk, exp)
                if dk == exp:
                    curr_m = max(sk - kc, 0.0) + max(kp - sk, 0.0)
                else:
                    cd, pd_ = _row(opt_i, dk, exp, kc, "CE"), _row(opt_i, dk, exp, kp, "PE")
                    curr_m = float(cd["close"] + pd_["close"]) if (cd is not None and pd_ is not None and cd["close"] > 0 and pd_["close"] > 0) else prev_m
                g_path[k_idx] = prev_m - curr_m
                prev_m = curr_m
            unit_c = sum_costs([leg_cost(d, "OPT", "S", ce["open"], 1.0, slip_mult),
                                leg_cost(d, "OPT", "S", pe["open"], 1.0, slip_mult)])["total"]
            candidates.append(dict(i0=i, i1=i1, d0=d, spot=spot, m_pct=_opt_margin_pct(d, exp),
                                   g_path=g_path, c0=unit_c, s_path=s_path, m_path=m_path))

    if len(candidates) == 0:
        raise ValueError(f"No valid candidate days found for random option kind={kind}")

    replace = n_trades > len(candidates)
    out = []
    empty_trades = _trade_df([])
    for _ in range(n_sims):
        picks = rng.choice(len(candidates), size=n_trades, replace=replace)
        g_arr = np.zeros(N)
        c_arr = np.zeros(N)
        m_arr = np.zeros(N)
        n_arr = np.zeros(N)
        for p_idx in picks:
            c = candidates[p_idx]
            qty = float(C.lot_size_on(c["d0"])) if sizing == "one_lot" else (C.OPT_CONST_MARGIN_SHARE * C.CAPITAL) / (c["spot"] * c["m_pct"])
            sl = slice(c["i0"], c["i1"] + 1)
            g_arr[sl] += c["g_path"] * qty
            c_arr[c["i0"]] += c["c0"] * qty
            n_arr[sl] += c["s_path"] * qty
            m_arr[sl] += c["s_path"] * c["m_path"] * qty
        out.append(StrategyResult(f"Random {kind}", empty_trades,
                                  pd.Series(g_arr, index=dates),
                                  pd.Series(c_arr, index=dates),
                                  pd.Series(m_arr, index=dates),
                                  pd.Series(n_arr, index=dates)))
    return out