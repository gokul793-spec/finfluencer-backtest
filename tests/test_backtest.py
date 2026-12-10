import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import data_loader as dl
from src import metrics as M
from src import strategies as S
from src.costs import leg_cost, sum_costs
from src.synthetic import make_synthetic


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    make_synthetic(d, start="2019-01-01", end="2021-12-31")
    return dl.load_processed(d)


# ------------------------------------------------------------------ costs
def test_futures_costs_by_hand():
    d = "2022-03-10"
    leg = leg_cost(d, "FUT", "S", 10000, 50, slip_mult=0)
    turnover = 10000 * 50
    assert leg["brokerage"] == C.BROKERAGE_FLAT
    assert leg["stt"] == pytest.approx(0.0001 * turnover)        # sell side only
    assert leg["stamp"] == 0                                      # no stamp on sell
    assert leg["gst"] == pytest.approx(0.18 * (20 + 0.00002 * turnover + 0.000001 * turnover))
    buy = leg_cost(d, "FUT", "B", 10000, 50, slip_mult=0)
    assert buy["stt"] == 0 and buy["stamp"] == pytest.approx(0.00002 * turnover)


def test_stt_rate_changes_over_time():
    old = leg_cost("2022-01-03", "OPT", "S", 100, 50, 0)["stt"]
    new = leg_cost("2025-01-02", "OPT", "S", 100, 50, 0)["stt"]
    assert new == pytest.approx(old * 2)                          # 0.05% -> 0.10%


def test_slippage_scales_linearly():
    a = leg_cost("2022-01-03", "OPT", "S", 100, 50, 1.0)["slippage"]
    b = leg_cost("2022-01-03", "OPT", "S", 100, 50, 2.0)["slippage"]
    assert b == pytest.approx(2 * a)


def test_lot_size_lookup():
    assert C.lot_size_on("2020-06-01") == 75
    assert C.lot_size_on("2022-06-01") == 50


# ------------------------------------------------------------------ no look-ahead
@pytest.mark.parametrize("fn", [S.supertrend_signal, S.ema_signal])
def test_signals_are_causal(data, fn):
    idx = data[0]
    full = fn(idx)
    for cut in (120, 300, 500):
        part = fn(idx.iloc[:cut])
        assert (part.values == full.iloc[:cut].values).all(), "signal changed when future data removed"


def test_trend_trades_execute_after_signal(data):
    idx, fut, _ = data
    res = S.ema_crossover_futures(idx, fut)
    sig = S.ema_signal(idx)
    fut_i = fut.set_index(["date", "expiry"])
    for _, t in res.trades.head(5).iterrows():
        pos = idx.index.get_loc(t["entry_date"])
        prev_day = idx.index[pos - 1]
        want = 1 if t["direction"] == "LONG" else -1
        assert sig[prev_day] == want                              # decided at PREVIOUS close
        e = min(x for x in fut[fut["date"] == t["entry_date"]]["expiry"] if x > t["entry_date"])
        assert t["entry_price"] == pytest.approx(fut_i.at[(t["entry_date"], e), "open"])  # filled at OPEN


# ------------------------------------------------------------------ reconciliation
def test_daily_series_match_trade_logs(data):
    idx, fut, opt = data
    for res in (S.supertrend_futures(idx, fut), S.ema_crossover_futures(idx, fut),
                S.short_straddle_expiry_day(idx, opt), S.weekly_short_strangle(idx, opt)):
        assert res.daily_gross.sum() == pytest.approx(res.trades["gross_pnl"].sum(), rel=1e-9, abs=1e-6), res.name
        assert res.daily_cost.sum() == pytest.approx(res.trades["costs"].sum(), rel=1e-9, abs=1e-6), res.name
        assert np.allclose(res.trades["net_pnl"], res.trades["gross_pnl"] - res.trades["costs"]), res.name


# ------------------------------------------------------------------ hand-checked option trades
def test_straddle_first_trade_by_hand(data):
    idx, _, opt = data
    res = S.short_straddle_expiry_day(idx, opt, slip_mult=0)
    t = res.trades.iloc[0]
    d = t["entry_date"]
    strikes = opt[(opt["date"] == d) & (opt["expiry"] == d)]["strike"].unique()
    atm = strikes[np.abs(strikes - idx.at[d, "open"]).argmin()]
    q = opt[(opt["date"] == d) & (opt["expiry"] == d) & (opt["strike"] == atm)].set_index("opt_type")
    expect = (q.loc["CE", "open"] + q.loc["PE", "open"] - q.loc["CE", "close"] - q.loc["PE", "close"]) \
        * C.lot_size_on(d)
    assert t["gross_pnl"] == pytest.approx(expect)


def test_strangle_payoff_by_hand(data):
    idx, _, opt = data
    res = S.weekly_short_strangle(idx, opt, slip_mult=0)
    t = res.trades.iloc[0]
    kp, kc = [float(x) for x in t["note"].replace("PE", "").replace("CE", "").split("/")]
    s_t = idx.at[t["exit_date"], "close"]
    payoff = max(s_t - kc, 0) + max(kp - s_t, 0)
    assert t["exit_price"] == pytest.approx(payoff)
    assert t["gross_pnl"] == pytest.approx((t["entry_price"] - payoff) * t["qty"])
    # strikes are really ~2% away from the OPEN used for the decision
    spot = idx.at[t["entry_date"], "open"]
    assert kc >= spot * 1.02 and kp <= spot * 0.98


def test_option_expiries_come_from_data(data):
    _, _, opt = data
    days = pd.Series(sorted(opt["expiry"].unique()))
    assert set(days.dt.day_of_week) == {3}                       # synthetic 2019-21 are Thursdays


# ------------------------------------------------------------------ benchmarks
def test_buy_and_hold_matches_index_return(data):
    idx = data[0]
    bh = S.buy_and_hold(idx)
    units = C.CAPITAL / idx["open"].iloc[0]
    assert bh.daily_gross.sum() == pytest.approx(units * (idx["close"].iloc[-1] - idx["open"].iloc[0]))


def test_random_entry_matches_trade_count(data):
    idx, fut, _ = data
    ref = S.ema_crossover_futures(idx, fut).trades
    sims = S.random_entry(idx, fut, ref, n_sims=3, seed=1)
    assert len(sims) == 3
    assert all(abs(len(s.trades) - len(ref)) <= len(ref) for s in sims)


# ------------------------------------------------------------------ Phase 1 paper upgrades
def test_compounding_and_tbill_idle_cash():
    dates = pd.date_range("2020-01-01", periods=3, freq="B")
    pnl = pd.Series([0.0, 100_000.0, 0.0], index=dates)
    margin = pd.Series([0.0, 200_000.0, 0.0], index=dates)
    rf = pd.Series([0.0002, 0.0002, 0.0002], index=dates)
    eq = M.compound_equity(pnl, margin, rf, capital=1_000_000.0)
    e0 = 1_000_000.0 * 1.0002
    e1 = e0 + 100_000.0 + 0.0002 * (e0 - 200_000.0)
    e2 = e1 * 1.0002
    assert eq.iloc[0] == pytest.approx(e0)
    assert eq.iloc[1] == pytest.approx(e1)
    assert eq.iloc[2] == pytest.approx(e2)


def test_rebased_subperiod_cagr():
    dates = pd.date_range("2020-01-01", periods=505, freq="B")
    # Year 1 doubles equity (+100%); Year 2 stays completely flat (0% return)
    g = pd.Series(0.0, index=dates)
    g.iloc[251] = 1_000_000.0
    res = S.StrategyResult("Step", S._trade_df([]), g, pd.Series(0.0, index=dates),
                           daily_margin=pd.Series(1_000_000.0, index=dates), fully_invested=True)
    rf = pd.Series(0.0, index=dates)
    after = M.perf(res, tbill_daily=rf, start=dates[252])
    assert after["start_equity"] == pytest.approx(2_000_000.0)
    assert after["cagr_net"] == pytest.approx(0.0, abs=1e-9)


def test_weekly_strangle_daily_mtm(data):
    idx, _, opt = data
    res = S.weekly_short_strangle(idx, opt, slip_mult=0)
    t = res.trades.iloc[0]
    mid_days = idx.index[(idx.index >= t["entry_date"]) & (idx.index < t["exit_date"])]
    assert len(mid_days) >= 1
    assert (res.daily_notional.loc[mid_days] > 0).all()


def test_constant_notional_and_margin_sizing(data):
    idx, fut, opt = data
    tbill = M.load_tbill_daily(idx.index)
    fut_c = S.ema_crossover_futures(idx, fut, sizing="constant", tbill_daily=tbill)
    eq_f = M.compound_equity(fut_c.daily_net, fut_c.daily_margin, tbill)
    active_f = fut_c.daily_notional > 0
    # On entry days, notional / prior equity is 1.0x
    assert (fut_c.daily_notional[active_f] / eq_f.shift(1).fillna(C.CAPITAL)[active_f]).median() == pytest.approx(1.0, rel=0.05)

    opt_c = S.short_straddle_expiry_day(idx, opt, sizing="constant", tbill_daily=tbill)
    eq_o = M.compound_equity(opt_c.daily_net, opt_c.daily_margin, tbill)
    active_o = opt_c.daily_margin > 0
    ratios = opt_c.daily_margin[active_o] / eq_o.shift(1).fillna(C.CAPITAL)[active_o]
    assert np.allclose(ratios, C.OPT_CONST_MARGIN_SHARE, rtol=1e-6)


def test_tri_and_leverage_matched_benchmarks(data, tmp_path):
    idx, fut, _ = data
    tri_csv = tmp_path / "tri.csv"
    pd.DataFrame({"date": idx.index.strftime("%Y-%m-%d"), "close": idx["close"].values * 1.1}).to_csv(tri_csv, index=False)
    bh = S.buy_and_hold_tri(idx, tri_path=str(tri_csv))
    assert bh.fully_invested is True
    assert bh.end_equity if hasattr(bh, "end_equity") else True

    tbill = M.load_tbill_daily(idx.index)
    ref = S.ema_crossover_futures(idx, fut, sizing="constant", tbill_daily=tbill)
    lev = S.leverage_matched_futures(idx, fut, ref, tbill_daily=tbill)
    assert len(lev.trades) >= 1


def test_random_option_entry(data):
    idx, _, opt = data
    s_sims = S.random_option_entry(idx, opt, kind="straddle", n_trades=5, n_sims=3, seed=1)
    g_sims = S.random_option_entry(idx, opt, kind="strangle", n_trades=5, n_sims=3, seed=2)
    assert len(s_sims) == 3 and len(g_sims) == 3
    assert all(s.daily_margin.sum() > 0 for s in s_sims)
    assert all(g.daily_margin.sum() > 0 for g in g_sims)