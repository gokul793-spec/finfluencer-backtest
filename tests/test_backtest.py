import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import data_loader as dl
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
    assert set(days.dt.weekday) == {3}                            # synthetic 2019-21 are Thursdays


# ------------------------------------------------------------------ benchmark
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
