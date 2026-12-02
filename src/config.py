"""Central settings. Every number here is an ASSUMPTION you must be able to defend in the report.

Items marked VERIFY are from memory / approximate. Check them against NSE circulars,
SEBI circulars and your broker's charge sheet, then write the source in your report.
"""
import pandas as pd

# ---------------------------------------------------------------- general
CAPITAL = 1_000_000.0          # fixed capital base (Rs) used to turn Rs P&L into returns
RISK_FREE = 0.065              # annual, used in Sharpe (approx. Indian T-bill yield)
TRADING_DAYS = 252
START = "2019-01-01"
END = "2025-12-31"
SEBI_REFORM_DATE = pd.Timestamp("2024-11-20")   # VERIFY: effective date of Nov-2024 F&O measures
SLIPPAGE_MULTS = (0.5, 1.0, 2.0)

# ---------------------------------------------------------------- lot sizes (VERIFY every row)
# (effective_from, lot_size) for Nifty. The new-format bhavcopy (from mid-2024) also has a
# lot-size column (NewBrdLotQty) which you can use to cross-check the later rows.
LOT_SIZES = [
    ("2019-01-01", 75),
    ("2021-07-01", 50),
    ("2024-04-26", 25),
    ("2024-11-20", 75),
]


def lot_size_on(d) -> int:
    d = pd.Timestamp(d)
    size = LOT_SIZES[0][1]
    for eff, s in LOT_SIZES:
        if pd.Timestamp(eff) <= d:
            size = s
    return size


# ---------------------------------------------------------------- strategy parameters
SUPERTREND = dict(period=10, mult=3.0)
EMA = dict(fast=20, slow=50)
LONG_SHORT = True               # trend strategies flip long<->short (False = long/flat)
STRANGLE_OTM_PCT = 0.02         # strangle strikes ~2% away from spot
STRANGLE_MAX_GAP_DAYS = 10      # only treat expiries <=10 days apart as "weekly"

# ---------------------------------------------------------------- costs (VERIFY all)
BROKERAGE_FLAT = 20.0           # Rs per executed order (discount-broker style)
FUT_SLIP_POINTS = 1.0           # Nifty points per side per unit
OPT_SLIP_PCT = 0.005            # 0.5% of premium per side ...
OPT_SLIP_MIN_POINTS = 0.5       # ... but at least 0.5 points

# Rates effective from a date; the latest row <= trade date applies.
COST_SCHEDULE = [
    dict(eff="2019-01-01",
         fut_stt_sell=0.0001, opt_stt_sell=0.0005,      # STT on sell side (options: on premium)
         fut_exch=0.00002, opt_exch=0.0005,             # NSE transaction charges
         sebi=0.000001, stamp_fut=0.00002, stamp_opt=0.00003, gst=0.18),
    dict(eff="2023-04-01", fut_stt_sell=0.000125, opt_stt_sell=0.000625),   # Finance Act 2023 STT hike
    dict(eff="2024-10-01", fut_stt_sell=0.0002, opt_stt_sell=0.001,         # Budget 2024 STT hike
         fut_exch=0.0000173, opt_exch=0.0003503),                           # NSE flat transaction charges
]
