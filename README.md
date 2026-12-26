# Do popular finfluencer trading strategies work after realistic costs?

Backtest of four social-media-popular Nifty 50 strategies (2019-2025, daily NSE data only,
no live trading) against buy-and-hold and random-entry benchmarks, with a full cost model.

| # | Strategy | Instrument | Rule (in code) |
|---|----------|-----------|----------------|
| 1 | Expiry-day ATM short straddle | Options | Expiry day: sell ATM CE+PE at the open, buy back at the close |
| 2 | Weekly short strangle | Options | First trading day of expiry week: sell ~2% OTM CE+PE at the open, hold to expiry |
| 3 | Supertrend (10, 3) | Futures | Signal at close, trade next open, flip long/short |
| 4 | 20/50 EMA crossover | Futures | Signal at close, trade next open, flip long/short |

Benchmarks: Nifty buy-and-hold; random-direction futures trades matched to strategy 4's
trade count and holding periods (100 simulations).

## Quick start

```bash
pip install -r requirements.txt
pytest -q                          # 16 tests, should all pass
python run_all.py --synthetic      # smoke test on FAKE data (numbers are meaningless!)
```

## Real run, step by step

1. **Download** (or place files manually in `data/raw/`):
   `python -m src.download --start 2019-01-01 --end 2025-12-31`
   The URLs are untested against the live NSE site; if it fails, download manually and see the docstring.
2. **Build clean tables + 10-date check sheet:** `python build_data.py`
   Compare `report/verification_10_dates.csv` with the NSE website by hand; keep the result for the report.
3. **Check the VERIFY items** below.
4. **Run:** `python run_all.py`  -> everything lands in `results/`.
5. Fill `results/sources_TEMPLATE.csv` (link, views, claimed annual return %), save as
   `results/sources.csv`, rerun to get the claimed-vs-actual table.

## Brief deliverable -> file

| Deliverable | Output |
|---|---|
| Trade log per strategy (date, entry, exit, gross/net P&L) | `results/trades_*.csv` |
| 1. Performance table (CAGR, vol, Sharpe, max DD, win rate, trades, gross vs net) | `results/1_performance.csv` |
| 2. Cost drag | `results/2_cost_drag.csv` |
| 3. Claimed vs actual | `results/3_claimed_vs_actual.csv` |
| 4. Before vs after Nov 2024 | `results/4_before_after_sebi.csv` |
| 5. Slippage 0.5x / 1x / 2x | `results/5_slippage_sensitivity.csv` + chart |
| 6. Benchmarks | `results/6_benchmarks.csv` |
| 7. Equity + drawdown charts | `results/charts/` |

## Things you MUST verify (all are in `src/config.py`)

- **Lot sizes** by date (`LOT_SIZES`): written from memory. Check NSE circulars.
- **Cost rates** (`COST_SCHEDULE`): STT, exchange charges, stamp duty, SEBI fee, GST. Approximate; cite your sources.
- **Reform date** (`SEBI_REFORM_DATE`) and the **bhavcopy format cut-over** (`UDIFF_START` in `src/download.py`).
- **Slippage assumptions** (`FUT_SLIP_POINTS`, `OPT_SLIP_PCT`): choices, not facts. That is why sensitivity is tested.

## Method and known limitations 

- **Fixed capital** (Rs 10 lakh) and 1 lot per trade; returns are P&L / capital, not compounded.
  Futures positions are leveraged relative to buy-and-hold (which is fully invested, unleveraged,
  cost-free). Discuss this when comparing.
- **Daily data only:** option entry/exit use the day's OPEN and CLOSE. Those prints can be illiquid or
  unrealistic; no stop-losses or intraday path are modelled (finfluencers often use stop-losses).
- **Trend signals** are computed on the index price and traded in futures; positions roll at expiry.
- **Option strategies book P&L on the exit date**, so weekly strangle drawdowns are understated.
- **Random-entry benchmark** covers futures-style trading only; a random-day option-selling benchmark is not implemented.
- **No look-ahead:** signals use the close of day t and trade at the open of t+1; strikes use the entry-day index open.
  `tests/` checks this, reconciles daily P&L with trade logs, and hand-verifies option trades.
- If a result looks too good, check the code before celebrating.

## Layout

```
src/config.py       all assumptions   src/costs.py       fee + slippage model
src/data_loader.py  parsers/tables    src/strategies.py  strategies, engine, benchmarks
src/metrics.py      performance       src/plots.py       charts
src/download.py     NSE downloader    src/synthetic.py   fake data for testing
build_data.py       raw -> clean      run_all.py         run everything
tests/              pytest suite      report/            write the final report here
```

## External Data Sources

Two external benchmark series are committed directly under `data/processed/` (whitelisted in `.gitignore`) and fetched via `fetch_external.py`:

- **Nifty 50 Total Return Index (`data/processed/nifty50_tri.csv`)**: Daily Nifty 50 TRI (dividends reinvested), sourced from **Nifty Indices** (1 January 2019 – 24 December 2026; 1,980 daily observations aligned to the 1,969 NSE trading days).
- **Indian 91-Day Treasury Bill Yield (`data/processed/tbill_91d.csv`)**: Monthly Indian 3-month / 91-day Treasury bill yields (`INDIR3TIB01STM`, tracking RBI 91-day T-bill rates), sourced from **FRED** (December 2018 – November 2026, forward-filled to daily trading dates; 5.22% compounded CAGR over 2019–2026).

### Verification (No Fallback in Real Runs)
- Real runs (`python run_all.py --data data/processed`) enforce `strict=True` on both files and log exact row counts, date spans, and mean T-bill yield at startup; the flat `6.50%` risk-free fallback is only permitted during `--synthetic` smoke tests.
- Raw and processed NSE F&O bhavcopies and Nifty 50 index archives (1 January 2019 – 24 December 2026; 1,969 trading days, 5,907 futures rows, 4,140,747 option rows) remain excluded via `.gitignore` and can be reproduced with `download.py` and `build_data.py`.
