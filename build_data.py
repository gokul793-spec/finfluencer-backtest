"""Member-1 job: raw NSE files -> clean tables in data/processed/ + the 10-date check sheet.

    python build_data.py                                  # raw files in data/raw/
    python build_data.py --index-csv my_nifty50.csv       # if you downloaded index history manually

Index data: either keep NSE 'ind_close_all_<DDMMYYYY>.csv' files in data/raw/ (the downloader
fetches them), or pass one CSV of Nifty 50 daily OHLC (date, open, high, low, close).
"""
import argparse
from pathlib import Path

import pandas as pd

from src import data_loader as dl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--index-csv", default=None)
    a = ap.parse_args()

    fut, opt = dl.build_fo_tables(a.raw)
    idx = dl.load_index_csv(a.index_csv) if a.index_csv else dl.build_index_from_daily_files(a.raw)
    dl.save_processed(a.out, idx, fut, opt)

    expiries = pd.Series(sorted(opt["expiry"].unique()))
    print(f"index days: {len(idx)}   futures rows: {len(fut)}   option rows: {len(opt)}")
    print("expiry weekdays seen in the data (0=Mon .. 4=Fri):",
          expiries.dt.weekday.value_counts().sort_index().to_dict())

    sample = dl.verification_sample(idx.set_index("date"), fut, opt, n=10)
    Path("report").mkdir(exist_ok=True)
    sample.to_csv("report/verification_10_dates.csv", index=False)
    print("\nCompare these 10 dates by hand with the NSE website:\n", sample.to_string(index=False))


if __name__ == "__main__":
    main()
