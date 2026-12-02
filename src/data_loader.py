"""Turn raw NSE files into three clean tables used by everything else.

Standard tables (CSV, gzip):
  index.csv.gz    date, open, high, low, close                      (Nifty 50 spot index)
  futures.csv.gz  date, expiry, open, high, low, close, settle, oi   (ALL Nifty futures contracts)
  options.csv.gz  date, expiry, strike, opt_type, open, high, low, close, settle, oi

Expiry dates are NOT hard-coded: they are whatever expiries appear in the data, so the
Thursday -> Tuesday change (and any holiday shifts) are handled automatically.

NSE changed the F&O bhavcopy layout in July 2024, so two parsers are provided.
If a file fails to parse, print df.columns and adjust the column maps below.
"""
from pathlib import Path

import pandas as pd

STD_FUT = ["date", "expiry", "open", "high", "low", "close", "settle", "oi"]
STD_OPT = ["date", "expiry", "strike", "opt_type", "open", "high", "low", "close", "settle", "oi"]


# ------------------------------------------------------------------ raw parsers
def parse_old_fo(df: pd.DataFrame, symbol: str = "NIFTY"):
    """Pre-July-2024 'fo<DD><MON><YYYY>bhav.csv' layout."""
    need = {"INSTRUMENT", "SYMBOL", "EXPIRY_DT", "STRIKE_PR", "OPTION_TYP",
            "OPEN", "HIGH", "LOW", "CLOSE", "SETTLE_PR", "OPEN_INT", "TIMESTAMP"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"old-format columns missing: {missing}")
    df = df[(df["SYMBOL"] == symbol) & df["INSTRUMENT"].isin(["FUTIDX", "OPTIDX"])].copy()
    df["date"] = pd.to_datetime(df["TIMESTAMP"].str.strip(), format="%d-%b-%Y")
    df["expiry"] = pd.to_datetime(df["EXPIRY_DT"].str.strip(), format="%d-%b-%Y")
    ren = dict(OPEN="open", HIGH="high", LOW="low", CLOSE="close", SETTLE_PR="settle", OPEN_INT="oi")
    df = df.rename(columns=ren)
    fut = df[df["INSTRUMENT"] == "FUTIDX"][STD_FUT]
    opt = df[df["INSTRUMENT"] == "OPTIDX"].copy()
    opt["strike"] = opt["STRIKE_PR"].astype(float)
    opt["opt_type"] = opt["OPTION_TYP"].str.strip()
    return fut, opt[STD_OPT]


def parse_udiff_fo(df: pd.DataFrame, symbol: str = "NIFTY"):
    """July-2024-onwards UDiFF 'BhavCopy_NSE_FO_0_0_0_<YYYYMMDD>_F_0000.csv' layout."""
    need = {"TradDt", "TckrSymb", "FinInstrmTp", "XpryDt", "StrkPric", "OptnTp",
            "OpnPric", "HghPric", "LwPric", "ClsPric", "SttlmPric", "OpnIntrst"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"UDiFF columns missing: {missing}")
    df = df[(df["TckrSymb"] == symbol) & df["FinInstrmTp"].isin(["IDF", "IDO"])].copy()
    df["date"] = pd.to_datetime(df["TradDt"])
    df["expiry"] = pd.to_datetime(df["XpryDt"])
    ren = dict(OpnPric="open", HghPric="high", LwPric="low", ClsPric="close",
               SttlmPric="settle", OpnIntrst="oi")
    df = df.rename(columns=ren)
    fut = df[df["FinInstrmTp"] == "IDF"][STD_FUT]
    opt = df[df["FinInstrmTp"] == "IDO"].copy()
    opt["strike"] = opt["StrkPric"].astype(float)
    opt["opt_type"] = opt["OptnTp"].str.strip()
    return fut, opt[STD_OPT]


def parse_any_fo(df: pd.DataFrame, symbol: str = "NIFTY"):
    df.columns = [c.strip() for c in df.columns]
    if "TradDt" in df.columns:
        return parse_udiff_fo(df, symbol)
    return parse_old_fo(df, symbol)


def build_fo_tables(raw_dir, symbol: str = "NIFTY"):
    """Read every bhavcopy (.csv / .zip) in raw_dir -> (futures, options) DataFrames."""
    futs, opts, bad = [], [], []
    for p in sorted(Path(raw_dir).glob("*")):
        if p.suffix.lower() not in (".csv", ".zip"):
            continue
        try:
            f, o = parse_any_fo(pd.read_csv(p))
            futs.append(f)
            opts.append(o)
        except Exception as e:                                   # keep going, report at the end
            bad.append((p.name, str(e)))
    if bad:
        print(f"[warn] {len(bad)} files failed, first few: {bad[:3]}")
    if not futs:
        raise RuntimeError(f"No usable bhavcopy files in {raw_dir}")
    fut = pd.concat(futs, ignore_index=True)
    opt = pd.concat(opts, ignore_index=True)
    return _clean_fut(fut), _clean_opt(opt)


def _clean_fut(fut):
    fut = fut.drop_duplicates(["date", "expiry"]).sort_values(["date", "expiry"])
    return fut.reset_index(drop=True)


def _clean_opt(opt):
    opt = opt.drop_duplicates(["date", "expiry", "strike", "opt_type"])
    opt = opt.sort_values(["date", "expiry", "strike", "opt_type"])
    return opt.reset_index(drop=True)


# ------------------------------------------------------------------ index
_INDEX_ALIASES = {
    "date": ["date", "index date", "timestamp"],
    "open": ["open", "open index value"],
    "high": ["high", "high index value"],
    "low": ["low", "low index value"],
    "close": ["close", "closing index value"],
}


def load_index_csv(path) -> pd.DataFrame:
    """One CSV of Nifty 50 daily OHLC (e.g. downloaded from niftyindices.com)."""
    df = pd.read_csv(path)
    low = {c.strip().lower(): c for c in df.columns}
    out = {}
    for std, names in _INDEX_ALIASES.items():
        hit = next((low[n] for n in names if n in low), None)
        if hit is None:
            raise ValueError(f"index file needs a '{std}' column, found {list(df.columns)}")
        out[std] = df[hit]
    res = pd.DataFrame(out)
    res["date"] = pd.to_datetime(res["date"], dayfirst=True)
    return res.sort_values("date").drop_duplicates("date").reset_index(drop=True)


def build_index_from_daily_files(raw_dir) -> pd.DataFrame:
    """Combine NSE 'ind_close_all_<DDMMYYYY>.csv' files, keeping only the Nifty 50 row."""
    rows = []
    for p in sorted(Path(raw_dir).glob("ind_close_all_*.csv")):
        d = pd.read_csv(p)
        d.columns = [c.strip() for c in d.columns]
        d = d[d["Index Name"].str.strip().str.lower() == "nifty 50"]
        rows.append(d)
    if not rows:
        raise RuntimeError("no ind_close_all_*.csv files found")
    allrows = pd.concat(rows, ignore_index=True)
    tmp = "_tmp_index.csv"
    allrows.to_csv(tmp, index=False)
    res = load_index_csv(tmp)
    Path(tmp).unlink()
    return res


# ------------------------------------------------------------------ processed IO
def save_processed(out_dir, idx, fut, opt):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    idx.to_csv(out / "index.csv.gz", index=False)
    fut.to_csv(out / "futures.csv.gz", index=False)
    opt.to_csv(out / "options.csv.gz", index=False)


def load_processed(data_dir):
    """Return (idx, fut, opt). idx is indexed by date; fut/opt keep date as a column."""
    d = Path(data_dir)
    idx = pd.read_csv(d / "index.csv.gz", parse_dates=["date"]).set_index("date").sort_index()
    fut = pd.read_csv(d / "futures.csv.gz", parse_dates=["date", "expiry"])
    opt = pd.read_csv(d / "options.csv.gz", parse_dates=["date", "expiry"])
    return idx, fut, opt


def verification_sample(idx, fut, opt, n=10, seed=42) -> pd.DataFrame:
    """Pick n random trading days and print the values to compare by hand with the NSE website
    (the '10 random dates' check in the brief). Save the output in your report appendix."""
    days = idx.sample(n=min(n, len(idx)), random_state=seed).sort_index()
    rows = []
    for d, r in days.iterrows():
        near = fut[fut["date"] == d].sort_values("expiry").head(1)
        rows.append(dict(date=d.date(), index_close=r["close"],
                         near_fut_expiry=near["expiry"].iloc[0].date() if len(near) else None,
                         near_fut_close=near["close"].iloc[0] if len(near) else None,
                         n_option_rows=int((opt["date"] == d).sum())))
    return pd.DataFrame(rows)
