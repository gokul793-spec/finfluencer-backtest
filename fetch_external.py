"""Automate downloading Nifty 50 TRI and India 91-day / 3-month risk-free yields
into data/processed/nifty50_tri.csv and data/processed/tbill_91d.csv.
"""
from datetime import date
import json
from pathlib import Path

import pandas as pd
from curl_cffi import requests as cf_requests

OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _clean_tri_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    date_col = next(c for c in df.columns if "date" in c.lower())
    val_col = next(
        c for c in df.columns
        if any(k in c.lower() for k in ("total", "tri", "close", "value"))
    )
    out = pd.DataFrame({
        "date": pd.to_datetime(df[date_col], format="mixed", dayfirst=True).dt.strftime("%Y-%m-%d"),
        "close": pd.to_numeric(df[val_col].astype(str).str.replace(",", ""), errors="coerce"),
    })
    return out.dropna()


def _year_end_str(yr: int) -> str:
    d_end = min(date(yr, 12, 31), date.today())
    return d_end.strftime("%d-%b-%Y")


def fetch_nifty50_tri(start_year: int = 2019, end_year: int = 2026) -> pd.DataFrame:
    frames = []

    # Method 1: nsepython (uses Chrome TLS impersonation internally)
    try:
        from nsepython import index_total_returns
        for yr in range(start_year, end_year + 1):
            raw = index_total_returns("NIFTY 50", f"01-Jan-{yr}", _year_end_str(yr))
            df = raw if isinstance(raw, pd.DataFrame) else pd.DataFrame(raw)
            if df is None or df.empty:
                raise RuntimeError(f"Empty nsepython response for {yr}")
            part = _clean_tri_df(df)
            frames.append(part)
            print(f"  Nifty 50 TRI {yr}: {len(part)} rows (nsepython)")
        return (pd.concat(frames, ignore_index=True)
                  .drop_duplicates("date")
                  .sort_values("date")
                  .reset_index(drop=True))
    except Exception as e:
        print(f"[info] nsepython failed ({e}); trying direct curl_cffi ...")
        frames = []

    # Method 2: direct curl_cffi session impersonating Chrome
    sess = cf_requests.Session(impersonate="chrome124")
    headers = {
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "Content-Type": "application/json; charset=UTF-8",
        "Origin": "https://www.niftyindices.com",
        "Referer": "https://www.niftyindices.com/reports/historical-data",
        "X-Requested-With": "XMLHttpRequest",
    }
    sess.get("https://www.niftyindices.com/reports/historical-data", timeout=20)
    url = "https://www.niftyindices.com/Backpage.aspx/getTotalReturnIndexString"

    for yr in range(start_year, end_year + 1):
        end_str = _year_end_str(yr)
        payload = {
            "cinfo": f"{{'name':'NIFTY 50','startDate':'01-Jan-{yr}','endDate':'{end_str}','indexName':'NIFTY 50'}}"
        }
        resp = sess.post(url, json=payload, headers=headers, timeout=30)
        resp.raise_for_status()
        try:
            raw_d = resp.json().get("d", "[]")
        except Exception as exc:
            raise RuntimeError(f"Non-JSON response for {yr} (status {resp.status_code}): {resp.text[:200]!r}") from exc
        records = json.loads(raw_d) if isinstance(raw_d, str) else raw_d
        if not records:
            raise RuntimeError(f"Empty TRI response for {yr}")
        part = _clean_tri_df(pd.DataFrame(records))
        frames.append(part)
        print(f"  Nifty 50 TRI {yr}: {len(part)} rows (curl_cffi)")

    return (pd.concat(frames, ignore_index=True)
              .drop_duplicates("date")
              .sort_values("date")
              .reset_index(drop=True))


def fetch_india_tbill_91d(start: str = "2018-12-01", end: str = "2026-12-31") -> pd.DataFrame:
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=INDIR3TIB01STM"
    raw = pd.read_csv(url)
    date_col, val_col = raw.columns[0], raw.columns[1]

    out = pd.DataFrame({
        "date": pd.to_datetime(raw[date_col]).dt.strftime("%Y-%m-%d"),
        "yield_pct": pd.to_numeric(raw[val_col], errors="coerce"),
    })
    out["yield_pct"] = out["yield_pct"].ffill()
    return out[(out["date"] >= start) & (out["date"] <= end)].dropna().reset_index(drop=True)


if __name__ == "__main__":
    print("Downloading Nifty 50 Total Return Index (2019-2026) ...")
    tri = fetch_nifty50_tri()
    tri_path = OUT_DIR / "nifty50_tri.csv"
    tri.to_csv(tri_path, index=False)
    print(f"Saved {tri_path} -> {len(tri)} rows ({tri['date'].min()} to {tri['date'].max()})")

    print("Downloading India 3-Month / 91-Day Risk-Free Yield (2019-2026) ...")
    tbill = fetch_india_tbill_91d()
    tbill_path = OUT_DIR / "tbill_91d.csv"
    tbill.to_csv(tbill_path, index=False)
    print(f"Saved {tbill_path} -> {len(tbill)} rows ({tbill['date'].min()} to {tbill['date'].max()})")