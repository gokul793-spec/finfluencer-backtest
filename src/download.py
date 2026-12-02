"""Download NSE daily files (F&O bhavcopy + index closes) into data/raw/.

UNTESTED against the live site: NSE changes URLs and blocks scripts from time to time.
If a download fails, open the NSE 'Historical Reports' page in a browser, find the current
link pattern, and edit the URL builders below (or download the files manually into data/raw/).

Usage:
    python -m src.download --start 2019-01-01 --end 2025-12-31
"""
import argparse
import time
from datetime import date, timedelta
from pathlib import Path

import requests

UDIFF_START = date(2024, 7, 8)     # VERIFY: first day the new bhavcopy layout is used
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120 Safari/537.36",
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}


def fo_url(d: date) -> tuple:
    if d >= UDIFF_START:
        name = f"BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
        return name, f"https://nsearchives.nseindia.com/content/fo/{name}"
    mon = d.strftime("%b").upper()
    name = f"fo{d:%d}{mon}{d:%Y}bhav.csv.zip"
    return name, f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d:%Y}/{mon}/{name}"


def index_url(d: date) -> tuple:
    name = f"ind_close_all_{d:%d%m%Y}.csv"
    return name, f"https://nsearchives.nseindia.com/content/indices/{name}"


def fetch(session, url, dest: Path) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return "skip"
    r = session.get(url, headers=HEADERS, timeout=30)
    if r.status_code == 200 and len(r.content) > 200:
        dest.write_bytes(r.content)
        return "ok"
    return f"http{r.status_code}"      # 404 is normal on weekends / market holidays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--sleep", type=float, default=0.7)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.get("https://www.nseindia.com", headers=HEADERS, timeout=30)   # pick up cookies

    d, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    stats = {}
    while d <= end:
        if d.weekday() < 5:
            for builder in (fo_url, index_url):
                name, url = builder(d)
                try:
                    res = fetch(s, url, out / name)
                except requests.RequestException as e:
                    res = f"err:{type(e).__name__}"
                stats[res] = stats.get(res, 0) + 1
                if res == "ok":
                    time.sleep(a.sleep)
        d += timedelta(days=1)
    print("done:", stats)


if __name__ == "__main__":
    main()
