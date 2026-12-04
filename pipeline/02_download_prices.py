"""
02_download_prices.py - daily prices for every ticker, from Yahoo Finance (the route Prof. Walther suggested).

Writes   prices/<TICKER>.csv   date,open,high,low,close,volume      (adjusted prices)
         prices/_EGX30.csv     same format, the market proxy (Yahoo symbol ^CASE30)
         price_coverage.csv    one row per ticker: first/last date, n_days, share of zero returns, share of days with no
                               volume, median turnover (EGP), moves above 11%, longest run of identical closes, weekend rows
         trading_calendar.csv  the days the market was open (taken from the index; if there is none, days on which at least
                               10 stocks traded). Friday/Saturday rows are dropped.
Tickers come from headlines_clean.csv (column ticker).

Usage   python 02_download_prices.py                 download everything (needs internet: pip install yfinance)
        python 02_download_prices.py --only COMI ETEL   just these
        python 02_download_prices.py --offline       do not download; rebuild coverage + calendar from prices/ (also used by the test run)

If a ticker has no data on Yahoo:
  * the Yahoo symbol may differ: create ticker_map.csv with columns  ticker,yahoo  and run again, or
  * download the history by hand (investing.com or egx.com.eg) and save it as manual_prices/<TICKER>.csv with columns
    date,open,high,low,close,volume (open/high/low may repeat close). Those files are copied into prices/ automatically.
"""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import setup_logging

log = setup_logging("prices")
SUFFIX = ".CA"
INDEX_SYMBOL = "^CASE30"
EGX_WEEKDAYS = {6, 0, 1, 2, 3}            # Sun-Thu


def fetch(sym, start, end):
    import yfinance as yf
    h = yf.Ticker(sym).history(start=start, end=end, auto_adjust=True, actions=False)
    if h is None or h.empty:
        return None
    h = h.reset_index()
    h["date"] = pd.to_datetime(h["Date"]).dt.tz_localize(None).dt.normalize()
    h = h.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    return h[["date", "open", "high", "low", "close", "volume"]].dropna(subset=["close"])


def coverage_and_calendar(pdir):
    rows, traded = [], {}
    idx_dates = None
    for f in sorted(pdir.glob("*.csv")):
        d = pd.read_csv(f, parse_dates=["date"]).drop_duplicates("date").sort_values("date")
        if f.stem == "_EGX30":
            idx_dates = d["date"]; continue
        if f.stem.startswith("_"):
            continue
        wk = int((~d["date"].dt.weekday.isin(EGX_WEEKDAYS)).sum())
        d = d[d["date"].dt.weekday.isin(EGX_WEEKDAYS)]
        r = np.log(d["close"]).diff()
        vol = d["volume"].fillna(0) if "volume" in d else pd.Series(0, index=d.index)
        same = (d["close"].diff() == 0).astype(int)
        run = same.groupby((same == 0).cumsum()).cumsum().max() if len(d) else 0
        rows.append(dict(ticker=f.stem, first=d["date"].min().date(), last=d["date"].max().date(), n_days=len(d),
                         zero_ret_share=round(float((r == 0).mean()), 3), no_volume_share=round(float((vol == 0).mean()), 3),
                         median_turnover_egp=float((d["close"] * vol).median()), n_ret_over_11pct=int((r.abs() > 0.11).sum()),
                         longest_stale_run=int(run), weekend_dates=wk))
        traded[f.stem] = set(d.loc[vol > 0, "date"])
    cov = pd.DataFrame(rows)
    cov.to_csv("price_coverage.csv", index=False)
    if idx_dates is not None:
        cal = pd.DatetimeIndex(idx_dates)
    else:
        cnt = pd.Series([x for s in traded.values() for x in s]).value_counts()
        cal = pd.DatetimeIndex(sorted(cnt[cnt >= 10].index))
    cal = cal[cal.weekday.isin(EGX_WEEKDAYS)]
    pd.DataFrame({"date": cal.strftime("%Y-%m-%d")}).to_csv("trading_calendar.csv", index=False)
    log.info("coverage for %d tickers -> price_coverage.csv; calendar %d days (%s to %s)", len(cov), len(cal),
             cal.min().date() if len(cal) else "-", cal.max().date() if len(cal) else "-")
    return cov


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headlines", default="headlines_clean.csv")
    ap.add_argument("--prices-dir", default="prices")
    ap.add_argument("--start", default="2019-01-01", help="a year before the news starts: the market model needs history")
    ap.add_argument("--end", default="2026-10-31")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    pdir = Path(a.prices_dir); pdir.mkdir(exist_ok=True)

    if not a.offline:
        tick = sorted(pd.read_csv(a.headlines, encoding="utf-8-sig", usecols=["ticker"])["ticker"].unique())
        if a.only:
            tick = [t for t in tick if t in a.only]
        over = {}
        if Path("ticker_map.csv").exists():
            m = pd.read_csv("ticker_map.csv"); over = dict(zip(m["ticker"], m["yahoo"]))
        missing = []
        for i, t in enumerate(tick + ["_EGX30"], 1):
            sym = INDEX_SYMBOL if t == "_EGX30" else over.get(t, t + SUFFIX)
            df = None
            for attempt in range(3):
                try:
                    df = fetch(sym, a.start, a.end); break
                except Exception as e:
                    log.warning("%s attempt %d: %s", sym, attempt + 1, str(e)[:80]); time.sleep(2 * (attempt + 1))
            man = Path("manual_prices") / f"{t}.csv"
            if df is None and man.exists():
                shutil.copy(man, pdir / f"{t}.csv"); log.info("[%d] %s: used manual file", i, t); continue
            if df is None:
                missing.append(t); log.warning("[%d/%d] %s (%s): NO DATA", i, len(tick) + 1, t, sym); continue
            df.to_csv(pdir / f"{t}.csv", index=False)
            log.info("[%d/%d] %s: %d days %s -> %s", i, len(tick) + 1, t, len(df), df["date"].min().date(), df["date"].max().date())
            time.sleep(0.4)
        log.info("tickers with no data: %s", ", ".join(missing) or "none")
        if "_EGX30" in missing:
            log.warning("No EGX30 from Yahoo. Put the index history in prices/_EGX30.csv by hand (investing.com), step 03 needs it.")
    coverage_and_calendar(pdir)


if __name__ == "__main__":
    main()
