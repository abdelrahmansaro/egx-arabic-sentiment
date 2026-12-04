"""
fix_missing_prices.py - second try for tickers that step 02 could not download.

Why: in your run, OIH to PRDC failed with "curl: (28) Operation timed out", which is a connection problem (Yahoo
throttling after ~80 requests), not proof that the stock is delisted.  So this script
  1. retries every ticker without a price file slowly (4 s pause, 3 attempts), with symbols  T.CA ;
  2. for those still missing, asks Yahoo's search for the company name and prints candidate symbols
     (exchange Cairo, ending .CA) with how many days of history each has.  It does NOT guess for you:
     candidates go to  ticker_map_candidates.csv ; you check the company name, copy the right line into
     ticker_map.csv (columns ticker,yahoo), and run  python 02_download_prices.py --only <TICKER>.

Usage:   python fix_missing_prices.py
"""
import time
from pathlib import Path
import pandas as pd
import yfinance as yf

HINT = {"ACTF": "Act Financial", "AIHC": "Arabia Investments Holding", "BONY": "Bonyan Development Trade",
        "GPIM": "", "OIH": "Orascom Investment Holding", "ORAS": "Orascom Construction",
        "ORHD": "Orascom Development Egypt", "ORWE": "Oriental Weavers", "PHAR": "Pharos Holding / EIPICO",
        "PHDC": "Palm Hills Development", "POUL": "Cairo Poultry", "PRCL": "Ceramic Porcelain",
        "PRDC": "Pioneers Properties", "QNBE": "QNB Egypt", "TAQA": "Taqa Arabia",
        "VALU": "U Consumer Finance valU", "VLMR": "Valmore Holding"}   # hints from memory: check them

pdir = Path("prices"); pdir.mkdir(exist_ok=True)
tick = sorted(pd.read_csv("headlines_clean.csv", encoding="utf-8-sig", usecols=["ticker"])["ticker"].unique())
missing = [t for t in tick if not (pdir / f"{t}.csv").exists()]
print("missing before:", len(missing), missing)

def hist(sym):
    h = yf.Ticker(sym).history(start="2019-01-01", end="2026-10-31", auto_adjust=True, actions=False)
    if h is None or h.empty:
        return None
    h = h.reset_index()
    h["date"] = pd.to_datetime(h["Date"]).dt.tz_localize(None).dt.normalize()
    h = h.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    return h[["date", "open", "high", "low", "close", "volume"]].dropna(subset=["close"])

still = []
for t in missing:
    df = None
    for k in range(3):
        try:
            df = hist(t + ".CA")
        except Exception as e:
            print("  ", t, "attempt", k + 1, str(e)[:60])
        if df is not None:
            break
        time.sleep(4)
    if df is None:
        still.append(t); print(f"{t}: still no data")
    else:
        df.to_csv(pdir / f"{t}.csv", index=False); print(f"{t}: recovered, {len(df)} days")
    time.sleep(2)

rows = []
for t in still:
    name = HINT.get(t, "")
    for q in [x for x in (name, t) if x]:
        try:
            quotes = yf.Search(q, max_results=8).quotes
        except Exception as e:
            print("search failed", q, str(e)[:60]); continue
        for c in quotes:
            sym = c.get("symbol", "")
            if sym.endswith(".CA"):
                try:
                    n = len(hist(sym) or [])
                except Exception:
                    n = 0
                rows.append(dict(ticker=t, query=q, yahoo=sym, name=c.get("shortname") or c.get("longname"), days=n))
        time.sleep(2)
cand = pd.DataFrame(rows).drop_duplicates(["ticker", "yahoo"]) if rows else pd.DataFrame(columns=["ticker", "query", "yahoo", "name", "days"])
cand.to_csv("ticker_map_candidates.csv", index=False)
print("\nstill missing:", still)
print(cand.to_string(index=False) if len(cand) else "no candidates found")
print("\nNext: check names, put the right pairs into ticker_map.csv (ticker,yahoo) and run 02_download_prices.py --only <TICKER>.")
