"""
make_proxy_index.py - builds prices/_EGX30.csv from the stocks themselves when Yahoo has no usable EGX30 history.

The index is an equal-weighted average of the daily simple returns of all downloaded stocks that traded that day
(volume > 0, Sunday to Thursday), cumulated into an index level starting at 1000.  The exposé already names an
equal-weighted average of the sample as the robustness-check market proxy, so this is a documented choice, not a
hack: state in the thesis that the main market proxy here is the equal-weighted sample index and, once you have
real EGX30 history (investing.com, saved as prices/_EGX30.csv), repeat step 03 with it as the robustness check.

Usage:  python make_proxy_index.py            (then:  python 02_download_prices.py --offline)
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd

pdir = Path(sys.argv[1] if len(sys.argv) > 1 else "prices")
EGX = {6, 0, 1, 2, 3}
rets = {}
for f in sorted(pdir.glob("*.csv")):
    if f.stem.startswith("_"):
        continue
    d = pd.read_csv(f, parse_dates=["date"]).drop_duplicates("date").set_index("date").sort_index()
    d = d[d.index.weekday.isin(EGX)]
    r = d["close"].pct_change()
    lim = float(os.environ.get("EGX_RET_CLEAN", "0"))   # FIX: drop split/rights-issue jumps before averaging
    if lim > 0:
        r = r.where(r.abs() <= lim)
    vol = d["volume"].fillna(0) if "volume" in d else pd.Series(1, index=d.index)
    r = r.where((vol > 0) & (vol.shift(1).notna()))
    rets[f.stem] = r
R = pd.DataFrame(rets)
n = R.notna().sum(axis=1)
mkt = R.mean(axis=1, skipna=True)
mkt = mkt[n >= 10]                                  # need at least 10 traded stocks to call it a trading day
level = 1000 * (1 + mkt.fillna(0)).cumprod()
out = pd.DataFrame({"date": level.index, "open": level.values, "high": level.values,
                    "low": level.values, "close": level.values, "volume": 0})
if out.empty:
    sys.exit("No days with at least 10 traded stocks: download the prices first (step 02).")
out.to_csv(pdir / "_EGX30.csv", index=False)
print(f"wrote {pdir/'_EGX30.csv'}: {len(out)} trading days {out.date.min().date()} -> {out.date.max().date()}, "
      f"median {int(n[n>=10].median())} stocks per day")

# FIX_V4 applied
