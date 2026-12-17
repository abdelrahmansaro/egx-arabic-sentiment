"""
03_build_panel.py - abnormal returns for every news event AND for matched "no news" days.

Input : events.csv, prices/, trading_calendar.csv
Output: panel_events.csv, match_quality.csv

All time is measured in TRADING DAYS on the calendar (index t), not calendar days.

Step A - returns.  r_t = ln(P_t / P_{t-1}).  A stock that did not trade keeps its old
  price, so r = 0 on that day (thin trading).  Volume is shares; turnover = close*volume.

Step B - market model.  For an event on trading day e we regress the stock return on the
  EGX30 return over the estimation window [e-250, e-30] (needs >= 100 usable days):
      r_i,t = a + b * r_m,t + error
  The 30-day gap keeps the estimation window away from the event (and from any
  run-up).  Abnormal return AR_t = r_i,t - (a + b*r_m,t).  With --dimson the market
  lag and lead are added (a + b0*r_m,t + b-1*r_m,t-1 + b+1*r_m,t+1): a standard fix when
  many stocks do not trade every day and their betas are biased down.

Step C - outcomes.  Day 0 is the event day (rule in 01_prepare_events.py).
  The PREDICTION targets are cumulative abnormal returns over three non-overlapping windows
  that all start the day AFTER day 0, so a news item published during the session cannot be
  explained by its own same-day price move:
      car1_2   = AR_1 + AR_2                    (days 1-2)
      car3_5   = AR_3 + ... + AR_5              (days 3-5)
      car10_21 = AR_10 + ... + AR_21            (days 10-21)
  (car1_1, car1_3, car1_5 are kept from the first version for comparison.)
  The REACTION measures (did the news move anything?):
      AR_0, |AR_0|, CAR(0,1), rms_ar_0_2 = sqrt(mean(AR_0^2, AR_1^2, AR_2^2))
      vol_ratio0 = volume_0 / median volume over [e-60, e-1]
  The EVENT PROFILE, as in the US studies: ar_m5 ... ar_p21 (abnormal return on every day from
  day -5 to day +21) and av_m5 ... av_p21, the abnormal volume
      AV_t = ln(1 + volume_t) - mean over the estimation window of ln(1 + volume).
  The days before the event (pre_car5 = sum of AR over days -5..-1, ar_m1) show whether the
  stock had already moved when the article appeared, i.e. whether news follows the price.
  Windows that run past the end of the price data are left empty (NaN), so the last three
  weeks of events have no car10_21.

Step D - the control group (the supervisor asked for "news vs no news" with a proper
  control).  Treated = a ticker-day with >= 1 company-specific article (market digests
  excluded).  A control day for ticker i must
      * have no company news for i within +-5 trading days (clean on both sides), and
      * be matched to the treated day on the information available BEFORE it:
        20-day volatility and 20-day average turnover (log, standardised by the ticker's
        own spread), same calendar quarter if possible (else same year, else any).
  k = 3 controls per treated day (nearest first), without replacement within a ticker
  while enough unused candidates remain (greedy in time order).  Why the same stock:
  it holds firm characteristics, liquidity and price-limit regime fixed.  Optional
  --cross-section adds a second control type: OTHER tickers on the SAME day with no
  news, which holds the market-wide day fixed instead.  Quality of the match is
  reported as standardised mean differences before and after (match_quality.csv);
  |SMD| < 0.1 is the usual "balanced" rule of thumb.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from common import load_calendar, setup_logging

log = setup_logging("panel")
FEATS = ["log_vol20", "log_turn20", "ret5", "log_turn60", "zero60"]
MATCH_FEATS = ["log_vol20", "log_turn20"]


def load_prices(pdir, cal):
    """Reindex everything to the trading calendar."""
    T = len(cal)
    stocks = {}
    mkt = None
    for f in sorted(Path(pdir).glob("*.csv")):
        d = pd.read_csv(f, parse_dates=["date"]).drop_duplicates("date").set_index("date").sort_index()
        d = d[~d.index.duplicated()]
        if f.stem == "_EGX30":
            mkt = d["close"].reindex(cal).ffill()
        elif not f.stem.startswith("_"):
            close = d["close"].reindex(cal)
            vol = d["volume"].reindex(cal).fillna(0.0) if "volume" in d else pd.Series(0.0, index=cal)
            stocks[f.stem] = (close, vol)
    if mkt is None:
        raise SystemExit("prices/_EGX30.csv missing")
    return stocks, np.log(mkt).diff().to_numpy()


def ticker_arrays(close, vol):
    first = close.first_valid_index()
    c = close.ffill()
    r = np.log(c).diff()
    lim = float(os.environ.get('EGX_RET_CLEAN', '0'))   # FIX: same cleaning as the index, before betas
    if lim > 0:
        r[r.abs() > np.log1p(lim)] = np.nan
    r[(c.index < first)] = np.nan
    v = vol.where(close.notna(), 0.0)
    to = (c * v)
    return r.to_numpy(), v.to_numpy(), to.to_numpy()


def features(r, v, to):
    rs, vs, ts = pd.Series(r), pd.Series(v), pd.Series(to)
    vol20 = rs.rolling(20, min_periods=15).std().shift(1)
    turn20 = ts.rolling(20, min_periods=15).mean().shift(1)
    turn60 = ts.rolling(60, min_periods=40).mean().shift(1)
    ret5 = rs.rolling(5, min_periods=4).sum().shift(1)
    zero60 = (rs == 0).astype(float).where(rs.notna()).rolling(60, min_periods=40).mean().shift(1)
    vmed60 = vs.rolling(60, min_periods=40).median().shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = dict(log_vol20=np.log(vol20.where(vol20 > 0)), log_turn20=np.log(turn20.where(turn20 > 0)),
                 log_turn60=np.log(turn60.where(turn60 > 0)), ret5=ret5, zero60=zero60,
                 vmed60=vmed60)
    return pd.DataFrame(f)


def market_model(r, rm, e, est_lo=-250, est_hi=-30, min_obs=100, dimson=False):
    """Fit on days e+est_lo .. e+est_hi (inclusive).  Returns coef vector or None.
    Nothing at or after day e-29 is used -> no look-ahead."""
    lo, hi = e + est_lo, e + est_hi
    if lo < 1:
        return None
    y = r[lo:hi + 1]
    cols = [np.ones(hi - lo + 1), rm[lo:hi + 1]]
    if dimson:
        cols += [rm[lo - 1:hi], rm[lo + 1:hi + 2]]
    X = np.column_stack(cols)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    if ok.sum() < min_obs:
        return None
    beta = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    return beta


def predict_normal(beta, rm, t, dimson):
    x = [1.0, rm[t]] + ([rm[t - 1], rm[t + 1] if t + 1 < len(rm) else np.nan] if dimson else [])
    return float(np.dot(beta, x))


PRE, POST = -5, 21


def _lab(k):
    return f"{'m' if k < 0 else 'p'}{abs(k)}"


def event_stats(r, v, rm, fe, e, dimson, est_lo=-250, est_hi=-30, min_obs=100):
    """All outcomes for one (ticker, day e).  Returns dict or None."""
    beta = market_model(r, rm, e, est_lo, est_hi, min_obs, dimson)
    if beta is None or e + 5 >= len(r) or e < 61:
        return None
    ks = list(range(PRE, POST + 1))
    ar = np.full(len(ks), np.nan)
    av = np.full(len(ks), np.nan)
    base = np.log1p(v[e + est_lo:e + est_hi + 1])
    base = base[np.isfinite(base)].mean() if np.isfinite(base).any() else np.nan
    for j, k in enumerate(ks):
        t = e + k
        if 0 <= t < len(r):
            if np.isfinite(r[t]) and np.isfinite(rm[t]):
                ar[j] = r[t] - predict_normal(beta, rm, t, dimson)
            av[j] = np.log1p(v[t]) - base

    def A(k):
        return ar[k - PRE]

    def csum(a, b):
        x = ar[a - PRE:b - PRE + 1]
        return float(x.sum()) if np.isfinite(x).all() else np.nan

    out = dict(alpha=beta[0], beta=beta[1], ar0=A(0), abs_ar0=abs(A(0)),
               car01=A(0) + A(1), car1_1=A(1), car1_2=csum(1, 2), car1_3=csum(1, 3), car1_5=csum(1, 5),
               car3_5=csum(3, 5), car10_21=csum(10, 21),
               rms_ar_0_2=float(np.sqrt(np.mean(ar[-PRE:-PRE + 3] ** 2))),
               pre_car5=csum(-5, -1), ar_m1=A(-1))
    for k in range(6):
        out[f"ar{k}"] = A(k)
    for j, k in enumerate(ks):
        out[f"ar_{_lab(k)}"] = ar[j]
        out[f"av_{_lab(k)}"] = av[j]
    vm = fe["vmed60"].iloc[e]
    out["vol_ratio0"] = v[e] / vm if vm and vm > 0 else np.nan
    for c in FEATS:
        out[c] = fe[c].iloc[e]
    return out


def clean_mask(news_idx, T, window=5):
    """True for days with NO news within +-window trading days."""
    flag = np.zeros(T, bool)
    flag[list(news_idx)] = True
    k = np.convolve(flag.astype(int), np.ones(2 * window + 1, int), mode="same")
    return k == 0


def pick_same_ticker(treated, cand, fe, k, caliper, qcode, ycode):
    """Greedy nearest-neighbour matching inside one ticker (treated days in time order).
    Preference tiers: same calendar quarter, then same year, then any day; unused
    candidates first, re-use of a control day only if there are not enough unused ones.
    Returns {treated_idx: [(control_idx, reused_flag), ...]}"""
    z = fe[MATCH_FEATS]
    cand = np.asarray(cand)
    sd = z.iloc[cand].std().replace(0, 1.0).fillna(1.0)
    Zc = (z.iloc[cand] / sd).to_numpy()
    used = np.zeros(len(cand), bool)
    out = {}
    for t in treated:
        zt = (z.iloc[t] / sd).to_numpy()
        dist = np.sqrt(((Zc - zt) ** 2).sum(1))
        near = dist <= caliper
        tiers = (qcode[cand] == qcode[t], ycode[cand] == ycode[t], np.ones(len(cand), bool))
        chosen, reuse = None, False
        for tier in tiers:                      # first try: unused candidates only
            av = tier & near & ~used
            if av.sum() >= k:
                chosen = np.where(av)[0]; break
        if chosen is None:
            reuse = True
            for tier in tiers:                  # second try: allow re-use
                av = tier & near
                if av.sum() >= k:
                    chosen = np.where(av)[0]; break
        if chosen is None:
            chosen = np.where(near)[0]          # fewer than k good matches: take what exists
        chosen = chosen[np.argsort(dist[chosen])][:k]
        used[chosen] = True
        out[t] = [(int(cand[i]), reuse) for i in chosen]
    return out


def smd(a, b):
    a = pd.Series(a).dropna(); b = pd.Series(b).dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    s = np.sqrt((a.var() + b.var()) / 2)
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", default="events.csv")
    ap.add_argument("--prices-dir", default="prices")
    ap.add_argument("--calendar", default="trading_calendar.csv")
    ap.add_argument("--out", default="panel_events.csv")
    ap.add_argument("--quality", default="match_quality.csv")
    ap.add_argument("--est-lo", type=int, default=-250)
    ap.add_argument("--est-hi", type=int, default=-30)
    ap.add_argument("--min-obs", type=int, default=100)
    ap.add_argument("--dimson", action="store_true")
    ap.add_argument("--k", type=int, default=3, help="controls per treated day")
    ap.add_argument("--window", type=int, default=5, help="news-free window around a control day")
    ap.add_argument("--caliper", type=float, default=2.0, help="max standardised distance of a match")
    ap.add_argument("--cross-section", action="store_true", help="also match other tickers on the same day")
    ap.add_argument("--max-abs-ar0", type=float, default=0.25,
                    help="drop any treated or control day whose abnormal return exceeds this (data errors, unadjusted splits/rights issues). 0 = keep all")
    ap.add_argument("--max-zero-share", type=float, default=0.5,
                    help="drop tickers whose share of zero-return days exceeds this (dead stocks). 1 = keep all")
    a = ap.parse_args()

    cal = load_calendar(a.calendar, log)
    stocks, rm = load_prices(a.prices_dir, cal)
    ev = pd.read_csv(a.events, encoding="utf-8-sig", parse_dates=["event_date", "dt"])
    ev = ev[ev["is_company_news"] == 1]
    ev = ev[ev["ticker"].isin(stocks)]
    cal_v = cal.values.astype("datetime64[D]")
    ev["idx"] = np.searchsorted(cal_v, ev["event_date"].values.astype("datetime64[D]"))
    top = ev.groupby(["ticker", "idx"]).agg(n_articles=("article_id", "nunique"), topic=("topic", lambda s: next((x for x in s if x != "other"), "other"))).reset_index()
    log.info("treated ticker-days (company news): %d across %d tickers", len(top), top["ticker"].nunique())

    ycode = np.asarray(cal.year)
    qcode = ycode * 10 + (np.asarray(cal.month) - 1) // 3 + 1
    rows, pool_rows = [], []
    FE, NEWSIDX = {}, {}
    dropped_tk = []
    for tk, (close, vol) in stocks.items():
        r, v, to = ticker_arrays(close, vol)
        zs = float(np.mean(np.asarray(r)[np.isfinite(r)] == 0)) if np.isfinite(r).any() else 1.0
        if zs > a.max_zero_share:
            dropped_tk.append((tk, round(zs, 3)))
            continue
        FE[tk] = (r, v, features(r, v, to))
        NEWSIDX[tk] = set(top.loc[top.ticker == tk, "idx"])
    log.info("tickers dropped for too many zero-return days (> %.2f): %s", a.max_zero_share, dropped_tk)

    # --- same-ticker controls
    skipped = 0
    for tk, (r, v, fe) in FE.items():
        tr = top[top.ticker == tk].sort_values("idx")
        if tr.empty:
            continue
        T = len(cal)
        clean = clean_mask(NEWSIDX[tk], T, a.window)
        good = fe[MATCH_FEATS].notna().all(axis=1).to_numpy()
        cand = np.where(clean & good & (np.arange(T) > 61) & (np.arange(T) < T - 6))[0]
        trt = [i for i in tr["idx"] if good[i]]
        if len(cand) < a.k or not trt:
            skipped += len(tr)
            continue
        pool_rows.append(fe.iloc[cand].assign(ticker=tk))
        m = pick_same_ticker(trt, cand, fe, a.k, a.caliper, qcode, ycode)
        for _, row in tr.iterrows():
            e = int(row["idx"])
            st = event_stats(r, v, rm, fe, e, a.dimson, a.est_lo, a.est_hi, a.min_obs)
            if st is None:
                skipped += 1
                continue
            mid = f"{tk}_{cal[e].date()}"
            rows.append(dict(match_id=mid, role="treated", control_type="", ticker=tk, event_date=cal[e], idx=e,
                             is_news=1, n_articles=row["n_articles"], topic=row["topic"], reuse=False, **st))
            for c, reuse in m.get(e, []):
                sc = event_stats(r, v, rm, fe, c, a.dimson, a.est_lo, a.est_hi, a.min_obs)
                if sc is None:
                    continue
                rows.append(dict(match_id=mid, role="control", control_type="same_ticker", ticker=tk,
                                 event_date=cal[c], idx=c, is_news=0, n_articles=0, topic=row["topic"], reuse=reuse, **sc))
    log.info("treated events dropped (no matches / not enough history for the market model): %d", skipped)

    # --- optional cross-sectional controls
    if a.cross_section:
        tks = list(FE)
        T = len(cal)
        LV = np.column_stack([FE[t][2]["log_vol20"].to_numpy() for t in tks])
        LT = np.column_stack([FE[t][2]["log_turn20"].to_numpy() for t in tks])
        CL = np.column_stack([clean_mask(NEWSIDX[t], T, a.window) for t in tks])
        sdv, sdt = np.nanstd(LV), np.nanstd(LT)
        have = {(r_["match_id"]) for r_ in rows if r_["role"] == "treated"}
        for r_ in [x for x in rows if x["role"] == "treated"]:
            e, j = r_["idx"], tks.index(r_["ticker"])
            ok = CL[e] & np.isfinite(LV[e]) & np.isfinite(LT[e]); ok[j] = False
            if ok.sum() < a.k:
                continue
            d = np.sqrt(((LV[e] - LV[e, j]) / sdv) ** 2 + ((LT[e] - LT[e, j]) / sdt) ** 2)
            d[~ok] = np.inf
            for jj in np.argsort(d)[:a.k]:
                if d[jj] > a.caliper:
                    break
                tk = tks[jj]
                rr, vv, fe = FE[tk]
                sc = event_stats(rr, vv, rm, fe, e, a.dimson, a.est_lo, a.est_hi, a.min_obs)
                if sc:
                    rows.append(dict(match_id=r_["match_id"], role="control", control_type="xsec", ticker=tk,
                                     event_date=cal[e], idx=e, is_news=0, n_articles=0, topic=r_["topic"], reuse=False, **sc))

    panel = pd.DataFrame(rows)
    if panel.empty:
        raise SystemExit("empty panel - check prices/events overlap")
    n0 = len(panel)
    if a.max_abs_ar0 > 0:
        bad = panel["ar0"].abs() > a.max_abs_ar0
        bad_ids = set(panel.loc[bad & (panel.role == "treated"), "match_id"])
        n_bad_t = len(bad_ids)
        panel = panel[~bad & ~panel["match_id"].isin(bad_ids)].copy()
        log.info("outlier rule |ar0| > %.2f: %d treated events removed with their controls, %d further control rows removed", a.max_abs_ar0, n_bad_t, int(bad.sum()) - n_bad_t)
    with open("exclusions.txt", "w", encoding="utf-8") as fh:
        fh.write(f"tickers dropped (zero-return share > {a.max_zero_share}): {dropped_tk}\n")
        fh.write(f"rows before outlier rule: {n0}, after: {len(panel)} (rule: |ar0| > {a.max_abs_ar0})\n")
    panel["year"] = pd.to_datetime(panel["event_date"]).dt.year
    # drop treated rows that ended up with no control at all (kept in a separate count)
    nctrl = panel[panel.role == "control"].groupby("match_id").size()
    panel["n_controls"] = panel["match_id"].map(nctrl).fillna(0).astype(int)
    panel.to_csv(a.out, index=False)

    # --- match quality
    pool = pd.concat(pool_rows)
    t = panel[panel.role == "treated"]
    q = []
    for ctype, lab in [("same_ticker", "same-ticker control"), ("xsec", "cross-section control")]:
        c = panel[(panel.role == "control") & (panel.control_type == ctype)]
        if c.empty:
            continue
        for f in FEATS:
            q.append(dict(control=lab, feature=f, matched_on=f in MATCH_FEATS,
                          smd_before=smd(t[f], pool[f]) if ctype == "same_ticker" else np.nan,
                          smd_after=smd(t[f], c[f])))
    pd.DataFrame(q).to_csv(a.quality, index=False)

    print("\n== panel summary ==")
    print(f"treated events: {(panel.role == 'treated').sum()}   controls: {(panel.role == 'control').sum()}")
    print(f"treated with >=1 control: {(t['n_controls'] > 0).sum()} of {len(t)}")
    print(panel.groupby("role")[["abs_ar0", "vol_ratio0"]].mean().round(4).to_string())
    print(pd.read_csv(a.quality).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

# FIX_V4 applied
