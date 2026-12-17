"""
07_sentiment_event_study.py - RQ2: does sentiment matter, and which signal captures it best:
the native Arabic score (A), the translate-then-FinBERT score (B), or a mix of both (M)?

Input : panel_events.csv (treated rows only are used), events.csv, scores.csv
Output: results/sentiment_regressions.csv, results/walk_forward.csv,
        results/route_comparison.csv, results/sentiment_summary.txt
This script only reports numbers.  It makes no claim about which route is better.

1. Ticker-day signal.  All company articles of one ticker on one event day are averaged per
   route (score_A, score_B), then standardised (mean 0, sd 1) so the coefficients are
   comparable ("effect of a 1-sd more positive day").  The mix M is the average of the two
   standardised scores, standardised again.
2. STEP ONE, does sentiment matter at all?  Regressions of the cumulative abnormal return on
   each signal, for three non-overlapping windows that start after day 0:
        days 1-2 (car1_2), days 3-5 (car3_5), days 10-21 (car10_21)
   on (a) score_A  (b) score_B  (c) score_M  (d) A and B together, plus controls known BEFORE the
   event: log 60-day turnover (size/liquidity proxy; no market cap), share of zero-return days
   in the last 60 days (thin trading), return over the last 5 days, log 20-day volatility.
   SEs clustered two-way by ticker and event date.  If no signal is significant in any window,
   the route comparison below has nothing to explain and should be read that way.
3. STEP TWO, out-of-sample with PURGED + EMBARGOED walk-forward splits.  Events are sorted in
   time and cut into --folds consecutive test blocks.  For a test block that starts on trading
   day s, the training set only contains events whose return window has completely ended before
   s - embargo:      idx + window_end + embargo < s      (window_end = 2, 5 or 21).
   Why: a training event just before the test block would share return days with it
   (leakage); a random k-fold would do this all the time.  Default embargo = 5 trading days
   on top of the window length.  Model: OLS of CAR on the score (and an intercept), fit on the
   training part only; the prediction is "up" if the fitted CAR > 0.  Reported: directional
   accuracy, MCC, and the base rate of up-moves so you can see what 'no skill' looks like.
4. Route comparison on the pooled out-of-sample predictions: paired bootstrap that resamples
   whole event DATES (so same-day events stay together) 2000 times for the difference in
   accuracy, and a Diebold-Mariano style test on the squared error difference of the CAR
   forecasts (cluster-robust by date).  Pairs: A vs B, and the mix M against each route.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import mcc_binary, mean_test, ols, setup_logging

log = setup_logging("sentiment")
CONTROLS = ["log_turn60", "zero60", "ret5", "log_vol20"]
WINDOWS = [("1_2", "car1_2", 2), ("3_5", "car3_5", 5), ("10_21", "car10_21", 21)]   # label, column, last day


def build_signal(panel, ev, sc):
    cols = [c for c in ["score_A", "score_B"] if c in sc]
    e = ev[ev.is_company_news == 1].merge(sc[["text_id"] + cols], on="text_id")
    g = e.groupby(["ticker", "event_date"])[cols].mean().reset_index()
    t = panel[panel.role == "treated"].merge(g, on=["ticker", "event_date"], how="inner")
    for c in cols:
        t[c + "_z"] = (t[c] - t[c].mean()) / t[c].std()
    if len(cols) == 2:
        m = (t["score_A_z"] + t["score_B_z"]) / 2
        t["score_M"] = m
        t["score_M_z"] = (m - m.mean()) / m.std()
    return t


def regressions(t, routes):
    rows = []
    specs = [(f"score_{r}_z",) for r in routes] + ([("score_A_z", "score_B_z")] if "A" in routes and "B" in routes else [])
    for lab, y, _ in WINDOWS:
        for spec in specs:
            d = t.dropna(subset=[y, *spec, *CONTROLS])
            if len(d) < 50:
                continue
            X = np.column_stack([np.ones(len(d))] + [d[c] for c in spec] + [d[c] for c in CONTROLS])
            r = ols(d[y].to_numpy(), X, ["const", *spec, *CONTROLS],
                    cluster=(d["ticker"].to_numpy(), d["event_date"].astype(str).to_numpy()))
            for j, nm in enumerate(spec, start=1):
                rows.append(dict(window=lab, outcome=y, spec="+".join(s[6] for s in spec), variable=nm, coef=r["beta"][j],
                                 se=r["se"][j], t=r["t"][j], p=r["p"][j], n=r["n"], r2=r["r2"]))
    return pd.DataFrame(rows)


def walk_forward(t, routes, lab, y, last, folds, embargo, min_train=200):
    d = t.dropna(subset=[y, *[f"score_{r}_z" for r in routes]]).sort_values("idx").reset_index(drop=True)
    if len(d) < 2 * min_train:
        return pd.DataFrame()
    edges = np.quantile(d["idx"], np.linspace(0, 1, folds + 2))
    preds = []
    for f in range(1, folds + 1):
        s, e = edges[f], edges[f + 1] + (1 if f == folds else 0)
        te = d[(d.idx >= s) & (d.idx < e)]
        tr = d[d.idx + last + embargo < s]
        if len(tr) < min_train or te.empty:
            continue
        row = te[["ticker", "event_date", "idx", y]].copy()
        row["fold"] = f; row["n_train"] = len(tr)
        models = [(r, [f"score_{r}_z"]) for r in routes] + ([("AB", ["score_A_z", "score_B_z"])] if "A" in routes and "B" in routes else [])
        for name, cols in models:
            Xtr = np.column_stack([np.ones(len(tr))] + [tr[c] for c in cols])
            b = np.linalg.lstsq(Xtr, tr[y].to_numpy(), rcond=None)[0]
            Xte = np.column_stack([np.ones(len(te))] + [te[c] for c in cols])
            row[f"pred_{name}"] = Xte @ b
        row["train_mean"] = tr[y].mean()
        preds.append(row)
    return pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()


def evaluate(p, lab, y, models):
    rows = []
    up = (p[y] > 0).to_numpy()
    for m in models:
        yhat = p[f"pred_{m}"].to_numpy()
        pred_up = yhat > 0
        rows.append(dict(window=lab, model=m, n_test=len(p), accuracy=(pred_up == up).mean(), mcc=mcc_binary(up, pred_up),
                         share_up_actual=up.mean(), share_up_predicted=pred_up.mean(),
                         mse=np.mean((p[y] - yhat) ** 2)))
    base = np.mean((p[y] - p["train_mean"]) ** 2)
    rows.append(dict(window=lab, model="no-signal (train mean)", n_test=len(p), accuracy=max(up.mean(), 1 - up.mean()),
                     mcc=0.0, share_up_actual=up.mean(), share_up_predicted=np.nan, mse=base))
    return rows


def compare(p, lab, y, m1, m2, n_boot=2000, seed=1):
    up = (p[y] > 0).to_numpy()
    c1 = ((p[f"pred_{m1}"] > 0).to_numpy() == up).astype(float)
    c2 = ((p[f"pred_{m2}"] > 0).to_numpy() == up).astype(float)
    dates = p["event_date"].astype(str).to_numpy()
    uniq, inv = np.unique(dates, return_inverse=True)
    sums = np.bincount(inv, weights=c1 - c2); cnt = np.bincount(inv)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        boots[b] = sums[pick].sum() / cnt[pick].sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    dl = (p[y] - p[f"pred_{m1}"]) ** 2 - (p[y] - p[f"pred_{m2}"]) ** 2     # >0 means m1 is worse
    dm = mean_test(dl.to_numpy(), dates)
    return dict(window=lab, pair=f"{m1} minus {m2}", acc_diff=float((c1 - c2).mean()), ci_low=lo, ci_high=hi,
                share_boot_positive=float((boots > 0).mean()), dm_mean_loss_diff=dm["mean"],
                dm_t=dm["t"], dm_p=dm["p"], n=len(p))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", default="panel_events.csv")
    ap.add_argument("--events", default="events.csv")
    ap.add_argument("--scores", default="scores.csv")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--embargo", type=int, default=5, help="trading days on top of the window length")
    a = ap.parse_args()
    if a.embargo < 5:
        log.warning("embargo < 5 trading days can leak across windows; use >= 5")
    out = Path(a.outdir); out.mkdir(exist_ok=True)

    panel = pd.read_csv(a.panel, parse_dates=["event_date"])
    ev = pd.read_csv(a.events, encoding="utf-8-sig", parse_dates=["event_date"])
    sc = pd.read_csv(a.scores, encoding="utf-8-sig")
    base_routes = [r for r in "AB" if f"score_{r}" in sc]
    t = build_signal(panel, ev, sc)
    routes = base_routes + (["M"] if len(base_routes) == 2 else [])
    log.info("treated ticker-days with a score: %d", len(t))
    if len(base_routes) == 2:
        log.info("corr(score_A, score_B) = %.3f", t["score_A"].corr(t["score_B"]))

    reg = regressions(t, routes)
    single = reg['spec'].isin(['A', 'B', 'M'])          # FIX: Holm / Bonferroni over these tests
    reg['p_holm'] = np.nan; reg['p_bonferroni'] = np.nan
    if single.any():
        p = reg.loc[single, 'p'].to_numpy(); m = len(p); adj = np.empty(m); run = 0.0
        for rank, i in enumerate(np.argsort(p)):
            run = max(run, min(1.0, (m - rank) * p[i])); adj[i] = run
        reg.loc[single, 'p_holm'] = adj
        reg.loc[single, 'p_bonferroni'] = np.minimum(1.0, p * m)
    reg.to_csv(out / "sentiment_regressions.csv", index=False)
    models = routes + (["AB"] if len(base_routes) == 2 else [])
    wf, cmp_rows = [], []
    for lab, y, last in WINDOWS:
        p_ = walk_forward(t, routes, lab, y, last, a.folds, a.embargo)
        if p_.empty:
            log.warning("no usable walk-forward folds for window %s", lab)
            continue
        wf += evaluate(p_, lab, y, models)
        if len(base_routes) == 2:
            for m1, m2 in [("A", "B"), ("M", "A"), ("M", "B")]:
                cmp_rows.append(compare(p_, lab, y, m1, m2))
    wf = pd.DataFrame(wf); cmpdf = pd.DataFrame(cmp_rows)
    wf.to_csv(out / "walk_forward.csv", index=False)
    cmpdf.to_csv(out / "route_comparison.csv", index=False)

    pd.set_option("display.width", 200, "display.float_format", lambda x: f"{x:.4f}")
    txt = ["SENTIMENT vs ABNORMAL RETURNS, windows days 1-2, 3-5, 10-21 (numbers only, no interpretation)", "=" * 60,
           f"events with scores: {len(t)}; folds {a.folds}; embargo {a.embargo} trading days", "",
           "In-sample regressions (coef = CAR change for +1 sd of the score; two-way clustered SE):",
           reg.to_string(index=False), "", "Walk-forward (purged, embargoed) out-of-sample:", wf.to_string(index=False)]
    if not cmpdf.empty:
        txt += ["", "Route comparison (paired bootstrap by date; DM-style test on squared errors; 'M' = mix of A and B):", cmpdf.to_string(index=False)]
    (out / "sentiment_summary.txt").write_text("\n".join(txt), encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()

# FIX_V4 applied
