"""
08_event_profile.py - RQ1, second half: what does the event window look like, and is it news or attention?

Input : panel_events.csv (from 03_build_panel.py --cross-section)
Output: results/event_profile.csv, results/attention_check.csv, results/profile_summary.txt,
        results/event_profile.png (if matplotlib is installed)

1. Profile.  For every day k = -5 ... +21 around the news day: treated minus matched no-news
   control (same stock), for the abnormal return (ar_k) and abnormal volume (av_k, log
   volume minus its estimation-window mean).  The mean difference, a two-way clustered t-stat
   (ticker, date) and the peak day (largest |mean|) are reported.  The literature expects the
   peak near day 0 and a decay afterwards; a peak BEFORE day 0 would point to leakage or to
   news that follows the price.
2. Shape of the day-0 return.  Skew, kurtosis, 1/5/50/95/99 % quantiles and the share of
   positive vs negative AR0 on news days against control days (is news biased towards
   negative moves, are the tails fatter?).
3. Attention check ("news follows price").  If agencies write about stocks that already moved,
   the return in days -5...-1 (pre_car5) and on day -1 (ar_m1) of news days should be large in
   absolute value compared with control days, and the news should agree in sign with the
   earlier move.  Reported for all news and by topic (price_commentary = technical-analysis
   articles written after a move).
   CAVEAT: controls are required to have no news within +-5 days, treated days are not, so a treated
   day often sits right after another news day (clustered news, extra volatility).  This alone makes
   the pre-event |return| a bit larger on news days (visible even in the synthetic data, where no
   attention effect is planted: about +0.2 pp).  Read the attention numbers against that benchmark,
   and prefer the topic split (price_commentary vs earnings/AGM) over the overall number.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import mean_test, setup_logging

log = setup_logging("profile")
KS = list(range(-5, 22))


def lab(k):
    return f"{'m' if k < 0 else 'p'}{abs(k)}"


def paired(panel, ctype, cols):
    t = panel[panel.role == "treated"].set_index("match_id")
    c = panel[(panel.role == "control") & (panel.control_type == ctype)]
    cm = c.groupby("match_id")[cols].mean()
    d = t.join(cm, rsuffix="_ctrl", how="inner")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", default="panel_events.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    panel = pd.read_csv(a.panel, parse_dates=["event_date"])
    need = [f"ar_{lab(k)}" if k else "ar0" for k in KS]
    prof_cols = [c for c in need if c in panel] + [f"av_{lab(k)}" for k in KS if f"av_{lab(k)}" in panel]
    if not prof_cols:
        raise SystemExit("panel has no ar_/av_ profile columns - rerun 03_build_panel.py")
    # the 03 script names day 0 'ar0' and days k<0 'ar_m{k}' / k>0 'ar_p{k}' (days 1-5 also 'ar1'...'ar5')
    rows = []
    for ctype in [c for c in ["same_ticker", "xsec"] if (panel.control_type == c).any()]:
        d = paired(panel, ctype, prof_cols)
        for kind in ("ar", "av"):
            for k in KS:
                c = ("ar0" if k == 0 else f"ar_{lab(k)}") if kind == "ar" else f"av_{lab(k)}"
                if c not in d:
                    c2 = f"ar{k}" if (kind == "ar" and 0 < k <= 5) else None
                    if c2 and c2 in d:
                        c = c2
                    else:
                        continue
                x = (d[c] - d[c + "_ctrl"]).to_numpy()
                m = mean_test(x, (d["ticker"].to_numpy(), d["event_date"].astype(str).to_numpy()))
                rows.append(dict(control=ctype, measure=kind, day=k, n=m["n"], treated=d[c].mean(),
                                 control_mean=d[c + "_ctrl"].mean(), diff=m["mean"], se=m["se"], t=m["t"], p=m["p"]))
    prof = pd.DataFrame(rows)
    prof.to_csv(out / "event_profile.csv", index=False)

    lines = ["EVENT PROFILE, treated minus matched control (numbers only)", "=" * 64]
    for (ctype, kind), g in prof.groupby(["control", "measure"]):
        pk = g.loc[g["diff"].abs().idxmax()]
        lines += ["", f"{kind.upper()} vs {ctype}: peak at day {int(pk.day)} (diff {pk['diff']:.5f}, t={pk.t:.1f})",
                  g[["day", "diff", "t", "p"]].round(5).to_string(index=False)]

    # shape of day 0
    t = panel[panel.role == "treated"]; c = panel[(panel.role == "control") & (panel.control_type == "same_ticker")]
    shape = []
    for name, d in [("news days", t), ("control days", c)]:
        x = d["ar0"].dropna()
        q = x.quantile([.01, .05, .5, .95, .99])
        shape.append(dict(group=name, n=len(x), mean=x.mean(), sd=x.std(), skew=x.skew(), kurt=x.kurt(),
                          q01=q[.01], q05=q[.05], q50=q[.5], q95=q[.95], q99=q[.99],
                          share_pos=(x > 0).mean(), share_neg=(x < 0).mean()))
    shape = pd.DataFrame(shape)
    shape.to_csv(out / "day0_shape.csv", index=False)
    lines += ["", "DAY-0 ABNORMAL RETURN, SHAPE", shape.round(5).to_string(index=False)]

    # attention check
    att = []
    groups = [("all news", t)] + [(f"topic={k}", g) for k, g in t.groupby("topic") if len(g) >= 30]
    cm = c.assign(pre_car5=c["pre_car5"].abs(), ar_m1=c["ar_m1"].abs()).groupby("match_id")[["pre_car5", "ar_m1"]].mean().add_suffix("_ctrl")  # mean of |x| over controls
    for name, g in groups:
        g = g.set_index("match_id").join(cm, how="inner")
        for col in ("pre_car5", "ar_m1"):
            if col not in g:
                continue
            x = (g[col].abs() - g[col + "_ctrl"]).to_numpy()
            m = mean_test(x, (g["ticker"].to_numpy(), g["event_date"].astype(str).to_numpy()))
            same = np.sign(g[col]) == np.sign(g["ar0"])
            att.append(dict(group=name, measure=f"|{col}| treated minus control", n=m["n"], diff=m["mean"], t=m["t"], p=m["p"],
                            share_same_sign_as_ar0=float(same.mean())))
    att = pd.DataFrame(att)
    att.to_csv(out / "attention_check.csv", index=False)
    lines += ["", "ATTENTION CHECK: is the move BEFORE day 0 larger on news days?", att.round(5).to_string(index=False)]
    (out / "profile_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:3] + ["..."] + lines[-12:]))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        g = prof[prof.control == prof.control.iloc[0]]
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
        for a_, kind, ttl in zip(ax, ("ar", "av"), ("abnormal return", "abnormal volume (log)")):
            h = g[g.measure == kind]
            a_.bar(h.day, h["diff"], color="#2b6cb0"); a_.axhline(0, color="k", lw=.6)
            a_.set_title(f"{ttl}: news minus matched no-news"); a_.set_xlabel("trading day relative to news")
        fig.tight_layout(); fig.savefig(out / "event_profile.png", dpi=150)
    except Exception as ex:  # plotting is optional
        log.info("no plot: %s", ex)


if __name__ == "__main__":
    main()
