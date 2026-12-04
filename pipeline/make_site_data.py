"""
make_site_data.py - turns the results/ folder into results.json for the thesis companion website.

Usage:  python make_site_data.py [results_dir] [out.json] [--demo] [--work DIR]
--work DIR: folder with events.csv, price_coverage.csv, cleaning_report.txt (default: parent of results_dir). They give the
descriptive 'data' panel of the website (news per year and topic, articles per ticker, cleaning steps, thin trading).
Use --demo ONLY for results made from synthetic data: the website then shows a red 'demo data' banner.
Missing files are fine; the website shows 'not run yet' for those panels.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

argv = sys.argv[1:]
work_arg = None
if "--work" in argv:
    i = argv.index("--work"); work_arg = argv[i + 1]; del argv[i:i + 2]
args = [a for a in argv if not a.startswith("--")]
rd = Path(args[0] if args else "results")
out = Path(args[1] if len(args) > 1 else "results.json")
work = Path(work_arg) if work_arg else rd.resolve().parent
demo = "--demo" in sys.argv


def descriptives(w):
    import re
    d = {}
    ev = w / "events.csv"
    if ev.exists():
        e = pd.read_csv(ev, encoding="utf-8-sig", parse_dates=["event_date"])
        c = e[e.is_company_news == 1]
        d["per_year"] = [{"year": int(y), "n": int(n)} for y, n in c.event_date.dt.year.value_counts().sort_index().items()]
        d["topics"] = [{"topic": t, "n": int(n)} for t, n in c.topic.value_counts().items()]
        per = c.groupby("ticker").size()
        edges = [0, 10, 25, 50, 100, 200, 500, 10**9]
        labs = ["1-10", "11-25", "26-50", "51-100", "101-200", "201-500", ">500"]
        h = pd.cut(per, [e_ for e_ in edges], labels=labs, right=True).value_counts().reindex(labs).fillna(0)
        d["per_ticker"] = [{"bin": k, "n": int(v)} for k, v in h.items()]
        d["totals"] = {"articles": int(len(e)), "company_news_articles": int(len(c)), "tickers_with_news": int(per.shape[0]),
                       "ticker_days": int(c.groupby(["ticker", "event_date"]).ngroups),
                       "share_market_digest": float(e.market_digest.mean()) if "market_digest" in e else None,
                       "share_time_unknown": float((~e.time_known.astype(str).str.lower().isin(["true", "1", "1.0"])).mean()) if "time_known" in e else None,
                       "first": str(c.event_date.min().date()), "last": str(c.event_date.max().date())}
    pc = w / "price_coverage.csv"
    if pc.exists():
        c = pd.read_csv(pc)
        c = c[c.ticker != "_EGX30"] if "ticker" in c else c
        z = c["zero_ret_share"].dropna() if "zero_ret_share" in c else pd.Series(dtype=float)
        bins = [0, .05, .1, .2, .3, .5, 1.0001]
        labs = ["<5%", "5-10%", "10-20%", "20-30%", "30-50%", ">50%"]
        hz = pd.cut(z, bins, labels=labs, right=False).value_counts().reindex(labs).fillna(0)
        d["thin_trading"] = [{"bin": k, "n": int(v)} for k, v in hz.items()]
        d["coverage"] = {"tickers": int(len(c)), "usable": int((c.n_days.fillna(0) >= 100).sum()) if "n_days" in c else None,
                         "median_days": float(c.n_days.median()) if "n_days" in c else None,
                         "median_zero_ret_share": float(z.median()) if len(z) else None}
    cr = w / "cleaning_report.txt"
    if cr.exists():
        steps = []
        for line in cr.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                break
            m = re.match(r"^(.*\S)\s{2,}(\d+)$", line)
            if m:
                steps.append({"label": m.group(1), "n": int(m.group(2))})
        d["cleaning"] = steps
    return d



def rd_csv(name):
    p = rd / name
    return pd.read_csv(p) if p.exists() else None


def recs(df, cols):
    if df is None:
        return None
    df = df[[c for c in cols if c in df.columns]].copy()
    return json.loads(df.to_json(orient="records"))


nn = rd_csv("news_vs_nonews_main.csv")
if nn is not None:
    nn = nn[(nn.group == "all events")]
prof = rd_csv("event_profile.csv")
strat = rd_csv("strategy_results.csv")
data = {
    "meta": {"source": "demo" if demo else "real", "n_events": int(nn.n_events.max()) if nn is not None and len(nn) else None},
    "data": descriptives(work),
    "rq1": {
        "news_vs_nonews": recs(nn, ["control", "outcome", "n_events", "treated_mean", "control_mean", "diff", "p_two_way"]),
        "profile": recs(prof, ["control", "measure", "day", "diff", "p", "t"]),
        "shape": recs(rd_csv("day0_shape.csv"), ["group", "n", "mean", "sd", "skew", "kurt", "q01", "q99", "share_neg", "share_pos"]),
        "attention": recs(rd_csv("attention_check.csv"), ["group", "measure", "n", "diff", "t", "p", "share_same_sign_as_ar0"]),
        "splits": recs(rd_csv("news_vs_nonews_splits.csv"), ["group", "control", "outcome", "n_events", "diff", "p_two_way"]),
    },
    "rq2": {
        "regressions": recs(rd_csv("sentiment_regressions.csv"), ["window", "spec", "variable", "coef", "se", "t", "p", "n"]),
        "walk_forward": recs(rd_csv("walk_forward.csv"), ["window", "model", "n_test", "accuracy", "mcc"]),
        "route_comparison": recs(rd_csv("route_comparison.csv"), ["window", "pair", "acc_diff", "ci_low", "ci_high", "dm_p"]),
        "heterogeneity": recs(rd_csv("heterogeneity.csv"), ["dimension", "group", "route", "n", "coef", "t", "p"]),
    },
    "rq3": {
        "strategy": recs(strat, ["window", "route", "variant", "n_trades", "mean_gross", "mean_net", "win_rate", "t_net", "cost_assumed"]),
    },
}
out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
print("wrote", out, "| source:", data["meta"]["source"], "| panels with data:", [k for k, v in {**data["data"], **data["rq1"], **data["rq2"], **data["rq3"]}.items() if v])
