"""
04_news_vs_nonews.py - does company news change what the stock does at all?

This is the supervisor's "news vs no news" question and it is asked BEFORE any
sentiment is used: on a news day, are price moves and trading volume larger than
on comparable days without news?

Outcomes (all from 03_build_panel.py):
   abs_ar0      absolute abnormal return on the event day (size of the reaction)
   vol_ratio0   volume on day 0 / 60-day median volume (winsorised 1%/99%)
   rms_ar_0_2   RMS abnormal return over days 0-2

Tests
  1. PAIRED matched difference: for every treated day, outcome(treated) minus the mean
     outcome of its matched control days.  The average of these differences is the
     headline effect.  SEs are clustered by ticker and by event date (two-way), because
     returns of different stocks on the same day are correlated and so are the events
     of one stock over time.  (Also reported: ticker-only clustering.)
  2. Regression on the matched sample: outcome ~ news + log_vol20 + log_turn20 + |ret5|
     + ticker fixed effects + month fixed effects, same clustering.
  3. The same paired difference split by: liquidity tercile (ticker's median turnover),
     regime (before/after the 6 March 2024 float; inside/outside the 2022-03 .. 2023-01
     devaluation episodes) and by topic tag.
Nothing here says anything about the DIRECTION of news; that is 07_sentiment_event_study.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import mean_test, ols, setup_logging, winsor

log = setup_logging("newsnonews")
OUTCOMES = ["abs_ar0", "vol_ratio0", "rms_ar_0_2"]
FLOAT_DATE = pd.Timestamp("2024-03-06")
DEVAL = (pd.Timestamp("2022-03-01"), pd.Timestamp("2023-01-31"))


def paired(panel, ctype):
    """one row per treated event with (treated - mean control) for each outcome"""
    t = panel[panel.role == "treated"].set_index("match_id")
    c = panel[(panel.role == "control") & (panel.control_type == ctype)]
    cm = c.groupby("match_id")[OUTCOMES + ["log_turn60"]].mean()
    d = t.join(cm, rsuffix="_ctrl", how="inner")
    out = d[["ticker", "event_date", "topic", "log_turn60"]].copy()
    for o in OUTCOMES:
        out[o + "_diff"] = d[o] - d[o + "_ctrl"]
        out[o + "_treated"] = d[o]
        out[o + "_control"] = d[o + "_ctrl"]
    return out.reset_index()


def summarise(d, label, ctype):
    rows = []
    for o in OUTCOMES:
        x = d[o + "_diff"].to_numpy()
        two = mean_test(x, (d["ticker"].to_numpy(), d["event_date"].astype(str).to_numpy())) if len(d) > 30 else None
        one = mean_test(x, d["ticker"].to_numpy()) if len(d) > 5 else None
        if one is None:
            continue
        rows.append(dict(group=label, control=ctype, outcome=o, n_events=len(d),
                         treated_mean=d[o + "_treated"].mean(), control_mean=d[o + "_control"].mean(),
                         diff=one["mean"], se_ticker=one["se"], p_ticker=one["p"],
                         se_two_way=two["se"] if two else np.nan, p_two_way=two["p"] if two else np.nan))
    return rows


def regression(panel, outcome):
    s = panel[(panel.role == "treated") | ((panel.role == "control") & (panel.control_type == "same_ticker"))].copy()
    s = s[s["n_controls"] > 0].dropna(subset=[outcome, "log_vol20", "log_turn20", "ret5"])
    label = outcome
    if outcome == "vol_ratio0":
        y = np.log(winsor(s[outcome]).clip(lower=1e-3)).to_numpy(); label = "log_vol_ratio0"
    else:
        y = s[outcome].to_numpy()
    month = pd.to_datetime(s["event_date"]).dt.to_period("M").astype(str)
    D = pd.concat([pd.get_dummies(s["ticker"], prefix="tk", drop_first=True),
                   pd.get_dummies(month, prefix="m", drop_first=True)], axis=1).astype(float)
    X = np.column_stack([np.ones(len(s)), s["is_news"], s["log_vol20"], s["log_turn20"], s["ret5"].abs(), D.to_numpy()])
    names = ["const", "news", "log_vol20", "log_turn20", "abs_ret5"] + list(D.columns)
    r = ols(y, X, names, cluster=(s["ticker"].to_numpy(), s["event_date"].astype(str).to_numpy()))
    return dict(outcome=label, n=r["n"], news_coef=r["beta"][1], se=r["se"][1], t=r["t"][1], p=r["p"][1], r2=r["r2"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", default="panel_events.csv")
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(exist_ok=True)

    panel = pd.read_csv(a.panel, parse_dates=["event_date"])
    panel["vol_ratio0"] = winsor(panel["vol_ratio0"]) if panel["vol_ratio0"].notna().any() else panel["vol_ratio0"]
    ctypes = [c for c in ["same_ticker", "xsec"] if (panel.control_type == c).any()]

    main_rows, split_rows = [], []
    for ct in ctypes:
        d = paired(panel, ct)
        d = d.dropna(subset=["abs_ar0_diff"])
        main_rows += summarise(d, "all events", ct)
        if ct != "same_ticker":
            continue
        # liquidity terciles by ticker median turnover (log_turn60 as measured before each event)
        med = d.groupby("ticker")["log_turn60"].median()
        terc = pd.qcut(med, 3, labels=["low liquidity", "mid", "high liquidity"])
        d["liq"] = d["ticker"].map(terc)
        for g, sub in d.groupby("liq", observed=True):
            split_rows += summarise(sub, f"liquidity: {g}", ct)
        d["float"] = np.where(d["event_date"] >= FLOAT_DATE, "after 6 Mar 2024 float", "before float")
        d["deval"] = np.where((d["event_date"] >= DEVAL[0]) & (d["event_date"] <= DEVAL[1]), "devaluation episode 2022-03..2023-01", "outside episode")
        for col in ["float", "deval", "topic"]:
            for g, sub in d.groupby(col):
                split_rows += summarise(sub, f"{col}: {g}", ct)
        d.to_csv(out / "paired_differences.csv", index=False)

    main_df = pd.DataFrame(main_rows); split_df = pd.DataFrame(split_rows)
    main_df.to_csv(out / "news_vs_nonews_main.csv", index=False)
    split_df.to_csv(out / "news_vs_nonews_splits.csv", index=False)
    reg = pd.DataFrame([regression(panel, o) for o in ["abs_ar0", "vol_ratio0"]])
    reg.to_csv(out / "news_vs_nonews_regression.csv", index=False)

    pd.set_option("display.width", 200, "display.float_format", lambda x: f"{x:.4f}")
    lines = ["NEWS vs NO-NEWS (matched control days)", "=" * 60,
             "diff = treated minus matched controls; p-values use normal approximation", "",
             main_df.to_string(index=False), "", "Regression (matched sample, ticker + month FE, two-way clustered):",
             reg.to_string(index=False), "", "Splits (same-ticker controls):", split_df.to_string(index=False)]
    (out / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12 + len(main_df)]))
    print("\n", reg.to_string(index=False))


if __name__ == "__main__":
    main()
