"""
09_strategy_test.py - RQ3: can a long-short news strategy make money after costs?

Input : panel_events.csv, events.csv, scores.csv      Output: results/strategy_results.csv, results/strategy_summary.txt
Method (follows the logic of Chacon, Morillon & Wang 2023: trade the news, count costs, report it even if it is zero):
  * signal per ticker-day = standardised score of the route (A native Arabic, B translated, M mix).
    Standardisation is expanding-window (mean/sd of all EARLIER events only), so no look-ahead.
  * position = +1 if z >= q, -1 if z <= -q, else 0   (q = --q, default 0.5)
  * the signal is known at the close of day 0. The trade is held over the window only: entry at the close of
    day 0, 2 or 9 and exit at the close of day 2, 5 or 21, so the return is the CAR of
    that window (days 1-2, 3-5 or 10-21).  gross = position * CAR; net = gross - round-trip cost.
  * variants: long-short, long-only, and the benchmark 'all news days, always long'.
  * reported per route and window: number of trades, mean gross and net return per trade, share of
    winning trades, t-stat of the net mean clustered by event date.  Not annualised (events overlap).
  * --cost is an ASSUMPTION (default 0.6% round trip: commissions, stamp duty, spread). Check it
    against the broker's schedule.  The synthetic test uses --cost 0.
  * short-selling in Egypt is restricted: read the long-short rows as 'how much information is in the
    signal', the long-only rows as 'what an investor could actually do'.
A null result is a valid answer to RQ3.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import mean_test, setup_logging

log = setup_logging("strategy")
WINDOWS = [("1_2", "car1_2"), ("3_5", "car3_5"), ("10_21", "car10_21")]


def expanding_z(s, min_n=100):
    m = s.expanding().mean().shift(1); sd = s.expanding().std().shift(1)
    z = (s - m) / sd
    z[s.expanding().count().shift(1) < min_n] = np.nan
    return z


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", default="panel_events.csv"); ap.add_argument("--events", default="events.csv")
    ap.add_argument("--scores", default="scores.csv"); ap.add_argument("--out", default="results")
    ap.add_argument("--q", type=float, default=0.5); ap.add_argument("--cost", type=float, default=0.006)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    panel = pd.read_csv(a.panel, parse_dates=["event_date"])
    ev = pd.read_csv(a.events, encoding="utf-8-sig", parse_dates=["event_date"])
    sc = pd.read_csv(a.scores, encoding="utf-8-sig")
    routes = [r for r in "AB" if f"score_{r}" in sc]
    e = ev[ev.is_company_news == 1].merge(sc[["text_id"] + [f"score_{r}" for r in routes]], on="text_id")
    g = e.groupby(["ticker", "event_date"])[[f"score_{r}" for r in routes]].mean().reset_index()
    t = panel[panel.role == "treated"].merge(g, on=["ticker", "event_date"]).sort_values(["event_date", "idx"]).reset_index(drop=True)
    for r in routes:
        t[f"z_{r}"] = expanding_z(t[f"score_{r}"])
    if len(routes) == 2:
        zm = (t["z_A"] + t["z_B"]) / 2
        t["z_M"] = expanding_z(zm)   # FIX: re-standardised on earlier events only (was full-sample corr = look-ahead)
        routes = routes + ["M"]
    rows = []
    for lab, y in WINDOWS:
        d0 = t.dropna(subset=[y])
        rows.append(dict(window=lab, route="benchmark: all news, long", variant="long", n_trades=len(d0),
                         mean_gross=d0[y].mean(), mean_net=(d0[y] - a.cost).mean(), win_rate=((d0[y] - a.cost) > 0).mean(),
                         t_net=mean_test((d0[y] - a.cost).to_numpy(), d0["event_date"].astype(str).to_numpy())["t"]))
        for r in routes:
            d = d0.dropna(subset=[f"z_{r}"])
            pos = np.where(d[f"z_{r}"] >= a.q, 1, np.where(d[f"z_{r}"] <= -a.q, -1, 0))
            for variant, p in (("long-short", pos), ("long-only", np.where(pos > 0, 1, 0))):
                m = p != 0
                if m.sum() < 30:
                    continue
                gross = (p * d[y].to_numpy())[m]; net = gross - a.cost
                rows.append(dict(window=lab, route=r, variant=variant, n_trades=int(m.sum()), mean_gross=gross.mean(),
                                 mean_net=net.mean(), win_rate=(net > 0).mean(),
                                 t_net=mean_test(net, d["event_date"].astype(str).to_numpy()[m])["t"]))
    res = pd.DataFrame(rows); res["cost_assumed"] = a.cost
    hold = {"1_2": (0, 2), "3_5": (2, 5), "10_21": (9, 21)}   # FIX: state entry/exit explicitly
    res["entry_close_day"] = res["window"].map(lambda w: hold[w][0])
    res["exit_close_day"] = res["window"].map(lambda w: hold[w][1])
    res.to_csv(out / "strategy_results.csv", index=False)
    txt = f"STRATEGY TEST (per trade, round-trip cost {a.cost:.3%}, threshold |z|>={a.q})\n" + "=" * 70 + "\n" + res.round(5).to_string(index=False)
    (out / "strategy_summary.txt").write_text(txt, encoding="utf-8"); print(txt)


if __name__ == "__main__":
    main()

# FIX_V4 applied
