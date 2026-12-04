"""
test_pipeline.py - plain asserts (run by run_all_synthetic.sh, or: python test_pipeline.py).
Part 1 are unit tests with hand-computed answers (no data needed).
Part 2 checks the files produced by the synthetic run (planted effects recovered).
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", "").replace("0", "m", 1), HERE / name)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


prep = load("01_prepare_events.py")
panel = load("03_build_panel.py")


def test_event_day_rule():
    # a normal Sun-Thu calendar for Oct 2026 with Thu 8 Oct removed (pretend holiday)
    cal = pd.DatetimeIndex([d for d in pd.date_range("2026-10-01", "2026-10-31") if d.weekday() in {6, 0, 1, 2, 3}
                            and d != pd.Timestamp("2026-10-08")])
    def m(ts, known=True, unknown="after_close"):
        r = prep.map_event_dates(pd.Series(pd.to_datetime([ts])), pd.Series([known]), cal, 14 * 60 + 30, unknown)
        return r[0].date().isoformat()
    assert m("2026-10-11 10:00") == "2026-10-11"          # Sunday, before close -> same day
    assert m("2026-10-11 14:30") == "2026-10-11"          # exactly at the cutoff still counts
    assert m("2026-10-11 14:31") == "2026-10-12"          # after close -> Monday
    assert m("2026-10-15 09:00") == "2026-10-15"          # Thursday, trading day, before close
    assert m("2026-10-15 16:00") == "2026-10-18"          # Thursday after close -> Sunday
    assert m("2026-10-16 11:00") == "2026-10-18"          # Friday -> Sunday
    assert m("2026-10-17 11:00") == "2026-10-18"          # Saturday -> Sunday
    assert m("2026-10-08 11:00") == "2026-10-11"          # holiday Thursday -> next trading day (Sunday)
    assert m("2026-10-12 12:00", known=False) == "2026-10-13"                     # date-only, conservative
    assert m("2026-10-12 12:00", known=False, unknown="same_day") == "2026-10-12"  # date-only, optimistic


def test_no_lookahead_in_estimation_window():
    T = 600
    rng = np.random.default_rng(0)
    rm = rng.normal(0, .01, T)
    r = 0.9 * rm + rng.normal(0, .01, T)
    e = 400
    b1 = panel.market_model(r, rm, e)
    r2 = r.copy(); r2[e - 29:] += 5.0       # corrupt everything from day e-29 on (inside the 30-day gap and after)
    b2 = panel.market_model(r2, rm, e)
    assert np.allclose(b1, b2), "estimation window leaks data from e-29 onwards"
    assert panel.market_model(r, rm, 100) is None         # not enough history before day 100


def test_car_arithmetic():
    # r_m = 0 everywhere and stock returns r = 0 in the estimation window => alpha=beta=0 and AR = r
    T = 700
    rm = np.zeros(T); r = np.zeros(T)
    rm[:] = np.random.default_rng(1).normal(0, .01, T)   # market moves, stock is flat -> beta = 0
    e = 450
    r[e:e + 6] = [0.02, 0.01, -0.005, 0.003, 0.004, -0.001]
    rm[e:e + 6] = 0.0
    fe = pd.DataFrame({c: np.ones(T) for c in panel.FEATS + ["vmed60"]})
    v = np.ones(T)
    st = panel.event_stats(r, v, rm, fe, e, False)
    assert abs(st["ar0"] - 0.02) < 1e-12
    assert abs(st["car1_1"] - 0.01) < 1e-12
    assert abs(st["car1_2"] - (0.01 - 0.005)) < 1e-12
    assert abs(st["car3_5"] - (0.003 + 0.004 - 0.001)) < 1e-12
    assert abs(st["car1_3"] - (0.01 - 0.005 + 0.003)) < 1e-12
    assert abs(st["car1_5"] - (0.01 - 0.005 + 0.003 + 0.004 - 0.001)) < 1e-12
    assert abs(st["car01"] - 0.03) < 1e-12


def test_clean_mask():
    c = panel.clean_mask({50}, 100, 5)
    assert not c[45:56].any() and c[44] and c[56]


# ------------------------------------------------------------------ synthetic run checks
def test_controls_have_no_news_in_window():
    p = pd.read_csv("panel_events.csv", parse_dates=["event_date"])
    ev = pd.read_csv("events.csv", encoding="utf-8-sig", parse_dates=["event_date"])
    ev = ev[ev.is_company_news == 1]
    cal = pd.read_csv("trading_calendar.csv", parse_dates=["date"])["date"]
    pos = {d: i for i, d in enumerate(cal)}
    news = {(t, pos[d]) for t, d in zip(ev.ticker, ev.event_date) if d in pos}
    ctrl = p[(p.role == "control") & (p.control_type == "same_ticker")]
    assert len(ctrl) > 500
    for t, i in zip(ctrl.ticker, ctrl.idx):
        assert not any((t, j) in news for j in range(i - 5, i + 6)), f"control {t} {i} has news within +-5 days"
    x = p[(p.role == "control") & (p.control_type == "xsec")]
    for t, i in zip(x.ticker, x.idx):
        assert not any((t, j) in news for j in range(i - 5, i + 6))
    tr = p[p.role == "treated"]
    assert (tr.idx.values[:5] >= 61).all()


def test_planted_effects_recovered():
    truth = json.loads(Path("truth.json").read_text(encoding="utf-8"))
    nn = pd.read_csv("results/news_vs_nonews_main.csv")
    r = nn[(nn.control == "same_ticker") & (nn.outcome == "abs_ar0")].iloc[0]
    assert r["diff"] > 0 and r["p_two_way"] < 0.01, r
    v = nn[(nn.control == "same_ticker") & (nn.outcome == "vol_ratio0")].iloc[0]
    assert v["diff"] > 0.3 and v["p_two_way"] < 0.01, v
    reg = pd.read_csv("results/sentiment_regressions.csv")
    a = reg[(reg.outcome == "car1_2") & (reg.spec == "A") & (reg.variable == "score_A_z")].iloc[0]
    b = reg[(reg.outcome == "car1_2") & (reg.spec == "B") & (reg.variable == "score_B_z")].iloc[0]
    assert a["coef"] > 0 and a["p"] < 0.01, a
    assert b["coef"] > 0 and b["p"] < 0.05, b
    assert a["t"] > b["t"], "stub A has less noise than stub B, A should win"
    late = reg[(reg.outcome == "car3_5") & (reg.spec == "A") & (reg.variable == "score_A_z")].iloc[0]
    assert abs(late["t"]) < 3 and abs(late["coef"]) < abs(a["coef"]), ("effect is planted in days 1-2 only", late)
    wf = pd.read_csv("results/walk_forward.csv")
    acc = wf[(wf.window == "1_2")].set_index("model")["accuracy"]
    assert acc["A"] > acc["no-signal (train mean)"], acc
    print("planted effects recovered: |AR0| diff %.4f (p=%.1e); volume ratio diff %.2f; CAR(1,2) on score_A coef %.5f (t=%.1f), score_B coef %.5f (t=%.1f); OOS accuracy A %.3f B %.3f base %.3f" % (
        r["diff"], r["p_two_way"], v["diff"], a["coef"], a["t"], b["coef"], b["t"], acc["A"], acc["B"], acc["no-signal (train mean)"]))


def test_profile_and_strategy():
    prof = pd.read_csv("results/event_profile.csv")
    g = prof[(prof.control == "same_ticker") & (prof.measure == "av")]
    assert g.loc[g["diff"].abs().idxmax(), "day"] in (-1, 0, 1), "volume peak should be around day 0"
    assert (g[g.day < -1]["diff"].abs() < g[g.day == 0]["diff"].abs().iloc[0]).all()
    s = pd.read_csv("results/strategy_results.csv")
    r = s[(s.window == "1_2") & (s.route == "A") & (s.variant == "long-short")].iloc[0]
    assert r["mean_gross"] > 0 and r["t_net"] > 2, r
    print("profile peak ok; strategy A 1-2 gross %.4f t=%.1f" % (r["mean_gross"], r["t_net"]))


if __name__ == "__main__":
    unit = [test_event_day_rule, test_no_lookahead_in_estimation_window, test_car_arithmetic, test_clean_mask]
    for f in unit:
        f(); print("ok  ", f.__name__)
    if Path("panel_events.csv").exists() and Path("results/sentiment_regressions.csv").exists():
        for f in (test_controls_have_no_news_in_window, test_planted_effects_recovered, test_profile_and_strategy):
            f(); print("ok  ", f.__name__)
    else:
        print("(synthetic-run checks skipped: no panel/results in this folder)")
