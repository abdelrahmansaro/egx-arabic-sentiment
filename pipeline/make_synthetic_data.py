"""
make_synthetic_data.py - fake but realistic data in the SAME format as the real files,
so the whole pipeline can be tested before real prices exist.

Writes into --out (default synth/):
   headlines_clean.csv   ticker, article_id, dt, time_known, title, lead, has_fulltext, url
   prices/<T>.csv, prices/_EGX30.csv     date,open,high,low,close,volume
   truth.json            the planted effects, so tests can check they are recovered

What is planted (so we know the right answer):
   * news days: idiosyncratic volatility x1.5 on day 0 and volume x2  -> "news matters"
   * sentiment s in {-1, 0, +1} (title words): AR_0 += 0.30% * s, AR_1 += 0.40% * s,
     AR_2 += 0.20% * s   -> CAR(1,3) should load on sentiment with coefficient ~0.6% per
     unit s.  (~0.6%/(sd of s) in the regressions, which use standardised scores.)
   * thin trading: weaker tickers do not trade on 0-50% of days (stale price, zero volume,
     the return catches up on the next traded day)
   * market digests under 6-10 tickers, duplicate rows, 2-ticker articles, weekend and
     after-close publication times, 10% date-only rows (12:00, time_known False)
Event timing uses its own small implementation of the Sun-Thu / 14:30 rule.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = ["النيل", "الدلتا", "سيناء", "الأهرام", "المنصورة", "الإسكندرية", "أسوان", "طيبة", "النصر", "الشرق",
         "الغربية", "مصر الجديدة", "العربية", "الصعيد", "القناة", "السويس", "دمياط", "الفيوم", "الجيزة", "المحروسة",
         "الوادي", "النخيل", "الواحة", "الريادة", "الفجر", "الإخلاص", "المتحدة", "الكوثر", "الشمس", "البحر"]
POS_T = ["ارتفاع أرباح {n} بنسبة {x}% خلال الربع {q}", "{n} تحقق نموا في المبيعات وتوقعات ايجابية",
         "{n} توقع عقد جديد بقيمة {x} مليون جنيه"]
NEG_T = ["تراجع أرباح {n} بنسبة {x}% خلال الربع {q}", "{n} تسجل خسائر بقيمة {x} مليون جنيه",
         "انخفاض مبيعات {n} وتحذير من تراجع الأرباح"]
NEU_T = ["عمومية {n} تعقد اجتماعها يوم {x} من الشهر", "مجلس إدارة {n} يجتمع لمناقشة القوائم المالية",
         "{n} تعلن موعد توزيع الكوبون على المساهمين", "{n} تقرر زيادة رأس المال بقيمة {x} مليون جنيه"]
DIGESTS = ["البورصة المصرية تربح {x} مليار جنيه في ختام التعاملات", "الذهب يرتفع عالميا مع تراجع الدولار",
           "السعودية تبدأ غدا تصحيح أوضاع المخالفين لمدة شهرين", "أسعار النفط تتراجع في بداية التعاملات",
           "البنك المركزي يثبت أسعار الفائدة", "الإمارات تعلن حزمة جديدة لدعم الاقتصاد",
           "مؤشرات الأسهم الأمريكية تغلق على ارتفاع", "وول ستريت تفتح على انخفاض"]


def trading_days(start, end, rng):
    d = pd.date_range(start, end, freq="D")
    d = d[d.weekday.isin([6, 0, 1, 2, 3])]
    drop = rng.choice(len(d), size=int(len(d) / 260 * 12), replace=False)   # ~12 holidays a year
    return d.delete(drop)


def event_idx(ts, known_cutoff_minutes, cal_v):
    """own implementation of the rule: first trading day on which the news is tradable"""
    day = np.datetime64(ts.normalize().date(), "D")
    i = np.searchsorted(cal_v, day, "left")
    is_td = i < len(cal_v) and cal_v[i] == day
    mins = ts.hour * 60 + ts.minute
    if is_td and mins <= known_cutoff_minutes:
        return i
    return int(np.searchsorted(cal_v, day, "right"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="synth")
    ap.add_argument("--tickers", type=int, default=30)
    ap.add_argument("--news-per-ticker", type=int, default=180)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--effect", type=float, default=0.004, help="planted day-1 abnormal return per unit sentiment")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out); (out / "prices").mkdir(parents=True, exist_ok=True)

    cal = trading_days("2019-06-01", "2025-12-31", rng)
    cal_v = cal.values.astype("datetime64[D]")
    T = len(cal)
    tickers = [f"T{i:02d}" for i in range(a.tickers - 1)] + ["GPPL_r1"]
    cutoff = 14 * 60 + 30

    # ---------- articles
    rows = []
    news_day = {t: np.zeros(T, bool) for t in tickers}
    s_at = {t: np.zeros(T) for t in tickers}
    aid = 4_000_000
    start = cal[300]
    span_days = (cal[-1] - start).days
    for j, t in enumerate(tickers):
        name = NAMES[j % len(NAMES)]
        for _ in range(int(a.news_per_ticker * rng.uniform(0.5, 1.5))):
            ts = start + pd.Timedelta(days=int(rng.integers(0, span_days)))
            hour = int(rng.choice([8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21]))
            true_ts = ts + pd.Timedelta(hours=hour, minutes=int(rng.integers(0, 60)))
            s = int(rng.choice([-1, 0, 1], p=[0.3, 0.4, 0.3]))
            tmpl = {1: POS_T, -1: NEG_T, 0: NEU_T}[s]
            title = str(rng.choice(tmpl)).format(n=f"شركة {name}", x=int(rng.integers(2, 90)), q=int(rng.integers(1, 5)))
            known = rng.random() > 0.10
            e = event_idx(true_ts, cutoff, cal_v)        # truth uses the real publication time
            if e >= T - 6:
                continue
            news_day[t][e] = True
            s_at[t][e] += s
            aid += 1
            shown = true_ts if known else true_ts.normalize() + pd.Timedelta(hours=12)
            rec = dict(ticker=t, article_id=aid, dt=shown, time_known=known, title=title,
                       lead=f"القاهرة - مباشر: {title} وفق بيان للبورصة.", has_fulltext=False,
                       url=f"https://www.mubasher.info/news/{aid}/")
            rows.append(rec)
            if rng.random() < 0.05:                       # same article under a second ticker
                t2 = tickers[(j + 1) % len(tickers)]
                rows.append({**rec, "ticker": t2})        # (listing only; no price effect planted for t2)
            if rng.random() < 0.02:                       # exact duplicate
                rows.append(dict(rec))
    for d in range(14):                                   # digests under many tickers
        aid += 1
        ts = start + pd.Timedelta(days=int(rng.integers(0, span_days)), hours=int(rng.integers(8, 20)))
        title = str(rng.choice(DIGESTS)).format(x=int(rng.integers(1, 20)))
        for t in rng.choice(tickers, size=int(rng.integers(6, 11)), replace=False):
            rows.append(dict(ticker=t, article_id=aid, dt=ts, time_known=True, title=title, lead=title, has_fulltext=False,
                             url=f"https://www.mubasher.info/news/{aid}/"))
    hl = pd.DataFrame(rows).sort_values(["ticker", "dt"])
    hl.to_csv(out / "headlines_clean.csv", index=False, encoding="utf-8-sig")

    # ---------- prices
    rm = rng.normal(0.0003, 0.010, T)
    mkt = 1000 * np.exp(np.cumsum(rm))
    pd.DataFrame({"date": cal, "open": mkt, "high": mkt, "low": mkt, "close": mkt, "volume": 0}).to_csv(out / "prices" / "_EGX30.csv", index=False)
    truth = dict(effect_day0=0.75 * a.effect, effect_day1=a.effect, effect_day2=0.5 * a.effect,
                 car13_per_unit_sentiment=a.effect * 1.5 + 0.0, news_vol_mult=1.5, news_volume_mult=2.0)
    for j, t in enumerate(tickers):
        beta = rng.uniform(0.6, 1.4); sd = rng.uniform(0.012, 0.03); p_thin = rng.uniform(0, 0.5) if j % 3 == 0 else rng.uniform(0, 0.1)
        sdv = np.where(news_day[t], sd * 1.5, sd)
        idio = rng.normal(0, 1, T) * sdv
        drift = np.zeros(T)
        s = s_at[t]
        drift += truth["effect_day0"] * s
        drift[1:] += truth["effect_day1"] * s[:-1]
        drift[2:] += truth["effect_day2"] * s[:-2]
        r = beta * rm + idio + drift
        logp = np.log(rng.uniform(5, 80)) + np.cumsum(r)
        traded = rng.random(T) > p_thin
        traded[0] = True
        obs = logp.copy()
        for i in range(1, T):                              # stale price on non-trading days
            if not traded[i]:
                obs[i] = obs[i - 1]
        close = np.exp(obs)
        vol = np.exp(rng.normal(np.log(rng.uniform(5e4, 1e6)), 0.5, T)) * np.where(news_day[t], 2.0, 1.0) * traded
        pd.DataFrame({"date": cal, "open": close, "high": close, "low": close, "close": close, "volume": vol.round()}).to_csv(
            out / "prices" / f"{t}.csv", index=False)
    (out / "truth.json").write_text(json.dumps(truth, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"synthetic data in {out}/: {len(hl)} headline rows, {len(tickers)} tickers, {T} trading days")


if __name__ == "__main__":
    main()
