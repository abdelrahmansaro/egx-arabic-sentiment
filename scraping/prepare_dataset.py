"""
Turn headlines_clean.csv into an analysis-ready dataset.   python prepare_dataset.py

Reads : headlines_clean.csv  (from build_headline_dataset.py)
Writes: dataset_v1.csv            every headline with flags (nothing is deleted)
        events_ticker_day.csv     one row per stock and trading day with news
        coverage_ticker_year.csv  headlines per stock and year (to judge no-news days)
        label_sample_300.csv      300 headlines to label by hand (fill the 'label' column)
        dataset_report.txt        counts, and example titles for every flag so you can check the rules

Flags are rules based on Arabic keywords. They are a first pass: read the examples in the report and
tell me which rules are wrong.
"""
import re
from datetime import timedelta
from difflib import SequenceMatcher
import pandas as pd

df = pd.read_csv("headlines_clean.csv", parse_dates=["dt"])


def canon(s):
    s = str(s)
    s = re.sub("[\u064b-\u0652\u0640]", "", s)
    s = re.sub("[أإآ]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", s).strip()


df["t"] = df["title"].map(canon)

RULES = {
    "market_wide": ["فوتسي راسل", "ختام تعاملات", "البورصه المصريه تربح", "البورصه المصريه تخسر", "البورصه تربح",
                    "البورصه تخسر", "المؤشر الرئيسي", "مؤشرات البورصه", "الاسهم المصريه", "ايجي اكس", "حصاد"],
    "technical_analysis": ["مقاومه", "النطاق العرضي", "اختراق", "مستويات مهمه", "ارتداد", "ضغط بيعي",
                           "منطقه طلب", "منطقه عرض", "يختبر"],
}
EVENTS = {
    "dividend": ["توزيع", "كوبون"],
    "buyback": ["اسهم خزينه"],
    "capital": ["زياده راس", "راس المال", "راسمال", "اكتتاب", "اسهم مجانيه", "تجزئه"],
    "earnings": ["ارباح", "خسائر", "نتايج", "نتائج", "ايرادات", "صافي الربح", "مبيعات"],
    "agm": ["عموميه", "جمعيه عامه"],
    "m_and_a": ["استحواذ", "اندماج", "حصه", "صفقه"],
    "debt": ["قرض", "سندات", "صكوك", "تمويل", "توريق", "اقتراض"],
    "contract_project": ["عقد", "اتفاقيه", "مشروع", "ترسيه", "توسع"],
    "governance": ["مجلس الاداره", "استقاله", "تعيين", "الرئيس التنفيذي", "رئيس"],
}
for flag, kws in RULES.items():
    df[flag] = df["t"].map(lambda x: any(k in x for k in kws))


def event_type(x):
    for name, kws in EVENTS.items():
        if any(k in x for k in kws):
            return name
    return "other"


df["event_type"] = df["t"].map(event_type)
df["n_tickers_tagged"] = df.groupby("url")["ticker"].transform("nunique")
df["multi_ticker"] = df["n_tickers_tagged"] >= 2
df["broad_tag"] = df["n_tickers_tagged"] >= 4          # probably not about one company

# trading day: EGX trades Sunday to Thursday, closes about 14:30 Cairo time (holidays not handled here)
TRADING = {6, 0, 1, 2, 3}   # python weekday: Sun=6, Mon..Thu=0..3
def trade_date(row):
    d = row["dt"].normalize()
    late = row["time_known"] and (row["dt"].hour * 60 + row["dt"].minute >= 14 * 60 + 30)
    if late:
        d += timedelta(days=1)
    while d.weekday() not in TRADING:
        d += timedelta(days=1)
    return d
df["trade_date"] = df.apply(trade_date, axis=1)
df["after_close"] = df["time_known"] & (df["dt"].dt.hour * 60 + df["dt"].dt.minute >= 14 * 60 + 30)

# near-duplicates: same stock, same trade day, titles at least 85% alike -> keep the first
df = df.sort_values(["ticker", "trade_date", "dt"]).reset_index(drop=True)
df["near_duplicate"] = False
for _, g in df.groupby(["ticker", "trade_date"]):
    if len(g) < 2:
        continue
    kept = []
    for i, t in zip(g.index, g["t"]):
        if any(SequenceMatcher(None, t, k).ratio() >= 0.85 for k in kept):
            df.at[i, "near_duplicate"] = True
        else:
            kept.append(t)

df["year"] = df["dt"].dt.year
cov = df.groupby(["ticker", "year"]).size().unstack(fill_value=0)
cov.to_csv("coverage_ticker_year.csv")
df["thin_archive"] = df.apply(lambda r: cov.at[r["ticker"], r["year"]] < 12, axis=1)

df["analysis_ok"] = ~(df["market_wide"] | df["technical_analysis"] | df["broad_tag"] | df["near_duplicate"])
cols = ["ticker", "article_id", "dt", "time_known", "trade_date", "after_close", "title", "lead", "event_type",
        "market_wide", "technical_analysis", "multi_ticker", "broad_tag", "near_duplicate", "thin_archive",
        "analysis_ok", "has_fulltext", "url"]
df[cols].to_csv("dataset_v1.csv", index=False, encoding="utf-8-sig")

ev = df[df["analysis_ok"]].groupby(["ticker", "trade_date"]).agg(
    n_articles=("title", "size"), titles=("title", " | ".join), any_fulltext=("has_fulltext", "max")).reset_index()
ev.to_csv("events_ticker_day.csv", index=False, encoding="utf-8-sig")

pool = df[df["analysis_ok"]]
sample = pd.concat([g.sample(min(len(g), 50), random_state=7) for _, g in pool.groupby("year")])
sample = sample.sample(min(len(sample), 300), random_state=7)[["article_id", "ticker", "year", "title"]]
sample["label"] = ""
sample.to_csv("label_sample_300.csv", index=False, encoding="utf-8-sig")

L = [f"rows: {len(df)} | analysis_ok: {int(df.analysis_ok.sum())} ({df.analysis_ok.mean():.0%})",
     f"market_wide: {int(df.market_wide.sum())} | technical_analysis: {int(df.technical_analysis.sum())} | "
     f"broad_tag (4+ tickers): {int(df.broad_tag.sum())} | near_duplicate: {int(df.near_duplicate.sum())}",
     f"multi_ticker (2+): {int(df.multi_ticker.sum())} | time of day known: {df.time_known.mean():.0%} | after close: {int(df.after_close.sum())}",
     f"stock-years with fewer than 12 headlines (thin archive): {int((cov < 12).sum().sum())} of {cov.size}",
     "", "analysis_ok headlines per year:", pool.groupby("year").size().to_string(),
     "", "event types (analysis_ok):", pool["event_type"].value_counts().to_string(),
     "", "stock-days with news (analysis_ok): " + str(len(ev))]
for flag in ["market_wide", "technical_analysis", "broad_tag", "near_duplicate"]:
    L += ["", f"examples flagged {flag}:"] + ["  - " + t for t in df.loc[df[flag], "title"].sample(min(8, int(df[flag].sum())), random_state=1)] if df[flag].any() else []
L += ["", "examples of event_type = other:"] + ["  - " + t for t in df.loc[df.event_type == "other", "title"].sample(8, random_state=1)] if (df.event_type == "other").sum() >= 8 else []
open("dataset_report.txt", "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L))
