"""
01_prepare_events.py - clean the scraped headlines and turn every article into
an EVENT with a well-defined trading day.

Input : headlines_clean.csv  (ticker, article_id, dt, time_known, title, lead, ...)
Output: events.csv, cleaning_report.txt   (the report goes straight into the data chapter)

What it does, in order (the report lists the row count after every step):
  1. strip boilerplate (login-wall text, the "ticker -3.3% 6.09 -0.21" price
     strings that Mubasher glues into the card text, the "القاهرة - مباشر:" dateline)
  2. de-duplicate: same ticker + same normalised title + same calendar day.
     Normalisation (tashkeel/tatweel, alef/yaa/taa-marbuta, Arabic digits) is used
     for the KEY only; the text kept is the original.
  3. count in how many tickers each article (article_id) and each title shows up.
     Market digests (e.g. a Saudi-labour-law story filed under 10 tickers) are not
     news about the company and would be a fake "news day" -> flagged market_digest:
         n_tickers >= 5, OR market-wide words in the title and n_tickers >= 2.
     They stay in the file (flag) but the panel only treats is_company_news == 1
     as a treated event.
  4. topic tag by Arabic keywords (earnings, capital increase, dividend, AGM, board,
     stake, financing, other).  Used only for heterogeneity, never for the signal.
  5. event_date = first trading day on which the news could be traded.

Event-day rule (design choices to defend):
  * EGX trades Sunday to Thursday, so a Friday/Saturday article cannot move a price
    until Sunday.  We use the REAL trading calendar (days that actually have prices,
    from trading_calendar.csv) so public holidays are skipped automatically; if that
    file does not exist we fall back to Sun-Thu and log a warning.
  * The session closes at about 14:30 Cairo time (--cutoff, default 14:30; check the
    EGX website, the closing hours were changed in the past).  Published on a trading
    day at or before the cutoff -> day 0 is that same day.  After the cutoff, or on
    a non-trading day -> the next trading day.
  * Some rows only have a date, no time (time_known False, stored as 12:00).  Default
    --unknown-time after_close is the CONSERVATIVE choice: we assume the news came
    after the close, so the return window starts the next day and cannot contain
    look-ahead.  The cost is that some same-day reactions are mapped one day late.
    Use --unknown-time same_day to see how much that matters (robustness).
"""
import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import load_calendar, norm_ar, setup_logging

log = setup_logging("prepare")

# fragments that are page furniture, not news text
BOILERPLATE = [
    r"سجل الدخول[^.]*", r"تسجيل الدخول[^.]*", r"للاطلاع على المزيد[^.]*", r"اشترك[^.]*للمتابعة",
    r"قم بتسجيل الدخول[^.]*", r"إنشاء حساب[^.]*",
]
BOILER_RX = re.compile("|".join(BOILERPLATE))
# "ايه تي ليس ATLC -3.33% 6.09 -0.21" style price strings
PRICE_RX = re.compile(r"[^\s]+(?:\s[^\s]+){0,4}?\s[A-Za-z][A-Za-z0-9_]{1,9}\s[-+]?\d+(?:\.\d+)?%\s\d+(?:\.\d+)?\s[-+]?\d+(?:\.\d+)?")
DATELINE_RX = re.compile(r"^\s*(?:[\u0600-\u06FF]{2,15}\s*[-–—]\s*)?مباشر\s*(?:[-–—][^:]{0,40})?:\s*")

MARKET_RX = re.compile(
    r"البورصه|المؤشر الرئيسي|مؤشرات|الاسهم الامريكيه|وول ستريت|الذهب|النفط|الدولار|سعر الصرف|"
    r"البنك المركزي|الفيدرالي|اسواق الخليج|البورصات العربيه|السعوديه|الامارات|الاسهم الاوروبيه")

TOPICS = [  # first match wins; patterns are on normalised text
    # articles that comment on a price move or a chart ("stock tests resistance, targets ...") are written
    # AFTER the move, so they are tagged separately to test whether news follows the price (attention)
    ("price_commentary", r"مقاومه|مستهدف|يخترق|اختراق|يرتد|منطقه طلب|منطقه دعم|حاجز نفسي|نطاق تجميعي|دعم مهم|دعما مهما|دعم رئيسي|دعم محوري|القوه الشرائيه"),
    ("earnings", r"ارباح|خسائر|خساير|نتائج اعمال|صافي ربح|ايرادات|مبيعات|القوائم الماليه"),
    ("capital_increase", r"زياده راس المال|زياده رأس المال|زياده راسمال|زياده رسمال|اكتتاب"),
    ("dividend", r"توزيعات|توزيع ارباح|كوبون|اسهم مجانيه|توزيع نقدي"),
    ("agm", r"عموميه|الجمعيه العامه"),
    ("board", r"مجلس الاداره|رئيس مجلس|تعيين|استقاله"),
    ("stake", r"حصه|استحواذ|الاستحواذ|شراء اسهم|بيع اسهم|صفقه"),
    ("financing", r"تمويل|قرض|اقتراض|سندات|تسهيل ائتماني|تسهيلات"),
]
TOPIC_RX = [(n, re.compile(p)) for n, p in TOPICS]


def topic_of(text_norm):
    for name, rx in TOPIC_RX:
        if rx.search(text_norm):
            return name
    return "other"


def clean_text(s):
    if not isinstance(s, str):
        return ""
    s = BOILER_RX.sub(" ", s)
    s = PRICE_RX.sub(" ", s)
    s = DATELINE_RX.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def map_event_dates(dt, time_known, cal, cutoff_min, unknown_rule):
    """Vectorised version of the event-day rule.  Returns an array of event dates (NaT if
    the news is after the last calendar date)."""
    cal_v = cal.values.astype("datetime64[D]")
    days = dt.dt.normalize().values.astype("datetime64[D]")
    minutes = (dt.dt.hour * 60 + dt.dt.minute).to_numpy()
    after = minutes > cutoff_min
    if unknown_rule == "after_close":
        after = after | (~time_known.to_numpy(bool))
    left = np.searchsorted(cal_v, days, side="left")
    is_trading = (left < len(cal_v)) & (cal_v[np.minimum(left, len(cal_v) - 1)] == days)
    same_day = is_trading & ~after
    nxt = np.searchsorted(cal_v, days, side="right")  # first trading day strictly after
    idx = np.where(same_day, left, nxt)
    out = np.full(len(dt), np.datetime64("NaT", "ns"))
    ok = idx < len(cal_v)
    out[ok] = cal_v[idx[ok]].astype("datetime64[ns]")
    return pd.to_datetime(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="headlines_clean.csv")
    ap.add_argument("--calendar", default="trading_calendar.csv")
    ap.add_argument("--out", default="events.csv")
    ap.add_argument("--report", default="cleaning_report.txt")
    ap.add_argument("--cutoff", default="14:30", help="market close, Cairo time HH:MM")
    ap.add_argument("--unknown-time", choices=["after_close", "same_day"], default="after_close")
    ap.add_argument("--digest-min-tickers", type=int, default=5)
    a = ap.parse_args()

    rep = []

    def step(label, n):
        rep.append(f"{label:<70s}{n:>8d}")
        log.info("%s: %d", label, n)

    df = pd.read_csv(a.input, encoding="utf-8-sig")
    step("rows read", len(df))
    df["dt"] = pd.to_datetime(df["dt"], errors="coerce")
    df = df[df["dt"].notna()].copy()
    step("rows with a valid timestamp", len(df))
    if "time_known" not in df:
        df["time_known"] = True
    df["time_known"] = df["time_known"].astype(str).str.lower().isin(["true", "1", "1.0"])
    df["title"] = df["title"].fillna("").map(clean_text)
    df["lead"] = df["lead"].fillna("").map(clean_text)
    df = df[df["title"].str.len() > 0]
    step("rows with a non-empty title after boilerplate removal", len(df))

    df["day"] = df["dt"].dt.normalize()
    df["title_norm"] = df["title"].map(norm_ar)
    n0 = len(df)
    df = df.drop_duplicates(["ticker", "title_norm", "day"])
    step(f"after dropping same ticker+title+day duplicates (removed {n0 - len(df)})", len(df))
    if "article_id" not in df:
        df["article_id"] = df["url"].str.extract(r"/news/(\d+)")[0]
    df["article_id"] = df["article_id"].astype(str)
    n0 = len(df)
    df = df.drop_duplicates(["ticker", "article_id"])
    step(f"after dropping same ticker+article_id duplicates (removed {n0 - len(df)})", len(df))

    # how widely is each article / title spread over tickers?
    df["n_tickers_id"] = df.groupby("article_id")["ticker"].transform("nunique")
    df["n_tickers_title"] = df.groupby("title_norm")["ticker"].transform("nunique")
    df["n_tickers"] = df["n_tickers_id"]          # same article filed under several tickers
    mk = df["title_norm"].str.contains(MARKET_RX)
    # the same TITLE under many tickers (different article ids) also marks a digest
    wide = df[["n_tickers_id", "n_tickers_title"]].max(axis=1) >= a.digest_min_tickers
    df["market_digest"] = (wide | (mk & (df["n_tickers"] >= 2))).astype(int)
    df["is_company_news"] = 1 - df["market_digest"]
    step("rows flagged as market digest (kept, but not company news)", int(df["market_digest"].sum()))
    step("articles filed under 2+ tickers (kept, flagged n_tickers)", int((df["n_tickers"] >= 2).sum()))

    # text for the models = title + lead (lead skipped if it just repeats the title)
    def mk_text(t, l):
        if not l:
            return t
        if l.startswith(t[:40]) or t.startswith(l[:40]):  # lead just repeats the title
            return max(t, l, key=len)
        return f"{t}. {l}"
    df["text"] = [mk_text(t, l) for t, l in zip(df["title"], df["lead"])]
    df["text_id"] = df["text"].map(lambda s: hashlib.md5(s.encode("utf-8")).hexdigest()[:12])
    df["topic"] = (df["title_norm"] + " " + df["lead"].map(norm_ar)).map(topic_of)

    cal = load_calendar(a.calendar, log)
    cutoff_min = int(a.cutoff.split(":")[0]) * 60 + int(a.cutoff.split(":")[1])
    df["event_date"] = map_event_dates(df["dt"], df["time_known"], cal, cutoff_min, a.unknown_time)
    n0 = len(df)
    df = df[df["event_date"].notna()]
    step(f"rows with an event date inside the price calendar (dropped {n0 - len(df)})", len(df))
    df["shifted"] = (df["event_date"] != df["day"]).astype(int)
    step("rows whose event date differs from the publication date", int(df["shifted"].sum()))

    cols = ["ticker", "article_id", "text_id", "dt", "event_date", "time_known", "shifted", "topic",
            "n_tickers", "market_digest", "is_company_news", "title", "lead", "text", "url"]
    df = df[[c for c in cols if c in df.columns]].sort_values(["ticker", "dt"])
    df.to_csv(a.out, index=False, encoding="utf-8-sig")

    comp = df[df.is_company_news == 1]
    rep += ["", f"unique texts to score (company news): {comp['text_id'].nunique()}",
            f"ticker-days with company news (treated events): {comp.groupby(['ticker', 'event_date']).ngroups}",
            f"tickers: {df['ticker'].nunique()}", "", "company news per year:",
            comp["event_date"].dt.year.value_counts().sort_index().to_string(), "", "company news per topic:",
            comp["topic"].value_counts().to_string(), "",
            f"articles per ticker (company news): {comp.groupby('ticker').size().describe().round(1).to_dict()}",
            f"rule: cutoff {a.cutoff}, unknown time -> {a.unknown_time}, calendar days {len(cal)}"]
    Path(a.report).write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
