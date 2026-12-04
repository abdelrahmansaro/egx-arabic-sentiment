"""
Build the headline dataset from the list pages (no article pages, no login needed).

    python build_headline_dataset.py

Input : mubasher_list_pages.csv (+ mubasher_list_pages_recent.csv if present)
Output: headlines_clean.csv, headline_summary.txt
"""
import re
from datetime import datetime
import pandas as pd

TODAY = datetime(2026, 10, 13)
MIN_DATE = datetime(2020, 1, 1)
MONTHS = {"يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "ابريل": 4, "مايو": 5, "يونيو": 6, "يوليو": 7,
          "أغسطس": 8, "اغسطس": 8, "سبتمبر": 9, "أكتوبر": 10, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12}
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
DATE_RE = re.compile(r"(\d{1,2})\s+(" + "|".join(MONTHS) + r")(?:\s+(\d{4}))?\s+(\d{1,2}):(\d{2})\s*([صم])")
DATELINE_RE = re.compile(r"^\s*(?:القاهرة\s*[-–ـ]\s*مباشر\s*[:：]?|مباشر\s*[-–]\s*[^:]{1,40}:)\s*")


def norm(s):
    return re.sub(r"\s+", " ", str(s).translate(AR_DIGITS)).strip()


def parse_row(title, card):
    """Return (datetime, lead) or (None, reason)."""
    if not isinstance(card, str) or not card.strip():
        return None, "no_card_text"
    t, c = norm(title), norm(card)
    key = t[:35]
    idx = c.find(key)
    if idx < 0:
        return None, "title_not_in_card"
    prefix = c[:idx]
    ms = list(DATE_RE.finditer(prefix))
    if not ms:
        return None, "no_date_before_title"
    m = ms[-1]
    if idx - m.end() > 25:
        return None, "date_not_adjacent_to_title"
    d, mon, y, hh, mm, ap = m.groups()
    h = int(hh)
    if ap == "م" and h < 12:
        h += 12
    if ap == "ص" and h == 12:
        h = 0
    month = MONTHS[mon]
    if y:
        year = int(y)
    else:
        year = TODAY.year
        try:
            if datetime(year, month, int(d)) > TODAY:
                year -= 1
        except ValueError:
            return None, "bad_date"
    try:
        dt = datetime(year, month, int(d), h, int(mm))
    except ValueError:
        return None, "bad_date"
    lead = c[idx + len(t):]
    nxt = DATE_RE.search(lead)
    if nxt:
        lead = lead[: nxt.start()]
    lead = DATELINE_RE.sub("", lead).strip(" …")
    return dt, lead


UTC_RE = re.compile(r"^[A-Z][a-z]{2} [A-Z][a-z]{2} \d{1,2} \d{2}:\d{2}:\d{2} UTC \d{4}$")


def body_lead(b, n=250):
    if not isinstance(b, str):
        return ""
    return DATELINE_RE.sub("", norm(b)).strip()[:n]


ARDATE_RE = re.compile(r"(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})(?:\D{0,6}(\d{1,2}):(\d{2})\s*([صم]))?")


def to_dt(d):
    """Parse a publication date string. Returns (datetime, time_of_day_known) or None."""
    if not isinstance(d, str):
        return None
    d = d.strip()
    if UTC_RE.match(d):
        t = pd.to_datetime(d, format="%a %b %d %H:%M:%S UTC %Y", errors="coerce")
        if pd.notna(t):
            return t.tz_localize("UTC").tz_convert("Africa/Cairo").tz_localize(None).to_pydatetime(), True
        return None
    m = ARDATE_RE.search(norm(d))
    if not m:
        return None
    day, mon, y, hh, mm, ap = m.groups()
    try:
        if hh:
            h = int(hh)
            if ap == "م" and h < 12:
                h += 12
            if ap == "ص" and h == 12:
                h = 0
            return datetime(int(y), MONTHS[mon], int(day), h, int(mm)), True
        return datetime(int(y), MONTHS[mon], int(day), 12, 0), False
    except ValueError:
        return None


def fallback_dates():
    """Dates for recent articles whose list card had no year, taken from the full-text files.
    Accepts Arabic dates and UTC time-tag dates. A date equal to the scrape day is NOT accepted.
    Date-only rows get time 12:00 and time_known = False."""
    import os
    out = {}
    if os.path.exists("egx_news_thesis_final.csv"):
        ft = pd.read_csv("egx_news_thesis_final.csv")
        if {"url", "publish_date"} <= set(ft.columns):
            bodies = ft["article_body"] if "article_body" in ft.columns else [None] * len(ft)
            for u, d, bd in zip(ft["url"], ft["publish_date"], bodies):
                r = to_dt(d)
                if r:
                    out[u] = (r[0], body_lead(bd), r[1])
    if os.path.exists("mubasher_articles_full.csv"):
        af = pd.read_csv("mubasher_articles_full.csv")
        af = af[af["status"] == "ok"]
        for u, d, bd in zip(af["url"], af["publish_iso"], af["body"]):
            t = pd.to_datetime(d, errors="coerce")
            if pd.notna(t):
                out[u] = (t.to_pydatetime(), body_lead(bd), True)
    return out


if __name__ == "__main__":
    import os
    parts, log = [], {}
    for fn in ("mubasher_list_pages.csv", "mubasher_list_pages_recent.csv"):
        if not os.path.exists(fn):
            continue
        part = pd.read_csv(fn)
        log[f"raw rows in {fn}"] = len(part)
        npages = part.groupby(["ticker", "url"])["page"].nunique().rename("n_pages")
        part = part.merge(npages, on=["ticker", "url"])
        log[f"dropped sidebar in {fn}"] = int((part["n_pages"] >= 2).sum())
        parts.append(part[part["n_pages"] < 2].drop(columns="n_pages"))
    df = pd.concat(parts, ignore_index=True)
    df["_has_card"] = df["card_text"].notna() & (df["card_text"].astype(str).str.len() > 0)
    df = df.sort_values("_has_card", ascending=False, kind="stable").drop_duplicates(["ticker", "url"]).drop(columns="_has_card")

    parsed = [parse_row(t, c) for t, c in zip(df["title"], df["card_text"])]
    df["dt"] = [p[0] if isinstance(p[0], datetime) else pd.NaT for p in parsed]
    df["lead"] = [p[1] if isinstance(p[0], datetime) else "" for p in parsed]
    df["reject"] = [p[1] if not isinstance(p[0], datetime) else "" for p in parsed]
    df["time_known"] = True
    fb, recovered = fallback_dates(), 0
    for i in df.index[df["dt"].isna()]:
        hit = fb.get(df.at[i, "url"])
        if hit:
            df.at[i, "dt"], df.at[i, "lead"], df.at[i, "reject"], df.at[i, "time_known"] = hit[0], hit[1], "", hit[2]
            recovered += 1
    log["recovered dates from the full-text files"] = recovered
    log["  of which date only (no time of day)"] = int((~df["time_known"].astype(bool)).sum())
    for k, v in df["reject"].value_counts().items():
        if k:
            log[f"dropped: {k}"] = int(v)
    df = df[df["dt"].notna()].copy()

    before = len(df)
    df = df[(df["dt"] >= MIN_DATE) & (df["dt"] <= TODAY)]
    log["dropped: outside 2020-01-01 .. today"] = before - len(df)

    df["day"] = df["dt"].dt.date
    df["title_norm"] = df["title"].map(norm)
    before = len(df)
    df = df.drop_duplicates(["ticker", "title_norm", "day"])
    log["dropped: same ticker+title+day"] = before - len(df)

    df["article_id"] = df["url"].str.extract(r"/news/(\d+)")[0]
    df["has_fulltext"] = False
    try:
        ft = pd.read_csv("egx_news_thesis_final.csv")
        good = set(ft.loc[ft["article_body"].fillna("").str.len() > 200, "url"])
        df["has_fulltext"] = df["url"].isin(good)
    except Exception:
        pass

    out = df[["ticker", "article_id", "dt", "time_known", "title", "lead", "has_fulltext", "url"]].sort_values(["ticker", "dt"])
    out.to_csv("headlines_clean.csv", index=False, encoding="utf-8-sig")

    lines = [f"{k}: {v}" for k, v in log.items()]
    lines += ["", f"KEPT rows: {len(out)} | unique articles: {out['url'].nunique()} | tickers: {out['ticker'].nunique()}",
              f"with full text available: {int(out['has_fulltext'].sum())}", "", "Per year:",
              out["dt"].dt.year.value_counts().sort_index().to_string(), "",
              "Per ticker (describe):", out.groupby("ticker").size().describe().round(1).to_string(), "",
              "Tickers with fewer than 40 headlines:", ", ".join(sorted(out.groupby("ticker").size()[lambda s: s < 40].index)),
              "", "Median lead length (characters): " + str(int(out["lead"].str.len().median()))]
    open("headline_summary.txt", "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))
