"""
Multi-Source EGX News Scraper — Mubasher + Amwal Al Ghad
-----------------------------------------------------------
Run LOCALLY (needs normal internet access).
Requires: pip install requests beautifulsoup4 pandas tenacity

Both sources are free to browse — no cost, no login required.
This script treats them as two independent, parallel pipelines
that share the same cleaning/output logic, so adding a third
source later (e.g. Al Mal News) means writing one more `scrape_*`
function, not restructuring anything.
"""

import time
import requests
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime
from tenacity import retry, wait_exponential, stop_after_attempt

HEADERS = {"User-Agent": "Mozilla/5.0 (research script; academic thesis data collection)"}
REQUEST_DELAY_SECONDS = 2.0
MAX_PAGES_PER_COMPANY = 40
MIN_DATE = datetime(2021, 4, 21)  # study start — adjust to your real window

# Fill with your full point-in-time EGX ticker list
COMPANY_TICKERS = ["COMI", "TMGH", "HRHO", "PHDC", "SKPC"]


@retry(wait=wait_exponential(multiplier=1, min=2, max=30), stop=stop_after_attempt(3))
def fetch_page(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    return resp.text


# ---------------------------------------------------------------------
# SOURCE 1: Mubasher
# ---------------------------------------------------------------------
def scrape_mubasher(ticker: str, language: str = "en") -> pd.DataFrame:
    base = (
        f"https://english.mubasher.info/markets/EGX/stocks/{ticker}/news"
        if language == "en"
        else f"https://www.mubasher.info/markets/EGX/stocks/{ticker}/news"
    )
    articles = []

    for page in range(1, MAX_PAGES_PER_COMPANY + 1):
        url = f"{base}/{page}" if page > 1 else base
        print(f"  [Mubasher/{ticker}] page {page}")
        try:
            html = fetch_page(url)
        except Exception as e:
            print(f"    failed: {e}")
            break

        soup = BeautifulSoup(html, "html.parser")
        # NOTE: verify these selectors against the real page in your browser
        items = soup.select("div.article-item, div.news-item, article")
        if not items:
            break

        for item in items:
            title_el = item.select_one("a")
            date_el = item.select_one("span.date, time")
            if not title_el:
                continue
            url_val = title_el.get("href", "")
            if url_val and not url_val.startswith("http"):
                url_val = "https://english.mubasher.info" + url_val
            articles.append({
                "title": title_el.get_text(strip=True),
                "url": url_val,
                "date_raw": date_el.get_text(strip=True) if date_el else None,
                "source": "mubasher",
                "language": language,
                "ticker": ticker,
            })

        time.sleep(REQUEST_DELAY_SECONDS)

    return pd.DataFrame(articles)


# ---------------------------------------------------------------------
# SOURCE 2: Amwal Al Ghad
# ---------------------------------------------------------------------
def scrape_amwal(ticker_or_keyword: str, language: str = "en") -> pd.DataFrame:
    """Amwal Al Ghad doesn't have per-ticker pages the way Mubasher does —
    it's organized by tag/category. This searches by company name/keyword
    instead. Verify the real search URL structure in your browser first;
    the pattern below is a reasonable starting guess, not confirmed."""
    base = "https://en.amwalalghad.com" if language == "en" else "https://www.amwalalghad.com"
    search_url = f"{base}/?s={ticker_or_keyword}"
    articles = []

    print(f"  [Amwal/{ticker_or_keyword}] searching")
    try:
        html = fetch_page(search_url)
    except Exception as e:
        print(f"    failed: {e}")
        return pd.DataFrame(articles)

    soup = BeautifulSoup(html, "html.parser")
    # NOTE: verify these selectors against the real page — WordPress sites
    # (which this appears to be) usually use article/h2 structures.
    items = soup.select("article, div.post")
    for item in items:
        title_el = item.select_one("h2 a, h3 a, a")
        date_el = item.select_one("time, span.date")
        if not title_el:
            continue
        articles.append({
            "title": title_el.get_text(strip=True),
            "url": title_el.get("href", ""),
            "date_raw": date_el.get_text(strip=True) if date_el else None,
            "source": "amwal_al_ghad",
            "language": language,
            "ticker": ticker_or_keyword,
        })

    time.sleep(REQUEST_DELAY_SECONDS)
    return pd.DataFrame(articles)


# ---------------------------------------------------------------------
# CLEAN + COMBINE
# ---------------------------------------------------------------------
def parse_date_safe(raw):
    if not raw:
        return None
    for fmt in ("%d %B %Y", "%d %b %Y", "%Y-%m-%d", "%B %d, %Y"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


def clean_and_filter(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(subset="url", keep="first").copy()
    df["date"] = df["date_raw"].apply(parse_date_safe)
    unparsed = df["date"].isna().sum()
    if unparsed:
        print(f"WARNING: {unparsed} rows had unparseable dates")
    df = df[df["date"].notna()]
    df = df[df["date"] >= MIN_DATE]
    return df.sort_values("date").reset_index(drop=True)


def main():
    all_data = []

    for ticker in COMPANY_TICKERS:
        for lang in ["en", "ar"]:
            df = scrape_mubasher(ticker, language=lang)
            if not df.empty:
                all_data.append(df)

        df = scrape_amwal(ticker, language="en")
        if not df.empty:
            all_data.append(df)

    if not all_data:
        print("No data collected — check selectors for both sources.")
        return

    raw = pd.concat(all_data, ignore_index=True)
    print(f"Raw articles (combined, both sources): {len(raw)}")

    clean = clean_and_filter(raw)
    print(f"Clean, in-window articles: {len(clean)}")
    print(clean["source"].value_counts())

    clean.to_csv("egx_news_multisource_clean.csv", index=False)
    print("Saved -> egx_news_multisource_clean.csv")


if __name__ == "__main__":
    main()
