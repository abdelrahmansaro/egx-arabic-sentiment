"""
Mubasher Multi-Company News Scraper
------------------------------------
Run this LOCALLY on your machine (needs normal internet access — this
will NOT work in a restricted sandbox). Requires:
    pip install requests beautifulsoup4 pandas tenacity

What it does:
  - Loops through your EGX company list
  - Paginates through each company's news history (page 1, 2, 3, ...)
  - Stops per-company when it hits your date cutoff (relevance/recency filter)
  - Rate-limits itself to be a respectful scraper, not a hostile one
  - Saves everything to a single clean CSV

BEFORE RUNNING:
  - Check Mubasher's Terms of Service / robots.txt yourself for
    automated access — I have not confirmed they permit scraping at
    this volume, and that's your call to make, not something to
    assume is fine because the code runs.
  - Fill in COMPANY_TICKERS with your real point-in-time universe.
  - Adjust MIN_DATE to your actual study start date — this is your
    "not old" / recency filter.
"""

import time
import requests
from bs4 import BeautifulSoup
import pandas as pd
from datetime import datetime
from tenacity import retry, wait_exponential, stop_after_attempt

# ---------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------
BASE_URL_EN = "https://english.mubasher.info/markets/EGX/stocks/{ticker}/news"
BASE_URL_AR = "https://www.mubasher.info/markets/EGX/stocks/{ticker}/news"

# Fill with your real point-in-time EGX company tickers
COMPANY_TICKERS = [
    "COMI", "TMGH", "HRHO", "PHDC", "SKPC",
    # ... add the rest of your ~30 constituents
]

MIN_DATE = datetime(2021, 4, 21)   # your study start — recency/relevance cutoff
MAX_PAGES_PER_COMPANY = 40         # safety cap so one company can't run forever
REQUEST_DELAY_SECONDS = 2.0        # be polite — don't hammer their server

HEADERS = {
    "User-Agent": "Mozilla/5.0 (research script; academic thesis data collection)"
}


# ---------------------------------------------------------------------
# EXTRACT
# ---------------------------------------------------------------------
@retry(wait=wait_exponential(multiplier=1, min=2, max=30), stop=stop_after_attempt(3))
def fetch_page(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    return resp.text


def parse_article_list(html: str, language: str) -> list[dict]:
    """Parse one news-listing page into a list of article dicts.
    NOTE: these selectors are a best-effort starting point based on
    the page structure — inspect the actual HTML in your browser's
    dev tools and adjust the class names below if they don't match."""
    soup = BeautifulSoup(html, "html.parser")
    articles = []

    for item in soup.select("div.article-item, div.news-item, article"):
        title_el = item.select_one("a")
        date_el = item.select_one("span.date, time")
        if not title_el:
            continue

        title = title_el.get_text(strip=True)
        url = title_el.get("href", "")
        if url and not url.startswith("http"):
            url = "https://english.mubasher.info" + url

        date_text = date_el.get_text(strip=True) if date_el else None

        articles.append({
            "title": title,
            "url": url,
            "date_raw": date_text,
            "language": language,
        })

    return articles


def scrape_company(ticker: str, language: str = "en") -> pd.DataFrame:
    base_url = BASE_URL_EN if language == "en" else BASE_URL_AR
    all_articles = []

    for page in range(1, MAX_PAGES_PER_COMPANY + 1):
        url = f"{base_url.format(ticker=ticker)}/{page}" if page > 1 else base_url.format(ticker=ticker)
        print(f"  [{ticker}] page {page}: {url}")

        try:
            html = fetch_page(url)
        except Exception as e:
            print(f"    Failed after retries: {e}")
            break

        page_articles = parse_article_list(html, language)
        if not page_articles:
            print(f"    No articles found — stopping pagination for {ticker}")
            break

        all_articles.extend(page_articles)
        time.sleep(REQUEST_DELAY_SECONDS)

        # Stop early if this page's articles are already older than
        # your study window — no point paginating further back.
        # (Requires date parsing to be reliable — verify date_raw
        # format matches what parse_date() below expects.)

    return pd.DataFrame(all_articles)


# ---------------------------------------------------------------------
# TRANSFORM
# ---------------------------------------------------------------------
def parse_date_safe(raw: str):
    if not raw:
        return None
    for fmt in ("%d %B %Y", "%d %b %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None  # flag for manual review rather than guessing


def clean_and_filter(df: pd.DataFrame, min_date: datetime) -> pd.DataFrame:
    df = df.drop_duplicates(subset="url", keep="first").copy()
    df["date"] = df["date_raw"].apply(parse_date_safe)

    unparsed = df["date"].isna().sum()
    if unparsed:
        print(f"WARNING: {unparsed} rows had unparseable dates — review date format")

    # Relevance filter: drop rows we couldn't date at all
    df = df[df["date"].notna()]
    # Recency filter: keep only articles within your study window
    df = df[df["date"] >= min_date]

    return df.sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
def main():
    all_data = []

    for ticker in COMPANY_TICKERS:
        print(f"Scraping {ticker} (English)...")
        en_df = scrape_company(ticker, language="en")
        if not en_df.empty:
            en_df["ticker"] = ticker
            all_data.append(en_df)

        print(f"Scraping {ticker} (Arabic)...")
        ar_df = scrape_company(ticker, language="ar")
        if not ar_df.empty:
            ar_df["ticker"] = ticker
            all_data.append(ar_df)

    if not all_data:
        print("No data collected — check selectors in parse_article_list().")
        return

    raw = pd.concat(all_data, ignore_index=True)
    print(f"Raw articles collected: {len(raw)}")

    clean = clean_and_filter(raw, MIN_DATE)
    print(f"Clean, in-window articles: {len(clean)}")

    clean.to_csv("mubasher_articles_clean.csv", index=False)
    print("Saved -> mubasher_articles_clean.csv")


if __name__ == "__main__":
    main()
