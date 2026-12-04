"""
Clean mubasher_list_pages.csv and report coverage.

    python clean_links.py

Steps
1. Drop sidebar links: any (ticker, url) seen on 2 or more different pages of that ticker.
2. Drop exact duplicates, keep one row per (ticker, url).
3. Guess the year from the card text (relative times like "منذ 3 ساعات" count as the current year).
4. Save mubasher_links_clean.csv and coverage_ticker_year.csv, and print totals.

The year here is only a rough guide for coverage. Exact dates come from the articles in phase 2.
"""
import re
import pandas as pd

CURRENT_YEAR = 2026

df = pd.read_csv("mubasher_list_pages.csv")
n_raw = len(df)

pages_per = df.groupby(["ticker", "url"])["page"].nunique().rename("n_pages")
df = df.merge(pages_per, on=["ticker", "url"])
df = df[df["n_pages"] < 2].drop(columns="n_pages")
df = df.drop_duplicates(subset=["ticker", "url"]).copy()


def guess_year(t):
    t = str(t)
    m = re.search(r"\b(20[12]\d)\b", t)
    if m:
        return int(m.group(1))
    if re.search(r"منذ|ساعة|دقيقة", t):
        return CURRENT_YEAR
    return None


df["year_guess"] = df["card_text"].map(guess_year)
df["article_id"] = df["url"].str.extract(r"/news/(\d+)")[0]
df.to_csv("mubasher_links_clean.csv", index=False)

cov = df.pivot_table(index="ticker", columns="year_guess", values="url", aggfunc="count", fill_value=0)
cov["total"] = cov.sum(axis=1)
cov.to_csv("coverage_ticker_year.csv")

print(f"raw rows {n_raw} -> clean unique (ticker, article) rows {len(df)}")
print(f"unique article URLs: {df['url'].nunique()}")
print("rows with no year guess:", int(df['year_guess'].isna().sum()))
print("\nArticles per year (all tickers):")
print(df["year_guess"].value_counts().sort_index().to_string())
print("\nArticles per ticker: ", cov["total"].describe().round(1).to_dict())
print("Tickers with fewer than 30 articles:", int((cov["total"] < 30).sum()))
