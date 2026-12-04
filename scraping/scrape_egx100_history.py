import asyncio
import random
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

TICKER_SOURCE = "mubasher_egx100_master.csv"
OUT_CSV = "mubasher_egx100_history.csv"
PROGRESS_FILE = "scrape_progress.txt"
RAW_JSON_DIR = Path("raw_json")
BASE = "https://www.mubasher.info/markets/EGX/stocks/{t}/news"

MIN_DATE = datetime(2020, 1, 1)
MAX_SCROLLS_PER_TICKER = 600
STAGNANT_LIMIT = 12
PAUSE_MS = 900

ID_RX = re.compile(r"/news/(\d{5,})")
AR_MONTHS = {"يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "ابريل": 4, "مايو": 5,
             "يونيو": 6, "يوليو": 7, "أغسطس": 8, "اغسطس": 8, "سبتمبر": 9,
             "أكتوبر": 10, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12}
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

JS_EXTRACT = """() => Array.from(document.querySelectorAll('a[href*="/news/"]')).map(a => {
    let c = a;
    for (let k = 0; k < 3 && c.parentElement; k++) c = c.parentElement;
    return {href: a.href, title: (a.innerText || '').trim(),
            card: (c.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 400)};
})"""


def parse_ar_date(text, today=None):
    today = today or datetime.now()
    t = str(text).translate(AR_DIGITS)

    def month_of(word):
        if word in AR_MONTHS:
            return AR_MONTHS[word]
        try:
            return datetime.strptime(word[:3], "%b").month
        except ValueError:
            return None

    m = re.search(r"(\d{1,2})\s+([^\W\d_]+)\s+(\d{4})", t)
    if m and month_of(m.group(2)):
        try:
            return datetime(int(m.group(3)), month_of(m.group(2)), int(m.group(1)))
        except ValueError:
            return None
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", t)
    if m:
        return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    for m in re.finditer(r"(\d{1,2})\s+([^\W\d_]+)", t):
        mon = month_of(m.group(2))
        if mon:
            try:
                d = datetime(today.year, mon, int(m.group(1)))
            except ValueError:
                continue
            return d if d <= today else datetime(today.year - 1, mon, int(m.group(1)))
    return None


def rows_from_dom(items, ticker):
    rows = []
    for it in items:
        m = ID_RX.search(it.get("href", ""))
        title = (it.get("title") or "").strip()
        if not m or len(title) < 15:
            continue
        card = it.get("card", "")
        d = parse_ar_date(card)
        rows.append({"ticker": ticker, "article_id": int(m.group(1)), "title": title,
                     "url": it["href"], "card_text": card,
                     "date_guess": d.strftime("%Y-%m-%d") if d else ""})
    return rows


async def scrape_ticker(context, ticker):
    page = await context.new_page()
    RAW_JSON_DIR.mkdir(exist_ok=True)
    saved = {"n": 0}

    async def on_response(resp):
        try:
            if "json" in resp.headers.get("content-type", "") and "news" in resp.url.lower() \
                    and saved["n"] < 40:
                saved["n"] += 1
                (RAW_JSON_DIR / f"{ticker}_{saved['n']:02d}.json").write_text(
                    f"URL: {resp.url}\n" + (await resp.text())[:200000], encoding="utf-8")
        except Exception:
            pass

    page.on("response", on_response)
    found = {}
    try:
        resp = await page.goto(BASE.format(t=ticker), wait_until="domcontentloaded", timeout=40000)
        if resp is not None and resp.status >= 400:
            print(f"  [!] {ticker}: HTTP {resp.status} - skipping (blocked or bad ticker)")
            return []
        await page.wait_for_timeout(2500)

        stagnant = 0
        for i in range(1, MAX_SCROLLS_PER_TICKER + 1):
            new = 0
            for row in rows_from_dom(await page.evaluate(JS_EXTRACT), ticker):
                if row["article_id"] not in found:
                    found[row["article_id"]] = row
                    new += 1
            stagnant = 0 if new else stagnant + 1

            dated = [r["date_guess"] for r in found.values() if r["date_guess"]]
            if dated and datetime.strptime(min(dated), "%Y-%m-%d") < MIN_DATE:
                print(f"  {ticker}: reached before {MIN_DATE.date()} - done")
                break
            if stagnant >= STAGNANT_LIMIT:
                print(f"  {ticker}: no new articles for {STAGNANT_LIMIT} scrolls - done")
                break

            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            await page.wait_for_timeout(PAUSE_MS + random.randint(0, 400))
            try:
                btn = page.locator("button:has-text('المزيد'), a:has-text('المزيد')")
                if await btn.count() and await btn.first.is_visible():
                    await btn.first.click()
                    await page.wait_for_timeout(800)
            except Exception:
                pass
            if i % 25 == 0:
                print(f"  {ticker}: scroll {i}, {len(found)} articles so far")
    except Exception as e:
        print(f"  [!] {ticker}: {e}")
    finally:
        await page.close()
    return list(found.values())


async def main(only=None):
    from playwright.async_api import async_playwright

    tickers = sorted(pd.read_csv(TICKER_SOURCE)["ticker"].dropna().unique())
    if only:
        tickers = [t for t in tickers if t in only]
    done = set(Path(PROGRESS_FILE).read_text().split()) if Path(PROGRESS_FILE).exists() else set()
    todo = [t for t in tickers if t not in done] if not only else tickers
    print(f"{len(todo)} tickers to scrape ({len(done)} already done)")

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
        for n, t in enumerate(todo, 1):
            print(f"[{n}/{len(todo)}] {t}")
            rows = await scrape_ticker(context, t)
            if rows:
                df = pd.DataFrame(rows)
                df.to_csv(OUT_CSV, mode="a", index=False, encoding="utf-8-sig",
                          header=not Path(OUT_CSV).exists())
                dated = df["date_guess"].replace("", pd.NA).dropna()
                print(f"  -> {len(df)} articles | dated: {len(dated)} | "
                      f"oldest: {dated.min() if len(dated) else 'n/a'}")
            if not only:
                with open(PROGRESS_FILE, "a") as f:
                    f.write(t + "\n")
            await asyncio.sleep(random.uniform(3, 6))
        await browser.close()

    if Path(OUT_CSV).exists():
        all_df = pd.read_csv(OUT_CSV).drop_duplicates(subset=["ticker", "article_id"])
        all_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        print(f"\nTotal rows: {len(all_df):,} | unique articles: {all_df['article_id'].nunique():,}")


if __name__ == "__main__":
    asyncio.run(main(only=set(sys.argv[1:]) or None))
