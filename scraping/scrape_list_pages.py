"""
Phase 1: collect article LINKS for every ticker by walking Mubasher's path pagination:
    /markets/EGX/stocks/{TICKER}/news      (page 1)
    /markets/EGX/stocks/{TICKER}/news/2    (page 2) ... until the list ends or goes before 2020.

Recent-items rerun (fixes cards for current-year items that show a date without a year):
    python scrape_list_pages.py --max-pages 3 --workers 2 --out mubasher_list_pages_recent.csv --progress list_progress_recent.json

Pilot first (recommended):
    python scrape_list_pages.py --tickers COMI --max-pages 60
Full run (resumable, safe to stop and restart):
    python scrape_list_pages.py

Output: mubasher_list_pages.csv  (ticker, page, title, url, card_text)  - appended after every page.
Progress: list_progress.json     (which tickers are finished).

Notes
- Every link on every page is saved, including sidebar links (most-read etc.). The cleaning step drops
  any (ticker, url) that shows up on 2+ pages, which removes sidebar noise without knowing the page layout.
- card_text is the text around each link (usually contains the date); phase 2 reads exact dates from articles.
- Untested against the live site: if the pilot shows odd counts, send me its output.
"""
import argparse, asyncio, csv, json, os, random, re
from playwright.async_api import async_playwright

BASE = "https://www.mubasher.info/markets/EGX/stocks/{t}/news"
OUT_CSV = "mubasher_list_pages.csv"
PROGRESS = "list_progress.json"
BLOCK = ("doubleclick", "googlesyndication", "criteo", "seedtag", "pubmatic", "rubicon", "clarity",
         "adkernel", "4dex", "googletagmanager", "google-analytics", "contentsquare", "media.net",
         "impactify", "sparteo", "adtrafficquality", "fundingchoices", "ideanetwork", "eskimi")

JS = r"""() => {
  const out = [], seen = new Set();
  document.querySelectorAll('a[href*="/news/"]').forEach(a => {
    if (!/\/news\/\d+/.test(a.href)) return;
    const title = (a.innerText || '').trim();
    if (title.length < 12 || seen.has(a.href)) return;
    seen.add(a.href);
    let node = a, card = '';
    for (let i = 0; i < 5 && node.parentElement; i++) {
      node = node.parentElement;
      const t = (node.innerText || '').trim();
      if (/\d{1,2}:\d{2}\s*[صم]|20\d\d|منذ|ساعة|دقيقة/.test(t) && t.length < 900) { card = t.replace(/\s+/g, ' ').slice(0, 600); break; }
    }
    out.push({title: title, url: a.href, card: card});
  });
  return out;
}"""


def load_tickers(args):
    if args.tickers:
        return [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    import pandas as pd
    return sorted(pd.read_csv("mubasher_egx100_master.csv")["ticker"].dropna().unique())


def years_in(text):
    return [int(y) for y in re.findall(r"\b(20[12]\d)\b", text)]


async def goto_with_retry(page, url, tries=3):
    for k in range(tries):
        try:
            resp = await page.goto(url, wait_until="domcontentloaded", timeout=45000)
            if resp and resp.status in (403, 429):
                print(f"   blocked/limited ({resp.status}) - sleeping 45s")
                await asyncio.sleep(45)
                continue
            await page.wait_for_timeout(1200)
            return True
        except Exception as e:
            print(f"   load error ({str(e)[:60]}) retry {k + 1}")
            await asyncio.sleep(5 * (k + 1))
    return False


async def scrape_ticker(ctx, ticker, args, writer, fh, progress, sem):
    async with sem:
        page = await ctx.new_page()
        seen, no_new, p_no, rows, oldest, ok = set(), 0, 1, 0, None, True
        while p_no <= args.max_pages:
            url = BASE.format(t=ticker) + ("" if p_no == 1 else f"/{p_no}")
            if not await goto_with_retry(page, url):
                ok = False
                break
            items = await page.evaluate(JS)
            new = [i for i in items if i["url"] not in seen]
            for i in items:
                writer.writerow([ticker, p_no, i["title"], i["url"], i["card"]])
                seen.add(i["url"])
            fh.flush()
            rows += len(items)
            ys = [y for i in new for y in years_in(i["card"])]
            if ys:
                oldest = min(ys) if oldest is None else min(oldest, min(ys))
            if p_no <= 3 or p_no % 10 == 0:
                print(f"{ticker} p{p_no}: {len(items)} links, {len(new)} new, years {min(ys) if ys else '-'}-{max(ys) if ys else '-'}")
            no_new = no_new + 1 if not new else 0
            if no_new >= 2:
                break
            if ys and max(ys) < args.min_year:
                break
            p_no += 1
            await asyncio.sleep(random.uniform(0.5, 1.2))
        await page.close()
        progress[ticker] = {"done": ok, "pages": p_no, "rows": rows, "oldest_year": oldest}
        json.dump(progress, open(PROGRESS, "w"), indent=1)
        print(f"== {ticker}: {'done' if ok else 'FAILED'} pages={p_no} rows={rows} oldest_year={oldest}")


async def main():
    global OUT_CSV, PROGRESS
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_CSV, help="output csv (use a different name for a separate run)")
    ap.add_argument("--progress", default=PROGRESS, help="progress file (use a different name for a separate run)")
    ap.add_argument("--tickers", default="")
    ap.add_argument("--max-pages", type=int, default=300)
    ap.add_argument("--min-year", type=int, default=2020)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--show", action="store_true", help="show the browser window")
    args = ap.parse_args()
    OUT_CSV, PROGRESS = args.out, args.progress

    tickers = load_tickers(args)
    progress = json.load(open(PROGRESS)) if os.path.exists(PROGRESS) else {}
    todo = [t for t in tickers if not progress.get(t, {}).get("done")]
    print(f"{len(todo)} tickers to do ({len(tickers) - len(todo)} already done)")

    new_file = not os.path.exists(OUT_CSV)
    fh = open(OUT_CSV, "a", newline="", encoding="utf-8")
    writer = csv.writer(fh)
    if new_file:
        writer.writerow(["ticker", "page", "title", "url", "card_text"])

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=not args.show)
        ctx = await browser.new_context()
        await ctx.route("**/*", lambda r: r.abort() if (
            any(d in r.request.url for d in BLOCK) or r.request.resource_type in ("image", "media", "font"))
            else r.continue_())
        sem = asyncio.Semaphore(args.workers)
        await asyncio.gather(*[scrape_ticker(ctx, t, args, writer, fh, progress, sem) for t in todo])
        await browser.close()
    fh.close()
    print("\nFinished. Next: run the cleaning step on", OUT_CSV)


if __name__ == "__main__":
    asyncio.run(main())
