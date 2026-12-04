"""
Phase 2: fetch exact publish date + body text for every unique article URL.

Input : mubasher_links_clean.csv   (from clean_links.py)
Output: mubasher_articles_full.csv (url, title, publish_iso, publish_raw, body, method, body_len, tickers_mentioned, status)

1) TEST FIRST on 12 random articles (prints what it found, writes nothing):
       python fetch_articles.py --test
2) Full run (resumable, appends after every article; stop and restart any time):
       python fetch_articles.py
   Options: --workers 4  --min-year-guess 2020  --limit 500

How the body is found (the DOM was not visible to me, so it tries three ways and records which worked):
  jsonld  - NewsArticle JSON-LD block (best case, gives exact date and full text)
  anchor  - the smallest block containing the start of the og:description, widened by a few levels
  longest - the longest text block in article/main/content containers
The test output shows the method per article. If bodies look wrong (menus, related links, cut off), send me
the test output and one article URL and I will fix the selector.
"""
import argparse, asyncio, csv, os, random, re
import pandas as pd
from playwright.async_api import async_playwright

IN_CSV = "mubasher_links_clean.csv"
OUT_CSV = "mubasher_articles_full.csv"
BLOCK = ("doubleclick", "googlesyndication", "criteo", "seedtag", "pubmatic", "rubicon", "clarity",
         "adkernel", "4dex", "googletagmanager", "google-analytics", "contentsquare", "media.net",
         "impactify", "sparteo", "adtrafficquality", "fundingchoices", "ideanetwork", "eskimi")

MONTHS = {"يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "ابريل": 4, "مايو": 5, "يونيو": 6, "يوليو": 7,
          "أغسطس": 8, "اغسطس": 8, "سبتمبر": 9, "أكتوبر": 10, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12}
DATE_RE = re.compile(r"(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(20\d\d)(?:\s+(\d{1,2}):(\d{2})\s*([صم]))?")
LOGIN_RE = re.compile(r"\s*تحتاج إلى تسجيل الدخول.*$", re.S)

JS = r"""() => {
  const out = {method: '', title: '', iso: '', body: '', head: ''};
  const h1 = document.querySelector('h1'); out.title = h1 ? h1.innerText.trim() : '';
  for (const s of document.querySelectorAll('script[type="application/ld+json"]')) {
    try {
      const j = JSON.parse(s.textContent);
      const arr = Array.isArray(j) ? j : (j['@graph'] || [j]);
      for (const o of arr) {
        if (o && /Article/.test(JSON.stringify(o['@type'] || ''))) {
          if (o.datePublished) out.iso = o.datePublished;
          if (o.articleBody && o.articleBody.length > 100) { out.body = o.articleBody; out.method = 'jsonld'; }
        }
      }
    } catch (e) {}
  }
  const meta = document.querySelector('meta[property="article:published_time"]');
  if (!out.iso && meta) out.iso = meta.content;
  const tm = document.querySelector('time[datetime]');
  if (!out.iso && tm) out.iso = tm.getAttribute('datetime');
  const og = document.querySelector('meta[property="og:description"]');
  const snippet = og ? (og.content || '').trim().slice(0, 40) : '';
  if (!out.body && snippet.length > 15) {
    let best = null;
    document.querySelectorAll('p, div, span').forEach(el => {
      const tx = el.innerText || '';
      if (tx.includes(snippet) && tx.length > 100 && (!best || tx.length < best.innerText.length)) best = el;
    });
    if (best) {
      for (let i = 0; i < 3; i++) {
        const p = best.parentElement;
        if (p && p.innerText.length < 8000 && p.querySelectorAll('a').length < 12) best = p; else break;
      }
      out.body = best.innerText; out.method = 'anchor';
    }
  }
  if (!out.body) {
    let best = null;
    document.querySelectorAll('article, main, [class*=content], [class*=details], [class*=article]').forEach(el => {
      const L = (el.innerText || '').length;
      if (L < 15000 && (!best || L > best.innerText.length)) best = el;
    });
    if (best) { out.body = best.innerText; out.method = 'longest'; }
  }
  out.head = (document.body.innerText || '').slice(0, 2500);
  return out;
}"""


def parse_ar_date(text):
    m = DATE_RE.search(text or "")
    if not m:
        return "", ""
    d, mon, y, hh, mm, ap = m.groups()
    h = int(hh) if hh else 0
    if ap == "م" and h < 12:
        h += 12
    if ap == "ص" and h == 12:
        h = 0
    iso = f"{y}-{MONTHS[mon]:02d}-{int(d):02d}" + (f" {h:02d}:{mm}" if hh else "")
    return iso, m.group(0)


DATELINE_RE = re.compile(r"(القاهرة\s*[-–]\s*مباشر|مباشر\s*[-–])")
TICKER_RE = re.compile(r"\b([A-Z]{2,6})(?:_r\d+)?\b")


def split_widget(body):
    """The page puts a live price box ('<company> TICKER -3.33% 6.09 -0.21') before the text.
    Remove it (its prices are fetch-time prices, NOT publication-time) and keep the tickers it lists."""
    m = DATELINE_RE.search(body[:400])
    if m and m.start() > 0:
        prefix, body = body[:m.start()], body[m.start():]
        return body.strip(), " ".join(dict.fromkeys(TICKER_RE.findall(prefix)))
    return body, ""


def clean_body(b):
    b = LOGIN_RE.sub("", b or "")
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", b)).strip()


async def fetch_one(page, url):
    for k in range(3):
        try:
            resp = await page.goto(url, wait_until="domcontentloaded", timeout=45000)
            if resp and resp.status in (403, 429):
                print(f"   limited ({resp.status}), sleeping 45s")
                await asyncio.sleep(45)
                continue
            await page.wait_for_timeout(900)
            r = await page.evaluate(JS)
            iso, raw = (r["iso"], r["iso"]) if r["iso"] else parse_ar_date(r["head"])
            if r["iso"] and not re.match(r"20\d\d", r["iso"]):
                iso, raw = parse_ar_date(r["head"])
            body, tks = split_widget(clean_body(r["body"]))
            return {"url": url, "title": r["title"], "publish_iso": iso, "publish_raw": raw,
                    "body": body, "method": r["method"], "body_len": len(body),
                    "tickers_mentioned": tks, "status": "ok" if body and iso else "partial"}
        except Exception as e:
            await asyncio.sleep(4 * (k + 1))
    return {"url": url, "title": "", "publish_iso": "", "publish_raw": "", "body": "", "method": "",
            "body_len": 0, "tickers_mentioned": "", "status": "error"}


async def worker(ctx, queue, writer, fh, test, counter):
    page = await ctx.new_page()
    while True:
        try:
            url = queue.get_nowait()
        except asyncio.QueueEmpty:
            break
        row = await fetch_one(page, url)
        counter[0] += 1
        if test:
            print(f"\n[{row['status']}] {row['method'] or '-'} | {row['publish_iso'] or 'NO DATE'} | len={row['body_len']} | tickers={row['tickers_mentioned']}")
            print("  ", url)
            print("  ", row["title"][:90])
            print("  ", row["body"][:160].replace("\n", " "))
        else:
            writer.writerow([row[k] for k in ("url", "title", "publish_iso", "publish_raw", "body", "method", "body_len", "tickers_mentioned", "status")])
            fh.flush()
            if counter[0] % 50 == 0:
                print(f"{counter[0]} articles fetched")
        await asyncio.sleep(random.uniform(0.3, 0.8))
    await page.close()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-year-guess", type=int, default=2020)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(IN_CSV)
    df = df[(df["year_guess"].isna()) | (df["year_guess"] >= args.min_year_guess)]
    urls = list(df["url"].drop_duplicates())
    done = set(pd.read_csv(OUT_CSV, usecols=["url"])["url"]) if os.path.exists(OUT_CSV) and not args.test else set()
    urls = [u for u in urls if u not in done]
    if args.test:
        random.seed(1)
        urls = random.sample(urls, min(12, len(urls)))
    elif args.limit:
        urls = urls[:args.limit]
    print(f"{len(urls)} articles to fetch ({len(done)} already done)")

    new_file = not os.path.exists(OUT_CSV)
    fh = open(OUT_CSV, "a", newline="", encoding="utf-8") if not args.test else None
    writer = csv.writer(fh) if fh else None
    if fh and new_file:
        writer.writerow(["url", "title", "publish_iso", "publish_raw", "body", "method", "body_len", "tickers_mentioned", "status"])

    queue = asyncio.Queue()
    for u in urls:
        queue.put_nowait(u)
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        ctx = await browser.new_context()
        await ctx.route("**/*", lambda r: r.abort() if (
            any(d in r.request.url for d in BLOCK) or r.request.resource_type in ("image", "media", "font"))
            else r.continue_())
        counter = [0]
        await asyncio.gather(*[worker(ctx, queue, writer, fh, args.test, counter) for _ in range(args.workers)])
        await browser.close()
    if fh:
        fh.close()
    print("Finished.")


if __name__ == "__main__":
    asyncio.run(main())
