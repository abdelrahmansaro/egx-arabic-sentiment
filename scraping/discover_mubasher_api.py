"""
Discovery run for ONE ticker: logs every XHR/fetch response the Mubasher news page
makes while you scroll / click "load more", and saves a sample of each JSON payload.

Goal: find the real pagination endpoint (page / offset / cursor parameter) so the
scraper can call it directly instead of scrolling a rendered page (which stops ~25 items).

Run:  python discover_mubasher_api.py COMI
Then look at discovery/summary.txt and send me the 2-3 URLs that return news lists.
(Untested against the live site: selectors for the "load more" button may need a tweak.)
"""
import asyncio, json, os, sys
from urllib.parse import urlparse
from playwright.async_api import async_playwright

TICKER = sys.argv[1] if len(sys.argv) > 1 else "COMI"
URL = f"https://www.mubasher.info/markets/EGX/stocks/{TICKER}/news"
OUT = "discovery"
os.makedirs(OUT, exist_ok=True)
seen = {}


async def on_response(resp):
    req = resp.request
    if req.resource_type not in ("xhr", "fetch"):
        return
    ctype = resp.headers.get("content-type", "")
    key = urlparse(resp.url).path
    entry = seen.setdefault(key, {"count": 0, "urls": [], "ctype": ctype, "status": resp.status})
    entry["count"] += 1
    if len(entry["urls"]) < 3:
        entry["urls"].append(resp.url)
    if "json" in ctype and entry["count"] <= 2:
        try:
            body = await resp.text()
            name = key.strip("/").replace("/", "_")[:80] or "root"
            with open(f"{OUT}/{name}_{entry['count']}.json", "w", encoding="utf-8") as f:
                f.write(body)
        except Exception:
            pass


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)  # watch it; log in manually if needed
        page = await (await browser.new_context()).new_page()
        page.on("response", on_response)
        await page.goto(URL, wait_until="domcontentloaded")
        await page.wait_for_timeout(3000)
        for i in range(15):
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            await page.wait_for_timeout(1500)
            for label in ("المزيد", "تحميل المزيد", "Load more", "More"):
                btn = page.get_by_text(label, exact=False).first
                try:
                    if await btn.is_visible(timeout=300):
                        await btn.click()
                        await page.wait_for_timeout(1500)
                except Exception:
                    pass
        await browser.close()

    with open(f"{OUT}/summary.txt", "w", encoding="utf-8") as f:
        for path, e in sorted(seen.items(), key=lambda kv: -kv[1]["count"]):
            f.write(f"{e['count']:>3}x  {e['status']}  {e['ctype'][:30]:30}  {path}\n")
            for u in e["urls"]:
                f.write(f"       {u}\n")
    print(open(f"{OUT}/summary.txt", encoding="utf-8").read())


if __name__ == "__main__":
    asyncio.run(main())
