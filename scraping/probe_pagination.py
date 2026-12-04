"""
Find how the Mubasher ticker news list is paginated.

The discovery run showed no news-list XHR, so older articles are probably reached by
a URL parameter or by "next" links in the HTML. This script:
  1) counts article links on page 1,
  2) prints pagination-looking links, date filters and "next" buttons,
  3) tries common page parameters and reports how many NEW article links each returns.

Run:  python probe_pagination.py COMI
Paste the whole output back. (Untested against the live site.)
"""
import asyncio, sys
from playwright.async_api import async_playwright

TICKER = sys.argv[1] if len(sys.argv) > 1 else "COMI"
BASE = f"https://www.mubasher.info/markets/EGX/stocks/{TICKER}/news"

VARIANTS = [
    "?page=2", "?p=2", "?pageNumber=2", "?pageNo=2", "?start=25", "?offset=25",
    "/page/2", "/2", "?page=3", "?p=3",
]

JS_LINKS = """() => [...document.querySelectorAll('a[href*="/news/"]')]
    .map(a => a.href).filter(h => /\\/news\\/\\d+/.test(h))"""

JS_PAGER = """() => {
  const out = [];
  document.querySelectorAll('a[rel=next], a[href*="page"], a[href*="p="], .pagination a, [class*=pag] a, [class*=next]')
    .forEach(a => out.push((a.innerText||'').trim().slice(0,30) + ' -> ' + (a.href||a.outerHTML.slice(0,120))));
  document.querySelectorAll('input, select').forEach(i =>
    out.push('FORM: ' + i.tagName + ' name=' + i.name + ' id=' + i.id + ' type=' + i.type + ' placeholder=' + (i.placeholder||'')));
  document.querySelectorAll('button').forEach(b => {
    const t = (b.innerText||'').trim();
    if (t) out.push('BUTTON: ' + t.slice(0,40));
  });
  return [...new Set(out)].slice(0, 60);
}"""


async def grab(page, url):
    await page.goto(url, wait_until="domcontentloaded", timeout=45000)
    await page.wait_for_timeout(2500)
    return set(await page.evaluate(JS_LINKS))


async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        ctx = await browser.new_context()
        # skip ads/trackers so pages load fast
        await ctx.route("**/*", lambda r: r.abort() if any(
            d in r.request.url for d in ("doubleclick", "googlesyndication", "criteo", "seedtag",
                                         "pubmatic", "rubicon", "clarity", "adkernel", "4dex"))
            else r.continue_())
        page = await ctx.new_page()

        base = await grab(page, BASE)
        print(f"PAGE 1: {len(base)} article links")
        for line in await page.evaluate(JS_PAGER):
            print("  ", line)

        print("\nTRYING URL VARIANTS (new = links not on page 1):")
        for v in VARIANTS:
            url = BASE + v
            try:
                links = await grab(page, url)
                print(f"  {v:15} total={len(links):3} new={len(links - base):3}  final_url={page.url[:110]}")
            except Exception as e:
                print(f"  {v:15} error: {str(e)[:80]}")
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
