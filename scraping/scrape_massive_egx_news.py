import asyncio
import pandas as pd
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup

STREAMS = [
    "https://www.mubasher.info/countries/EG/news",
    "https://www.mubasher.info/news/pulse/stocks",
    "https://www.mubasher.info/news/pulse/market"
]

async def scrape_stream(context, base_url):
    print(f"[+] Scraping stream: {base_url}")
    page = await context.new_page()
    articles = []
    
    try:
        await page.goto(base_url, wait_until="domcontentloaded", timeout=30000)
        await page.wait_for_timeout(2000)
        
        scrolls = 0
        max_scrolls = 500  # High depth scroll per feed
        
        while scrolls < max_scrolls:
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            await page.wait_for_timeout(1200)
            
            # Check for 'Load More' or pagination buttons if present
            try:
                load_more = page.locator("button:has-text('المزيد'), a:has-text('المزيد')")
                if await load_more.count() > 0 and await load_more.first.is_visible():
                    await load_more.first.click()
                    await page.wait_for_timeout(1500)
            except Exception:
                pass
            
            scrolls += 1
            if scrolls % 25 == 0:
                print(f"  [✓] {base_url.split('/')[-1]} -> Scroll depth: {scrolls}/{max_scrolls}")

        content = await page.content()
        soup = BeautifulSoup(content, "html.parser")
        
        for a in soup.find_all("a", href=True):
            href = a["href"]
            title = a.get_text(strip=True)
            if "/news/" in href and len(title) > 15:
                full_url = href if href.startswith("http") else f"https://www.mubasher.info{href}"
                articles.append({"title": title, "url": full_url})

    except Exception as e:
        print(f"[!] Error on {base_url}: {e}")
    finally:
        await page.close()
        
    return articles

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        
        all_articles = []
        for stream in STREAMS:
            data = await scrape_stream(context, stream)
            all_articles.extend(data)
            
        await browser.close()
        
        df = pd.DataFrame(all_articles).drop_duplicates(subset=["url"])
        df.to_csv("mubasher_massive_egx_master.csv", index=False)
        
        print("\n=========================================")
        print(f"DONE! Total Unique Articles Scraped: {len(df):,}")
        print("Saved to mubasher_massive_egx_master.csv")
        print("=========================================")

if __name__ == "__main__":
    asyncio.run(main())
