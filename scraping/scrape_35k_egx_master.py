import asyncio
import pandas as pd
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup

# Mubasher's active feed URLs that support dynamic infinite scrolling
STREAMS = [
    "https://www.mubasher.info/countries/EG/news",
    "https://www.mubasher.info/news/pulse/stocks",
    "https://www.mubasher.info/news/pulse/market",
    "https://www.mubasher.info/markets/EGX/news"
]

async def run_massive_scraper():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        page = await context.new_page()
        all_articles = []
        
        for stream_url in STREAMS:
            print(f"\n[+] Scraping feed: {stream_url}")
            try:
                await page.goto(stream_url, wait_until="domcontentloaded", timeout=35000)
                await page.wait_for_timeout(2000)
                
                max_scrolls = 1000
                for scroll in range(1, max_scrolls + 1):
                    # Scroll down to trigger AJAX load
                    await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                    await page.wait_for_timeout(600)
                    
                    # Auto-click 'Load More' / 'المزيد' buttons when present
                    try:
                        load_more = page.locator("button:has-text('المزيد'), a:has-text('المزيد')")
                        if await load_more.count() > 0 and await load_more.first.is_visible():
                            await load_more.first.click()
                            await page.wait_for_timeout(800)
                    except Exception:
                        pass
                    
                    if scroll % 50 == 0:
                        content = await page.content()
                        soup = BeautifulSoup(content, "html.parser")
                        valid_count = sum(1 for a in soup.find_all("a", href=True) if "/news/" in a["href"] and len(a.get_text(strip=True)) > 15)
                        print(f"  [✓] Scroll {scroll}/{max_scrolls} | Live visible articles: {valid_count}")
                        
                # Parse final DOM state for this feed
                content = await page.content()
                soup = BeautifulSoup(content, "html.parser")
                
                stream_count = 0
                for a in soup.find_all("a", href=True):
                    href = a["href"]
                    title = a.get_text(strip=True)
                    if "/news/" in href and len(title) > 15 and not any(k in href for k in ["/sa/", "/islamic-finance"]):
                        full_url = href if href.startswith("http") else f"https://www.mubasher.info{href}"
                        all_articles.append({"title": title, "url": full_url})
                        stream_count += 1
                        
                print(f"  [✓] Collected {stream_count} articles from {stream_url.split('/')[-1]}")
                
            except Exception as e:
                print(f"  [!] Error on feed {stream_url}: {e}")
                
        await browser.close()
        
        # Deduplicate across all streams
        df_master = pd.DataFrame(all_articles).drop_duplicates(subset=["url"])
        df_master.to_csv("mubasher_30k_master.csv", index=False)
        
        print("\n=======================================================")
        print(f"SUCCESS! Total Unique News Articles Scraped: {len(df_master):,}")
        print("Dataset saved to: mubasher_30k_master.csv")
        print("=======================================================")

if __name__ == "__main__":
    asyncio.run(run_massive_scraper())
