import asyncio
import pandas as pd
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup

TARGET_FEEDS = [
    "https://www.mubasher.info/countries/EG/news",
    "https://www.mubasher.info/markets/EGX/news",
    "https://www.mubasher.info/news/pulse/stocks",
    "https://www.mubasher.info/news/pulse/market"
]

async def scrape_mubasher():
    print("=========================================================")
    print("🚀 RESTARTING CLEAN DOM HARVESTER (TARGET: 30K+ ARABIC ARTICLES)")
    print("=========================================================\n")
    
    master_articles = {}
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False) # Visible browser to bypass headless blocks
        context = await browser.new_context(
            viewport={"width": 1280, "height": 800},
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        page = await context.new_page()
        
        for feed_url in TARGET_FEEDS:
            print(f"\n[+] Processing Feed: {feed_url}")
            try:
                await page.goto(feed_url, wait_until="domcontentloaded", timeout=40000)
                await page.wait_for_timeout(3000)
                
                # Dynamic Infinite Scroll Loop
                max_scrolls = 600
                for scroll in range(1, max_scrolls + 1):
                    # Scroll to bottom
                    await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                    await page.wait_for_timeout(800)
                    
                    # Auto-click "المزيد" / "Load More"
                    try:
                        load_more = page.locator("button:has-text('المزيد'), a:has-text('المزيد')")
                        if await load_more.count() > 0 and await load_more.first.is_visible():
                            await load_more.first.click()
                            await page.wait_for_timeout(1000)
                    except Exception:
                        pass
                    
                    # Parse DOM every 20 scrolls
                    if scroll % 20 == 0:
                        content = await page.content()
                        soup = BeautifulSoup(content, "html.parser")
                        
                        count_before = len(master_articles)
                        for a in soup.find_all("a", href=True):
                            href = a["href"]
                            title = a.get_text(strip=True)
                            if "/news/" in href and len(title) > 15:
                                full_url = href if href.startswith("http") else f"https://www.mubasher.info{href}"
                                master_articles[full_url] = title
                                
                        new_found = len(master_articles) - count_before
                        print(f"  [✓] Scroll {scroll}/{max_scrolls} | Total Unique Articles Captured: {len(master_articles):,} (+{new_found} new)")
                        
                        # Flush to disk incrementally so no data is ever lost
                        df_temp = pd.DataFrame([{"title": v, "url": k} for k, v in master_articles.items()])
                        df_temp.to_csv("mubasher_master_dataset_clean.csv", index=False)
                        
            except Exception as e:
                print(f"  [!] Feed error on {feed_url}: {e}")
                
        await browser.close()

    print("\n=========================================================")
    print(f"🎉 HARVEST COMPLETE! Total Unique Articles: {len(master_articles):,}")
    print("📁 Master File Saved: mubasher_master_dataset_clean.csv")
    print("=========================================================")

if __name__ == "__main__":
    asyncio.run(scrape_mubasher())
