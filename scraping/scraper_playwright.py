import asyncio
import pandas as pd
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup

TICKERS = ["COMI", "TMGH", "HRHO", "PHDC", "SKPC", "SWDY", "ETEL"]
SCROLL_COUNT = 30  # Increase to scroll deeper and collect thousands

async def scrape_ticker(ticker, page):
    url = f"https://www.mubasher.info/markets/EGX/stocks/{ticker}/news"
    print(f"\n[+] Navigating to {ticker}: {url}")
    
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=30000)
        await page.wait_for_timeout(2000)
        
        # Continuously scroll down to force JavaScript to load historical articles
        for i in range(1, SCROLL_COUNT + 1):
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            await page.wait_for_timeout(1200)
            if i % 5 == 0:
                print(f"    {ticker}: Completed scroll {i}/{SCROLL_COUNT}...")
                
        content = await page.content()
        soup = BeautifulSoup(content, "html.parser")
        
        articles = []
        seen = set()
        
        for a in soup.find_all("a", href=True):
            href = a["href"]
            title = a.get_text(strip=True)
            
            if "/news/" in href and len(title) > 12:
                full_url = href if href.startswith("http") else f"https://www.mubasher.info{href}"
                
                if full_url not in seen:
                    seen.add(full_url)
                    articles.append({
                        "ticker": ticker,
                        "title": title,
                        "url": full_url,
                        "date": pd.Timestamp.now().strftime("%Y-%m-%d")
                    })
                    
        print(f"[✓] {ticker}: Successfully extracted {len(articles)} unique articles.")
        return articles
        
    except Exception as e:
        print(f"[!] Error loading {ticker}: {e}")
        return []

async def main():
    async with async_playwright() as p:
        # Launch headless browser with realistic user agent
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            locale="ar-EG"
        )
        page = await context.new_page()
        
        all_data = []
        for ticker in TICKERS:
            data = await scrape_ticker(ticker, page)
            all_data.extend(data)
            
        await browser.close()
        
        if all_data:
            df = pd.DataFrame(all_data).drop_duplicates(subset=["url"])
            df.to_csv("mubasher_articles_clean.csv", index=False)
            print(f"\n=========================================")
            print(f"DONE! Total articles collected: {len(df)}")
            print(f"Saved to -> mubasher_articles_clean.csv")
            print(f"=========================================")
        else:
            print("\n[!] No articles collected.")

if __name__ == "__main__":
    asyncio.run(main())
