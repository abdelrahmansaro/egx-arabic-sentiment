import asyncio
import pandas as pd
import re
import os
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup

# Locate input file
input_file = "mubasher_articles_clean.csv"
if not os.path.exists(input_file):
    print(f"[!] File {input_file} not found. Please check your current directory.")
    exit()

df = pd.read_csv(input_file)

# Filter out non-article URLs
valid_articles = df[
    df['url'].str.contains(r'/news/\d+', regex=True) & 
    ~df['url'].str.contains(r'/news/sa/|/islamic-finance|/pulse/', regex=True)
].copy()

print(f"[+] Loaded raw file: {len(df)} rows")
print(f"[+] Valid article URLs to process: {len(valid_articles)}")

async def fetch_article_metadata(row, page):
    url = row['url']
    ticker = row.get('ticker', 'EGX')
    title = row.get('title', '')
    
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=15000)
        content = await page.content()
        soup = BeautifulSoup(content, "html.parser")
        
        # Extract publish date
        time_tag = soup.find("time") or soup.find("span", {"class": re.compile(r'date|time', re.I)})
        publish_date = time_tag.get_text(strip=True) if time_tag else row.get('date', None)
        
        # Extract main article body text
        paragraphs = soup.find_all("p")
        body_text = " ".join([p.get_text(strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 20])
        
        return {
            "ticker": ticker,
            "title": title,
            "url": url,
            "publish_date": publish_date,
            "article_body": body_text
        }
    except Exception:
        return {
            "ticker": ticker,
            "title": title,
            "url": url,
            "publish_date": row.get('date', None),
            "article_body": ""
        }

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        page = await context.new_page()
        
        results = []
        rows = valid_articles.to_dict('records')
        total = len(rows)
        
        print(f"[+] Extracting exact dates and body text for {total} articles...")
        for idx, row in enumerate(rows, 1):
            data = await fetch_article_metadata(row, page)
            results.append(data)
            
            if idx % 20 == 0 or idx == total:
                print(f"  [✓] Processed {idx}/{total} articles...")
                pd.DataFrame(results).to_csv("egx_news_thesis_final.csv", index=False)
                
        await browser.close()
        print("\n=========================================")
        print("DONE! Final dataset saved to: egx_news_thesis_final.csv")
        print("=========================================")

if __name__ == "__main__":
    asyncio.run(main())
