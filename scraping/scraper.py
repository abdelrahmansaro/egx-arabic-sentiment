import requests
import pandas as pd
import time

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "ar,en-US;q=0.9,en;q=0.8",
}

TICKERS = ["COMI", "TMGH", "HRHO", "PHDC", "SKPC", "SWDY", "ETEL"]
MAX_PAGES = 30  # Adjust page limit per ticker as needed

all_articles = []

for ticker in TICKERS:
    print(f"\n--- Scraping {ticker} ---")
    page = 1
    
    while page <= MAX_PAGES:
        # Mubasher pagination API structure
        url = f"https://www.mubasher.info/api/1/stocks/{ticker}/news?page={page}&size=50"
        
        try:
            res = requests.get(url, headers=HEADERS, timeout=10)
            if res.status_code != 200:
                print(f"  [{ticker}] Reached end or rate limited at page {page} (Status {res.status_code}).")
                break
                
            data = res.json()
            rows = data.get("rows", []) or data.get("data", [])
            
            if not rows:
                print(f"  [{ticker}] No more articles found on page {page}.")
                break
                
            for item in rows:
                title = item.get("title") or item.get("headline")
                url_path = item.get("url") or item.get("link")
                pub_date = item.get("postDate") or item.get("publishedAt") or item.get("date")
                
                if title and url_path:
                    full_url = url_path if url_path.startswith("http") else f"https://www.mubasher.info{url_path}"
                    all_articles.append({
                        "ticker": ticker,
                        "title": title,
                        "url": full_url,
                        "date": pub_date
                    })
                    
            print(f"  [{ticker}] Page {page}: extracted {len(rows)} articles.")
            page += 1
            time.sleep(0.5) # Polite delay
            
        except Exception as e:
            print(f"  [{ticker}] Error on page {page}: {e}")
            break

if all_articles:
    df = pd.DataFrame(all_articles).drop_duplicates(subset=["url"])
    df.to_csv("mubasher_articles_clean.csv", index=False)
    print(f"\n Done! Successfully saved {len(df)} articles -> mubasher_articles_clean.csv")
else:
    print("\n No API data fetched.")
