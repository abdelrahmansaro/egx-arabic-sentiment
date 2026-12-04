import requests
import pandas as pd
import time
import concurrent.futures

# Mubasher REST endpoints
API_ENDPOINTS = [
    "https://www.mubasher.info/api/1/news/countries/EG",
    "https://www.mubasher.info/api/1/news/markets/EGX",
    "https://www.mubasher.info/api/1/news/pulse/stocks",
    "https://www.mubasher.info/api/1/news/pulse/market"
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.mubasher.info/countries/EG/news"
}

def fetch_batch(endpoint, start, size=100):
    params = {"start": start, "size": size, "lang": "ar"}
    try:
        res = requests.get(endpoint, headers=HEADERS, params=params, timeout=12)
        if res.status_code == 200:
            data = res.json()
            # Handle different JSON structures from Mubasher internal APIs
            rows = data.get("rows") or data.get("data") or data.get("news") or []
            articles = []
            for item in rows:
                if isinstance(item, dict):
                    title = item.get("title") or item.get("headline", "")
                    url_path = item.get("url") or item.get("link") or item.get("href", "")
                    pub_date = item.get("publishDate") or item.get("date") or item.get("createdAt", "")
                    
                    if url_path:
                        full_url = url_path if url_path.startswith("http") else f"https://www.mubasher.info{url_path}"
                        articles.append({"title": title, "url": full_url, "published_at": pub_date})
            return articles
    except Exception as e:
        pass
    return []

def main():
    print("=========================================================")
    print("🚀 LAUNCHING MASSIVE EGX ARABIC NEWS HARVESTER (30K+ TARGET)")
    print("=========================================================\n")
    
    all_articles = []
    
    # Run requests concurrently to maximize speed
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        for endpoint in API_ENDPOINTS:
            print(f"[+] Harvesting feed stream: {endpoint.split('/')[-2:]}")
            futures = []
            
            # Step through offsets up to 15,000 per endpoint
            for start in range(0, 15000, 100):
                futures.append(executor.submit(fetch_batch, endpoint, start))
                
            for future in concurrent.futures.as_completed(futures):
                batch = future.result()
                if batch:
                    all_articles.extend(batch)
                    
            print(f"  [✓] Cumulative raw harvested links: {len(all_articles):,}")
            
    # Load any previous links scraped locally if available
    for local_file in ["mubasher_30k_egx_raw.csv", "mubasher_massive_streams_master.csv"]:
        try:
            df_old = pd.read_csv(local_file)
            if "url" in df_old.columns:
                records = df_old.to_dict(orient="records")
                all_articles.extend(records)
                print(f"[+] Merged {len(df_old):,} local records from {local_file}")
        except Exception:
            pass

    # Deduplicate across master dataset
    df_master = pd.DataFrame(all_articles)
    if not df_master.empty and "url" in df_master.columns:
        df_master = df_master.drop_duplicates(subset=["url"]).reset_index(drop=True)
        
        # Save output
        output_filename = "mubasher_master_dataset_30k.csv"
        df_master.to_csv(output_filename, index=False)
        
        print("\n=========================================================")
        print(f"🎉 DONE! Final Consolidated Dataset: {len(df_master):,} Unique Articles")
        print(f"📁 Saved to: {output_filename}")
        print("=========================================================")
    else:
        print("[!] No rows retrieved. Let's inspect the network payload structure.")

if __name__ == "__main__":
    main()
