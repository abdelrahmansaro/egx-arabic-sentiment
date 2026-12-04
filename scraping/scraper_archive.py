import asyncio
import pandas as pd
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup

# Full EGX100 Ticker List
TICKERS = [
    "ABUK", "ACTF", "ADIB", "AIFI", "AIHC", "ALCN", "AMER", "AMIA", "AMOC", "ARAB",
    "ARCC", "ASCM", "ASPI", "ATLC", "ATQA", "BIOC", "BONY", "BTFH", "CANA", "CCAP",
    "CIEB", "CIRA", "CLHO", "CNFN", "COMI", "COSG", "CSAG", "DAPH", "DSCW", "EAST",
    "EDBE", "EFID", "EFIH", "EGAL", "EGCH", "EGTS", "EHDR", "ELEC", "ELKA", "ELSH",
    "EMFD", "ENGC", "ETEL", "ETRS", "EXPA", "FAIT", "FERC", "FWRY", "GBCO", "GDWA",
    "GPIM", "GPPL", "HDBK", "HELI", "HRHO", "ICFC", "IDRE", "IEEC", "IRON", "ISMA",
    "ISMQ", "ISPH", "JUFO", "KABO", "LCSW", "MASR", "MBSC", "MCQE", "MCRO", "MEPA",
    "MFPC", "MOED", "MPCO", "MPCI", "MPRC", "MTIE", "NCCW", "NIPH", "OBRI", "OCDI",
    "OFH", "OIH", "ORAS", "ORHD", "ORWE", "PHAR", "PHDC", "POUL", "PRCL", "PRDC",
    "QNBE", "RAYA", "RMDA", "SCEM", "SCTS", "SIPD", "SKPC", "SVCE", "SWDY", "TAQA",
    "TMGH", "UEGC", "UNIP", "VALU", "VLMR", "ZEOT", "ZMID"
]

# Extended historical coverage: 2020 to 2026
YEARS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]

async def scrape_ticker_year(ticker, year, page, retries=3):
    url = f"https://www.mubasher.info/markets/EGX/stocks/{ticker}/news?year={year}"
    
    for attempt in range(1, retries + 1):
        try:
            print(f"[+] Scraping {ticker} ({year}) - Attempt {attempt}/{retries}...")
            await page.goto(url, wait_until="domcontentloaded", timeout=25000)
            await page.wait_for_timeout(1200)
            
            for _ in range(12):
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await page.wait_for_timeout(800)
                
            content = await page.content()
            soup = BeautifulSoup(content, "html.parser")
            
            articles = []
            for a in soup.find_all("a", href=True):
                href = a["href"]
                title = a.get_text(strip=True)
                if "/news/" in href and len(title) > 12:
                    full_url = href if href.startswith("http") else f"https://www.mubasher.info{href}"
                    articles.append({
                        "ticker": ticker,
                        "title": title,
                        "url": full_url,
                        "year": year
                    })
            print(f"  [✓] {ticker} ({year}): Found {len(articles)} articles.")
            return articles

        except Exception as e:
            print(f"  [!] Connection Error on {ticker} ({year}): {e}")
            if attempt < retries:
                await asyncio.sleep(4)
            else:
                return []

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        page = await context.new_page()
        
        all_data = []
        for ticker in TICKERS:
            for year in YEARS:
                data = await scrape_ticker_year(ticker, year, page)
                all_data.extend(data)
                
                # Dynamic checkpoint saving on every completed slice
                if all_data:
                    df = pd.DataFrame(all_data).drop_duplicates(subset=["url"])
                    df.to_csv("mubasher_articles_clean.csv", index=False)
                    
        await browser.close()
        print(f"\n=========================================")
        print(f"DONE! Total articles saved: {len(all_data)}")
        print(f"File location -> ~/Desktop/egx_thesis/mubasher_articles_clean.csv")
        print(f"=========================================")

if __name__ == "__main__":
    asyncio.run(main())
