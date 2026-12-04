import asyncio
import pandas as pd
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup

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

async def scrape_deep_history(ticker, page):
    url = f"https://www.mubasher.info/markets/EGX/stocks/{ticker}/news"
    articles = []
    
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=30000)
        await page.wait_for_timeout(1500)
        
        last_height = await page.evaluate("document.body.scrollHeight")
        scroll_attempts = 0
        max_scrolls = 60
        
        while scroll_attempts < max_scrolls:
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            await page.wait_for_timeout(1000)
            
            new_height = await page.evaluate("document.body.scrollHeight")
            if new_height == last_height:
                await page.wait_for_timeout(1500)
                new_height = await page.evaluate("document.body.scrollHeight")
                if new_height == last_height:
                    break
            
            last_height = new_height
            scroll_attempts += 1

        content = await page.content()
        soup = BeautifulSoup(content, "html.parser")
        
        for a in soup.find_all("a", href=True):
            href = a["href"]
            title = a.get_text(strip=True)
            if "/news/" in href and len(title) > 12:
                full_url = href if href.startswith("http") else f"https://www.mubasher.info{href}"
                articles.append({
                    "ticker": ticker,
                    "title": title,
                    "url": full_url
                })
                
        print(f"  [✓] {ticker}: Found {len(articles)} articles ({scroll_attempts} scrolls).")
        return articles

    except Exception as e:
        print(f"  [!] Error on {ticker}: {e}")
        return []

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        )
        page = await context.new_page()
        
        all_data = []
        for idx, ticker in enumerate(TICKERS, 1):
            print(f"[{idx}/{len(TICKERS)}] Deep Scraping {ticker}...")
            data = await scrape_deep_history(ticker, page)
            all_data.extend(data)
            
            if all_data:
                df = pd.DataFrame(all_data).drop_duplicates(subset=["url"])
                df.to_csv("mubasher_deep_history.csv", index=False)
                
        await browser.close()
        print("\n=========================================")
        print("DONE! Check mubasher_deep_history.csv")
        print("=========================================")

if __name__ == "__main__":
    asyncio.run(main())
