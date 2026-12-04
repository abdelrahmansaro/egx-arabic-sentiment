import asyncio
import json
import logging
import os
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import pandas as pd
from bs4 import BeautifulSoup
from playwright.async_api import (
    async_playwright,
    TimeoutError as PlaywrightTimeoutError,
)

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_CSV = Path("mubasher_egx100_master.csv")
OUTPUT_CSV = Path("egx_news_thesis_final.csv")
FAILED_CSV = Path("egx_news_failed.csv")
CHECKPOINT_JSON = Path("egx_scraper_checkpoint.json")
LOG_FILE = Path("egx_scraper.log")

TARGET_ARTICLES = 30_000
CHECKPOINT_EVERY = 50
REQUEST_TIMEOUT_MS = 25_000

# Keep concurrency low and respect the publisher's terms and limits.
CONCURRENCY = 1
MIN_DELAY_SECONDS = 2.0
MAX_DELAY_SECONDS = 4.0

# Set to False if you want to inspect the browser visually.
HEADLESS = True

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)

# ============================================================
# URL AND TEXT UTILITIES
# ============================================================

def normalize_url(url):
    if not isinstance(url, str) or not url.strip():
        return ""

    url = url.strip()

    if url.startswith("//"):
        url = "https:" + url

    if not url.startswith(("http://", "https://")):
        return ""

    parsed = urlparse(url)

    # Remove tracking parameters and fragments.
    return urlunparse((
        parsed.scheme,
        parsed.netloc.lower(),
        parsed.path.rstrip("/"),
        "",
        "",
        "",
    ))


def clean_text(value):
    if not value:
        return ""

    return re.sub(r"\s+", " ", str(value)).strip()


def is_valid_article_url(url):
    """
    Initial filter for Mubasher article URLs.
    Inspect your source CSV first: Mubasher may use multiple URL patterns.
    """
    parsed = urlparse(url)
    host = parsed.netloc.lower()

    if not ("mubasher.info" in host):
        return False

    path = parsed.path.lower()

    # Keep URLs containing an article/news identifier.
    # Adapt this predicate after examining your actual URLs.
    if not re.search(r"/news/\d+", path):
        return False

    excluded = (
        "/news/sa/",
        "/islamic-finance",
        "/pulse/",
    )

    return not any(pattern in path for pattern in excluded)


def load_existing(path):
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()

    try:
        return pd.read_csv(path, dtype=str).fillna("")
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        logging.warning("Could not parse %s; preserving the original file.", path)
        raise


# ============================================================
# ARTICLE EXTRACTION
# ============================================================

def extract_metadata(html, url):
    soup = BeautifulSoup(html, "lxml")

    # Prefer structured metadata where available.
    metadata = {}

    for tag in soup.find_all("meta"):
        key = (
            tag.get("property")
            or tag.get("name")
            or tag.get("itemprop")
            or ""
        ).lower()

        value = clean_text(tag.get("content", ""))

        if key and value:
            metadata[key] = value

    title = (
        metadata.get("og:title")
        or metadata.get("twitter:title")
        or ""
    )

    if not title and soup.title:
        title = clean_text(soup.title.get_text(" ", strip=True))

    published_at = (
        metadata.get("article:published_time")
        or metadata.get("datepublished")
        or metadata.get("date")
        or metadata.get("pubdate")
        or ""
    )

    if not published_at:
        time_tag = soup.find("time")
        if time_tag:
            published_at = (
                time_tag.get("datetime")
                or clean_text(time_tag.get_text(" ", strip=True))
            )

    if not published_at:
        date_element = soup.find(
            ["span", "div", "p"],
            attrs={"class": re.compile(r"date|time|publish", re.I)},
        )
        if date_element:
            published_at = clean_text(
                date_element.get_text(" ", strip=True)
            )

    # Prefer article-specific containers over the whole page.
    candidates = [
        soup.find("article"),
        soup.find(attrs={"itemprop": "articleBody"}),
        soup.find(
            attrs={"class": re.compile(
                r"article[-_ ]?(body|content|text)|news[-_ ]?(body|content)",
                re.I,
            )}
        ),
    ]

    body_container = next(
        (element for element in candidates if element is not None),
        None,
    )

    if body_container is None:
        body_container = soup

    for element in body_container.select(
        "script, style, nav, footer, header, aside, "
        ".advertisement, .ads, .related-news, .social-share"
    ):
        element.decompose()

    paragraphs = [
        clean_text(p.get_text(" ", strip=True))
        for p in body_container.find_all("p")
    ]

    paragraphs = [
        p for p in paragraphs
        if len(p) >= 30
    ]

    article_body = " ".join(paragraphs)

    # Remove common navigation/footer-only pages.
    if len(article_body) < 100:
        article_body = ""

    # Extract the canonical URL when present.
    canonical = soup.find("link", rel="canonical")
    canonical_url = normalize_url(canonical.get("href", "")) if canonical else url

    # JSON-LD can contain a more reliable publication date or article body.
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            payload = json.loads(script.string or script.get_text())
        except (json.JSONDecodeError, TypeError):
            continue

        objects = payload if isinstance(payload, list) else [payload]

        for obj in objects:
            if not isinstance(obj, dict):
                continue

            if isinstance(obj.get("@graph"), list):
                objects.extend(obj["@graph"])

            if not published_at:
                published_at = (
                    obj.get("datePublished")
                    or obj.get("dateCreated")
                    or ""
                )

            if not title:
                title = clean_text(obj.get("headline", ""))

            if not article_body:
                body = obj.get("articleBody", "")
                if isinstance(body, str) and len(body) >= 100:
                    article_body = clean_text(body)

    return {
        "url": canonical_url or url,
        "title": clean_text(title),
        "publish_date": clean_text(published_at),
        "article_body": article_body,
    }


# ============================================================
# SCRAPER
# ============================================================

async def fetch_article(context, row):
    url = normalize_url(row.get("url", ""))

    result = {
        "ticker": clean_text(row.get("ticker", "")),
        "title": clean_text(row.get("title", "")),
        "url": url,
        "publish_date": "",
        "article_body": "",
        "scraped_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "failed",
        "error": "",
    }

    if not url:
        result["error"] = "invalid_url"
        return result

    page = await context.new_page()

    try:
        response = await page.goto(
            url,
            wait_until="domcontentloaded",
            timeout=REQUEST_TIMEOUT_MS,
        )

        if response is not None:
            result["http_status"] = str(response.status)

            if response.status in (401, 403, 429):
                result["error"] = f"http_{response.status}"
                return result

            if response.status >= 400:
                result["error"] = f"http_{response.status}"
                return result

        # Wait briefly for client-rendered article text.
        await page.wait_for_timeout(500)

        html = await page.content()
        extracted = extract_metadata(html, url)

        result.update(extracted)

        # Keep the master CSV title and ticker if the page has no title.
        if not result["title"]:
            result["title"] = clean_text(row.get("title", ""))

        if result["article_body"]:
            result["status"] = "success"
        else:
            result["status"] = "empty_body"
            result["error"] = "no_article_body_extracted"

    except PlaywrightTimeoutError:
        result["error"] = "timeout"

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {str(exc)[:250]}"

    finally:
        await page.close()

    return result


def save_checkpoint(results):
    if not results:
        return

    new_data = pd.DataFrame(results)

    if OUTPUT_CSV.exists() and OUTPUT_CSV.stat().st_size > 0:
        existing = load_existing(OUTPUT_CSV)

        combined = pd.concat(
            [existing, new_data],
            ignore_index=True,
        )
    else:
        combined = new_data

    combined["url"] = combined["url"].map(normalize_url)
    combined = combined.drop_duplicates(subset=["url"], keep="last")

    combined.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    failures = combined[
        combined["status"].ne("success")
    ]

    failures.to_csv(
        FAILED_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    CHECKPOINT_JSON.write_text(
        json.dumps(
            {
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "unique_rows_saved": int(len(combined)),
                "successful_articles": int(
                    combined["status"].eq("success").sum()
                ),
                "target_articles": TARGET_ARTICLES,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logging.info(
        "Checkpoint: %s unique rows, %s successful article bodies",
        len(combined),
        combined["status"].eq("success").sum(),
    )


async def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Missing {INPUT_CSV}. Put your master CSV in this directory."
        )

    master = pd.read_csv(INPUT_CSV, dtype=str).fillna("")

    required_columns = {"url", "ticker", "title"}
    missing = required_columns - set(master.columns)

    if missing:
        raise ValueError(
            f"Master CSV is missing required columns: {sorted(missing)}"
        )

    master["url"] = master["url"].map(normalize_url)

    # Filter and deduplicate the existing URL inventory.
    master = master[
        master["url"].map(is_valid_article_url)
    ].copy()

    master = master.drop_duplicates(subset=["url"])

    logging.info("Valid unique URLs in master CSV: %s", len(master))

    existing = load_existing(OUTPUT_CSV)

    completed_urls = set()
    if not existing.empty and "url" in existing.columns:
        # Retry previously unsuccessful rows.
        if "status" in existing.columns:
            completed_urls = set(
                existing.loc[
                    existing["status"].eq("success"), "url"
                ].map(normalize_url)
            )
        else:
            completed_urls = set(existing["url"].map(normalize_url))

    pending = master[
        ~master["url"].isin(completed_urls)
    ].copy()

    remaining_successes = max(
        0,
        TARGET_ARTICLES
        - (
            int(existing["status"].eq("success").sum())
            if not existing.empty and "status" in existing.columns
            else 0
        ),
    )

    pending = pending.head(remaining_successes)

    logging.info("Already completed: %s", len(completed_urls))
    logging.info("URLs queued this run: %s", len(pending))

    if pending.empty:
        logging.warning(
            "No pending URLs. A 30,000-article target requires a URL "
            "inventory large enough to supply that many unique articles."
        )
        return

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=HEADLESS)

        context = await browser.new_context(
            locale="ar-EG",
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/126.0.0.0 Safari/537.36"
            ),
        )

        batch = []

        try:
            for index, (_, row) in enumerate(
                pending.iterrows(), start=1
            ):
                result = await fetch_article(
                    context,
                    row.to_dict(),
                )
                batch.append(result)

                if (
                    len(batch) >= CHECKPOINT_EVERY
                    or index == len(pending)
                ):
                    save_checkpoint(batch)
                    batch.clear()

                if index % 25 == 0 or index == len(pending):
                    logging.info(
                        "Progress: %s/%s URLs processed this run",
                        index,
                        len(pending),
                    )

                if result["error"] in ("http_403", "http_429"):
                    logging.error(
                        "Access restriction or rate limit detected. "
                        "Stopping rather than attempting to bypass it."
                    )
                    if batch:
                        save_checkpoint(batch)
                        batch.clear()
                    break

                await asyncio.sleep(
                    random.uniform(
                        MIN_DELAY_SECONDS,
                        MAX_DELAY_SECONDS,
                    )
                )

        finally:
            if batch:
                save_checkpoint(batch)

            await context.close()
            await browser.close()

    final = load_existing(OUTPUT_CSV)

    if not final.empty and "status" in final.columns:
        successes = int(final["status"].eq("success").sum())
        logging.info(
            "Finished run. Successful articles: %s / %s target",
            successes,
            TARGET_ARTICLES,
        )

        if successes < TARGET_ARTICLES:
            logging.warning(
                "Target not reached. Expand the URL inventory using "
                "permitted Mubasher search/archive pages or an authorized "
                "data feed, then rerun this script."
            )


if __name__ == "__main__":
    asyncio.run(main())
