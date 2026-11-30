import argparse
import logging
import os
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import httpx
import trafilatura
from dateutil import parser as date_parser
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from googlenewsdecoder import gnewsdecoder
from pydantic import BaseModel, Field
from supabase import Client, create_client

# ============================================================================
# CONFIGURATION
# ============================================================================
RSS_URL = "https://news.google.com/rss/search?q=tech%20news+when:1d&hl=en-US&gl=US&ceid=US:en"
GEMINI_MODEL = "gemini-3.5-flash-lite"
CANDIDATE_COUNT = 25
DEFAULT_TARGET_COUNT = 10
MIN_CONTENT_CHARS = 200
SUPABASE_TABLE = "news_articles"

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://news.google.com/",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "cross-site",
    "Sec-Fetch-User": "?1",
}

EDITOR_SYSTEM_INSTRUCTION = f"""You are an experienced technology news editor curating a daily briefing for readers with diverse interests.
Given a numbered list of headlines, identify the {CANDIDATE_COUNT} most important, broadly relevant technology news articles of the day, ordered strictly from most important (#1) to least important (#{CANDIDATE_COUNT}).

Selection rules:
1. Prioritize high-impact stories across the tech world (major industry news, AI, consumer technology, hardware/chips, cybersecurity, software, science/engineering breakthroughs, major policy/legal developments, and workforce/market shifts).
2. Exclude irrelevant false positives such as college sports or university campus stories (e.g., Georgia Tech or Virginia Tech athletics), shopping/deal/coupon roundups, clickbait stock-picking listicles (e.g., "3 stocks to buy"), and unrelated general politics.
3. Deduplicate: never pick multiple headlines covering the same story or event.
4. Return strictly the {CANDIDATE_COUNT} integer IDs matching the chosen headlines in ranked order."""

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("oruv_pipeline")


class TopArticlesSelection(BaseModel):
    top_article_ids: list[int] = Field(
        description=(
            f"Up to {CANDIDATE_COUNT} integer IDs of the most important tech news "
            "headlines, ordered from most important to least important."
        )
    )


# ============================================================================
# STEP 1: FETCH GOOGLE NEWS RSS
# ============================================================================
def fetch_google_news(rss_url: str = RSS_URL) -> dict[int, dict]:
    """Fetches Google News RSS and returns a 1-indexed dict of candidate articles."""
    logger.info("Step 1/4: Fetching latest headlines from Google News RSS...")
    headers = {"User-Agent": BROWSER_HEADERS["User-Agent"]}

    for attempt in range(1, 4):
        try:
            response = httpx.get(rss_url, headers=headers, follow_redirects=True, timeout=20.0)
            response.raise_for_status()
            break
        except httpx.HTTPError as exc:
            if attempt == 3:
                raise RuntimeError(f"Failed to fetch Google News RSS after 3 attempts: {exc}") from exc
            wait_secs = 3 * attempt
            logger.warning("RSS fetch failed (%s). Retrying in %ss...", exc, wait_secs)
            time.sleep(wait_secs)

    root = ET.fromstring(response.content)
    items = root.findall("./channel/item")

    articles: dict[int, dict] = {}
    seen_titles: set[str] = set()
    next_id = 1

    for item in items:
        raw_title = item.findtext("title", default="N/A")
        title = raw_title.rsplit(" - ", 1)[0].strip()
        link = item.findtext("link", default="N/A").strip()
        pub_date = item.findtext("pubDate", default="N/A").strip()
        source = item.findtext("source", default="N/A").strip()

        if not title or title == "N/A" or not link or link == "N/A":
            continue

        norm_title = title.lower()
        if norm_title in seen_titles:
            continue
        seen_titles.add(norm_title)

        articles[next_id] = {
            "title": title,
            "link": link,
            "pub_date": pub_date,
            "source": source,
        }
        next_id += 1

    logger.info("Fetched %d unique headlines from Google News.", len(articles))
    return articles


# ============================================================================
# STEP 2: RANK TOP CANDIDATES WITH GEMINI
# ============================================================================
def select_top_articles(
    articles: dict[int, dict],
    gemini_api_key: str,
    top_n: int = CANDIDATE_COUNT,
) -> list[dict]:
    """Ranks headlines using Gemini and returns the top N candidate dicts in ranked order."""
    logger.info(
        "Step 2/4: Ranking top %d candidates from %d headlines using %s...",
        top_n,
        len(articles),
        GEMINI_MODEL,
    )
    titles_prompt = "\n".join(f"{art_id}. {art['title']}" for art_id, art in articles.items())
    client = genai.Client(api_key=gemini_api_key)

    response = None
    for attempt in range(1, 4):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=titles_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=EDITOR_SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=TopArticlesSelection,
                    temperature=0.1,
                ),
            )
            break
        except genai_errors.APIError as exc:
            if exc.code in (429, 500, 503) and attempt < 3:
                wait_secs = 5 * attempt
                logger.warning("Gemini API %s. Waiting %ss before retry...", exc.code, wait_secs)
                time.sleep(wait_secs)
                continue
            raise

    if response is None:
        raise RuntimeError("Gemini ranking failed to return a response.")

    if response.usage_metadata:
        logger.info(
            "Gemini tokens -> Input: %s, Output: %s",
            response.usage_metadata.prompt_token_count,
            response.usage_metadata.candidates_token_count,
        )

    parsed: TopArticlesSelection = (
        response.parsed
        if response.parsed is not None
        else TopArticlesSelection.model_validate_json(response.text)
    )

    selected: list[dict] = []
    seen_ids: set[int] = set()
    for rank_idx, art_id in enumerate(parsed.top_article_ids, start=1):
        if art_id in articles and art_id not in seen_ids:
            seen_ids.add(art_id)
            candidate = dict(articles[art_id])
            candidate["rank"] = rank_idx
            selected.append(candidate)
            if len(selected) >= top_n:
                break

    logger.info("Selected %d ranked candidates.", len(selected))
    return selected


# ============================================================================
# STEP 3: RESOLVE DIRECT URLS & SCRAPE ARTICLE CONTENT
# ============================================================================
def fetch_existing_urls(supabase: Client) -> set[str]:
    """Fetches direct_urls already in Supabase so daily runs collect fresh stories."""
    try:
        resp = (
            supabase.table(SUPABASE_TABLE)
            .select("direct_url")
            .order("created_at", desc=True)
            .limit(300)
            .execute()
        )
        return {row["direct_url"] for row in (resp.data or []) if row.get("direct_url")}
    except Exception as exc:
        logger.warning("Could not query existing URLs (continuing without filter): %s", exc)
        return set()


def get_real_url(google_url: str) -> str | None:
    """Decodes a Google News redirect token into the direct publisher URL."""
    try:
        decoded = gnewsdecoder(google_url)
        if decoded.get("success"):
            return decoded["decoded_url"]
        logger.debug("Decoder warning: %s", decoded.get("message", "Failed to decode"))
    except Exception as exc:
        logger.debug("URL decode error: %s", exc)
    return None


def fetch_page_html(url: str) -> tuple[str | None, str | None]:
    """Downloads webpage HTML over HTTP/2 (falling back to HTTP/1.1 on protocol errors)."""
    last_reason = None
    for use_http2 in (True, False):
        try:
            with httpx.Client(http2=use_http2, follow_redirects=True, timeout=15.0) as client:
                response = client.get(url, headers=BROWSER_HEADERS)
                if response.status_code != 200:
                    return None, f"HTTP {response.status_code} {response.reason_phrase}"
                return response.text, None
        except httpx.LocalProtocolError as exc:
            last_reason = f"Protocol error ({'HTTP/2' if use_http2 else 'HTTP/1.1'}): {exc}"
            continue
        except httpx.HTTPError as exc:
            return None, f"{type(exc).__name__}: {exc}"
    return None, last_reason


def scrape_candidates(
    candidates: list[dict],
    target_count: int = DEFAULT_TARGET_COUNT,
    existing_urls: set[str] | None = None,
) -> list[dict]:
    """Scrapes ranked candidates in order until target_count clean articles are collected."""
    logger.info(
        "Step 3/4: Scraping candidates until %d clean articles are collected...",
        target_count,
    )
    existing_urls = existing_urls or set()
    seen_batch_urls: set[str] = set()
    scraped_results: list[dict] = []

    for idx, candidate in enumerate(candidates, start=1):
        rank = candidate.get("rank", idx)
        title_preview = candidate.get("title", "N/A")
        logger.info(
            "[Candidate #%s | Collected %d/%d] %s (%s)",
            rank,
            len(scraped_results),
            target_count,
            title_preview,
            candidate.get("source", "N/A"),
        )

        real_url = get_real_url(candidate["link"])
        if not real_url:
            logger.info("   -> SKIPPED (Could not decode publisher URL)")
            continue

        if real_url in seen_batch_urls:
            logger.info("   -> SKIPPED (Duplicate URL in current batch)")
            continue

        if real_url in existing_urls:
            logger.info("   -> SKIPPED (Already saved in Supabase: %s)", real_url)
            continue

        html, err_reason = fetch_page_html(real_url)
        if not html:
            logger.info("   -> SKIPPED (%s)", err_reason or "Failed to download HTML")
            if idx < len(candidates):
                time.sleep(1)
            continue

        extracted = trafilatura.extract(
            html,
            include_links=False,
            include_images=False,
            output_format="txt",
        )
        cleaned_text = (extracted or "").strip()
        if len(cleaned_text) < MIN_CONTENT_CHARS:
            logger.info(
                "   -> SKIPPED (Content too short: %d chars — likely paywall/stub)",
                len(cleaned_text),
            )
            if idx < len(candidates):
                time.sleep(1)
            continue

        article_data = {
            "rank": rank,
            "title": candidate.get("title", "N/A"),
            "source": candidate.get("source", "N/A"),
            "published": candidate.get("pub_date", "N/A"),
            "real_url": real_url,
            "content": cleaned_text,
        }

        metadata = trafilatura.extract_metadata(html)
        if metadata:
            if metadata.title:
                article_data["title"] = metadata.title
            if metadata.date:
                article_data["published"] = metadata.date
            if metadata.sitename:
                article_data["source"] = metadata.sitename

        seen_batch_urls.add(real_url)
        scraped_results.append(article_data)
        logger.info(
            "   -> SAVED [%d/%d] (%s chars) %s",
            len(scraped_results),
            target_count,
            f"{len(cleaned_text):,}",
            real_url,
        )

        if len(scraped_results) >= target_count:
            break

        if idx < len(candidates):
            time.sleep(1)

    if len(scraped_results) < target_count:
        logger.warning(
            "Collected %d/%d articles after exhausting all %d candidates.",
            len(scraped_results),
            target_count,
            len(candidates),
        )

    return scraped_results


# ============================================================================
# STEP 4: SAVE TO SUPABASE
# ============================================================================
def normalize_date(raw_date: str | None) -> str | None:
    """Converts 'YYYY-MM-DD' or RFC-2822 RSS dates to ISO-8601 UTC string, or None."""
    if not raw_date or raw_date.strip() in ("", "N/A"):
        return None
    try:
        dt = date_parser.parse(raw_date)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.isoformat()
    except (ValueError, TypeError):
        return None


def upload_to_supabase(supabase: Client, articles: list[dict]) -> int:
    """Upserts scraped articles into public.news_articles on direct_url."""
    logger.info("Step 4/4: Upserting %d articles into Supabase '%s'...", len(articles), SUPABASE_TABLE)
    now_iso = datetime.now(timezone.utc).isoformat()

    # Deduplicate by direct_url within the batch to avoid Postgres single-command conflict errors
    rows_by_url: dict[str, dict] = {}
    for item in articles:
        direct_url = (item.get("real_url") or "").strip()
        if not direct_url or direct_url == "N/A":
            continue
        rows_by_url[direct_url] = {
            "title": item["title"],
            "source": None if item.get("source") in (None, "", "N/A") else item["source"],
            "published_date": normalize_date(item.get("published")),
            "direct_url": direct_url,
            "content": item["content"],
            "updated_at": now_iso,
        }

    rows = list(rows_by_url.values())
    if not rows:
        logger.warning("No valid rows to upload.")
        return 0

    response = (
        supabase.table(SUPABASE_TABLE)
        .upsert(rows, on_conflict="direct_url")
        .execute()
    )
    saved_count = len(response.data or [])
    logger.info("Successfully saved %d articles to Supabase!", saved_count)
    return saved_count


# ============================================================================
# MAIN ENTRYPOINT
# ============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Daily Oruv News Pipeline: Fetch -> Rank -> Scrape -> Upload to Supabase"
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=DEFAULT_TARGET_COUNT,
        help=f"Number of clean articles to collect (default: {DEFAULT_TARGET_COUNT})",
    )
    parser.add_argument(
        "--allow-existing",
        action="store_true",
        help="Re-scrape and update URLs even if they already exist in Supabase",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fetch, Gemini ranking, and scraping without writing to Supabase",
    )
    return parser.parse_args()


def run_pipeline() -> int:
    args = parse_args()
    start_time = time.monotonic()

    load_dotenv(override=True)
    gemini_api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    supabase_url = (os.getenv("SUPABASE_URL") or "").strip()
    supabase_key = (os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()

    if not gemini_api_key:
        logger.error("Missing GEMINI_API_KEY in environment or .env")
        return 1
    if not args.dry_run and (not supabase_url or not supabase_key):
        logger.error("Missing SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY in environment or .env")
        return 1

    supabase: Client | None = None
    existing_urls: set[str] = set()
    if supabase_url and supabase_key:
        supabase = create_client(supabase_url, supabase_key)
        if not args.allow_existing:
            existing_urls = fetch_existing_urls(supabase)
            logger.info("Found %d existing article URLs in Supabase.", len(existing_urls))

    # 1. Fetch RSS
    all_headlines = fetch_google_news()
    if not all_headlines:
        logger.error("No headlines returned from Google News RSS.")
        return 1

    # 2. Rank top candidates with Gemini
    candidates = select_top_articles(all_headlines, gemini_api_key=gemini_api_key)
    if not candidates:
        logger.error("Gemini returned 0 ranked candidates.")
        return 1

    # 3. Scrape full clean text
    scraped_articles = scrape_candidates(
        candidates,
        target_count=args.target_count,
        existing_urls=existing_urls,
    )
    if not scraped_articles:
        if existing_urls:
            logger.info("No new articles to upload (all top candidates are already in Supabase).")
            return 0
        logger.error("Failed to scrape any valid articles from the ranked candidates.")
        return 1

    # 4. Upload to Supabase
    if args.dry_run:
        logger.info("[DRY RUN] Skipping Supabase upload. Scraped %d articles.", len(scraped_articles))
    else:
        assert supabase is not None
        upload_to_supabase(supabase, scraped_articles)

    elapsed = time.monotonic() - start_time
    logger.info("Daily pipeline finished cleanly in %.1fs.", elapsed)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run_pipeline())
    except Exception:
        logger.exception("Unhandled error during daily news pipeline execution")
        sys.exit(1)
