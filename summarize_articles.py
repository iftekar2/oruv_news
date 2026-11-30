import os
import re
import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

INPUT_FILE = "scraped_articles.txt"
OUTPUT_FILE = "article_summaries.txt"
MODEL_NAME = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = """You are a concise, accurate technology news briefing writer.
Given a news article's headline and body text, write a clear, informative short summary in 3 to 4 sentences (roughly 60–90 words).

Guidelines:
1. Go beyond the headline: capture the concrete facts, key figures, who is involved, what happened, and why it matters.
2. Focus on the story (or stories, if the headline itself is a news roundup) indicated by the headline, ignoring unrelated sidebar or show-note items.
3. Write in direct, neutral journalistic prose—no bullet points and no meta-openers like "This article explains..."."""


def load_scraped_articles(filename: str = INPUT_FILE) -> list[dict]:
    """Parses all scraped articles from scraped_articles.txt."""
    if not os.path.exists(filename):
        raise FileNotFoundError(
            f"'{filename}' not found! Run 'python clean_article.py' first to generate it."
        )

    articles: list[dict] = []
    current: dict | None = None
    in_content = False

    with open(filename, "r", encoding="utf-8") as f:
        for raw_line in f:
            stripped = raw_line.strip()

            if not in_content:
                header_match = re.match(r"^ARTICLE \[(\d+)\]", stripped)
                if header_match:
                    if current and current.get("title"):
                        current["content"] = "\n".join(current.pop("content_lines")).strip()
                        articles.append(current)
                    current = {"id": header_match.group(1), "content_lines": []}
                    continue

                if current is None:
                    continue

                if stripped.startswith("Title:"):
                    current["title"] = stripped.split(":", 1)[1].strip()
                elif stripped.startswith("Source:"):
                    current["source"] = stripped.split(":", 1)[1].strip()
                elif stripped.startswith("Author:"):
                    current["author"] = stripped.split(":", 1)[1].strip()
                elif stripped.startswith("Published Date:"):
                    current["published"] = stripped.split(":", 1)[1].strip()
                elif stripped.startswith("Direct URL:"):
                    current["real_url"] = stripped.split(":", 1)[1].strip()
                elif stripped == "CONTENT:":
                    in_content = True
            else:
                if stripped.startswith("=" * 20):
                    if current and current.get("title"):
                        current["content"] = "\n".join(current.pop("content_lines")).strip()
                        articles.append(current)
                    current = None
                    in_content = False
                elif current is not None:
                    current["content_lines"].append(raw_line.rstrip("\n"))

    if current and current.get("title"):
        current["content"] = "\n".join(current.pop("content_lines", [])).strip()
        articles.append(current)

    return articles


def summarize_one_article(client: genai.Client, article: dict) -> tuple[str, int, int]:
    """Sends a single article's title and content to Gemini and returns (summary, in_tokens, out_tokens)."""
    prompt = (
        f"Headline: {article.get('title', 'N/A')}\n\n"
        f"Article Text:\n{article.get('content', '')}"
    )

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.2,
                ),
            )
            summary = (response.text or "").strip()
            in_tok = (
                response.usage_metadata.prompt_token_count
                if response.usage_metadata and response.usage_metadata.prompt_token_count
                else 0
            )
            out_tok = (
                response.usage_metadata.candidates_token_count
                if response.usage_metadata and response.usage_metadata.candidates_token_count
                else 0
            )
            return summary, in_tok, out_tok
        except errors.APIError as exc:
            if exc.code == 429 and attempt < 2:
                wait_secs = 5 * (attempt + 1)
                print(f"       [Rate limit 429] Waiting {wait_secs}s before retry...")
                time.sleep(wait_secs)
                continue
            raise

    return "[Error: Summary generation failed]", 0, 0


def summarize_all_articles():
    load_dotenv()
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing in .env or environment variables.")

    articles = load_scraped_articles(INPUT_FILE)
    if not articles:
        print(f"No articles found in {INPUT_FILE}.")
        return

    client = genai.Client(api_key=api_key)
    print(f"Loaded {len(articles)} articles from {INPUT_FILE}. Summarizing one at a time with {MODEL_NAME}...\n")

    total_in_tokens = 0
    total_out_tokens = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out_f:
        for idx, article in enumerate(articles, start=1):
            title = article.get("title", "N/A")
            print(f"[{idx}/{len(articles)}] Summarizing: {title}...")

            summary, in_tok, out_tok = summarize_one_article(client, article)
            total_in_tokens += in_tok
            total_out_tokens += out_tok

            print(f"       Tokens -> Input: {in_tok}, Output: {out_tok}")
            print(f"       Summary: {summary}\n")

            out_f.write("=" * 80 + "\n")
            out_f.write(f"ARTICLE [{article.get('id', idx)}]\n")
            out_f.write("=" * 80 + "\n")
            out_f.write(f"Title:          {title}\n")
            out_f.write(f"Source:         {article.get('source', 'N/A')}\n")
            out_f.write(f"Published Date: {article.get('published', 'N/A')}\n")
            out_f.write(f"Direct URL:     {article.get('real_url', 'N/A')}\n")
            out_f.write("-" * 80 + "\n")
            out_f.write(f"SUMMARY:\n{summary}\n")
            out_f.write("=" * 80 + "\n\n")
            out_f.flush()

            if idx < len(articles):
                time.sleep(1)

    print(
        f"Done! Saved {len(articles)} summaries to {OUTPUT_FILE} "
        f"(Total tokens -> Input: {total_in_tokens:,}, Output: {total_out_tokens:,})."
    )


if __name__ == "__main__":
    summarize_all_articles()
