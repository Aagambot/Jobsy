"""Public RSS feed discovery for Entrackr, Inc42, YourStory, and custom feeds."""

from __future__ import annotations

import calendar
import re
import time
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta

import feedparser
import httpx
from bs4 import BeautifulSoup

from jobsy.models import RawArticle

DEFAULT_RSS_FEEDS: dict[str, str] = {
    "Entrackr": "https://entrackr.com/feed/",
    "Inc42": "https://inc42.com/feed/",
    "YourStory": "https://yourstory.com/feed",
}

FUNDING_KEYWORDS: tuple[str, ...] = (
    "raises",
    "raised",
    "raise",
    "funding",
    "funded",
    "pre-seed",
    "seed round",
    "series a",
    "secures",
    "bags",
    "snags",
    "million",
    "crore",
    "led by",
)

_DEFAULT_HEADERS = {
    "User-Agent": "JobsyOutreachBot/0.1 (+https://github.com/aagam/jobsy)",
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
}


def clean_html(raw_html: str) -> str:
    """Strip HTML tags and collapse whitespace."""
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    return " ".join(soup.get_text(separator=" ").split())


def is_funding_candidate(title: str, content: str) -> bool:
    """Cheap pre-filter before LLM extraction to avoid wasting tokens on non-funding news."""
    haystack = f"{title} {content}".lower()
    if "no funding" in haystack:
        return False
    return any(re.search(r"\b" + re.escape(kw) + r"\b", haystack) for kw in FUNDING_KEYWORDS)


def _parse_entry_datetime(entry: feedparser.FeedParserDict) -> datetime | None:
    struct: time.struct_time | None = entry.get("published_parsed") or entry.get("updated_parsed")
    if struct is None:
        return None
    timestamp = calendar.timegm(struct)
    return datetime.fromtimestamp(timestamp, tz=UTC)


def parse_rss_xml(
    xml_text: str,
    source_name: str,
    *,
    lookback_days: int = 30,
    reference_now: datetime | None = None,
    only_funding_candidates: bool = True,
) -> list[RawArticle]:
    """Parse RSS XML string into filtered RawArticle records."""
    parsed = feedparser.parse(xml_text)
    now = reference_now or datetime.now(tz=UTC)
    cutoff = now - timedelta(days=lookback_days)
    articles: list[RawArticle] = []

    for entry in parsed.entries:
        title = clean_html(str(entry.get("title", "")))
        url = str(entry.get("link", "")).strip()
        if not title or not url:
            continue

        published_at = _parse_entry_datetime(entry)
        if published_at is not None and published_at < cutoff:
            continue

        raw_content = ""
        if entry.get("content"):
            raw_content = " ".join(str(part.get("value", "")) for part in entry["content"])
        else:
            raw_content = str(entry.get("summary") or entry.get("description") or "")
        content = clean_html(raw_content)

        if only_funding_candidates and not is_funding_candidate(title, content):
            continue

        articles.append(
            RawArticle(
                title=title,
                url=url,
                source_name=source_name,
                published_at=published_at,
                content=content[:6000],
            )
        )

    return articles


def fetch_rss_feeds(
    feeds: dict[str, str] | None = None,
    *,
    lookback_days: int = 30,
    timeout_seconds: float = 15.0,
    only_funding_candidates: bool = True,
    client: httpx.Client | None = None,
) -> tuple[list[RawArticle], list[str]]:
    """Fetch and parse configured RSS feeds, isolating per-feed HTTP errors."""
    feed_map = feeds or DEFAULT_RSS_FEEDS
    articles: list[RawArticle] = []
    errors: list[str] = []

    owns_client = client is None
    http = client or httpx.Client(
        headers=_DEFAULT_HEADERS,
        timeout=timeout_seconds,
        follow_redirects=True,
    )
    try:
        for source_name, feed_url in feed_map.items():
            try:
                response = http.get(feed_url)
                response.raise_for_status()
                parsed_articles = parse_rss_xml(
                    response.text,
                    source_name=source_name,
                    lookback_days=lookback_days,
                    only_funding_candidates=only_funding_candidates,
                )
                articles.extend(parsed_articles)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"RSS fetch failed for {source_name} ({feed_url}): {exc}")
    finally:
        if owns_client:
            http.close()

    return deduplicate_articles_by_url(articles), errors


def deduplicate_articles_by_url(articles: Iterable[RawArticle]) -> list[RawArticle]:
    """Deduplicate fetched articles while preserving order."""
    seen: set[str] = set()
    unique: list[RawArticle] = []
    for article in articles:
        canonical = article.url.strip().rstrip("/")
        if canonical in seen:
            continue
        seen.add(canonical)
        unique.append(article)
    return unique
