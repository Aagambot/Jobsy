"""Shared helpers for Jobsy LangGraph pipelines."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from jobsy.config import Settings
from jobsy.discovery.extractor import (
    FixtureStartupExtractor,
    LLMStartupExtractor,
    StartupExtractorProtocol,
)
from jobsy.discovery.rss import fetch_rss_feeds, parse_rss_xml
from jobsy.discovery.search import discover_via_search
from jobsy.llm.factory import build_chat_model
from jobsy.models import RawArticle

ArticleFetcher = Callable[[str, int], tuple[list[RawArticle], list[str]]]


def default_article_fetcher(
    scope: str,
    lookback_days: int,
    *,
    tavily_api_key: str = "",
) -> tuple[list[RawArticle], list[str]]:
    """Fetch funding articles from configured RSS feeds and Tracxn/news search."""
    rss_articles, rss_errors = fetch_rss_feeds(lookback_days=lookback_days)
    search_articles, search_errors = discover_via_search(
        scope,
        tavily_api_key=tavily_api_key,
        lookback_days=lookback_days,
    )
    seen_urls: set[str] = set()
    merged: list[RawArticle] = []
    for item in [*rss_articles, *search_articles]:
        key = item.url.strip().rstrip("/")
        if key not in seen_urls:
            seen_urls.add(key)
            merged.append(item)
    return merged, [*rss_errors, *search_errors]


def make_fixture_fetcher(fixture_path: Path | None = None) -> ArticleFetcher:
    """Return an offline RSS XML article fetcher for fixture/smoke runs."""
    sample_file = fixture_path or (
        Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "sample_rss.xml"
    )

    def _fixture_fetcher(_scope: str, _days: int) -> tuple[list[RawArticle], list[str]]:
        xml_text = sample_file.read_text(encoding="utf-8")
        articles = parse_rss_xml(
            xml_text,
            source_name="OfflineFixture",
            lookback_days=3650,
        )
        return articles, []

    return _fixture_fetcher


def resolve_extractor(
    cfg: Settings,
    *,
    offline: bool,
    override: StartupExtractorProtocol | None = None,
) -> StartupExtractorProtocol:
    """Resolve explicit test override, offline fixture extractor, or live LLM extractor."""
    if override is not None:
        return override
    if offline:
        return FixtureStartupExtractor()
    return LLMStartupExtractor(build_chat_model(cfg))
