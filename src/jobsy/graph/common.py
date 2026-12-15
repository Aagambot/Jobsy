"""Shared helpers for Jobsy LangGraph pipelines."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from jobsy.config import Settings
from jobsy.db.repository import LeadRepository
from jobsy.discovery.extractor import (
    FixtureStartupExtractor,
    LLMStartupExtractor,
    StartupExtractorProtocol,
    extracted_to_leads,
)
from jobsy.discovery.rss import fetch_rss_feeds, parse_rss_xml
from jobsy.discovery.search import corroborate_founder_sources, discover_via_search
from jobsy.llm.factory import build_chat_model
from jobsy.models import Lead, RawArticle

ArticleFetcher = Callable[[str, int], tuple[list[RawArticle], list[str]]]
ProgressCallback = Callable[[str], None]

_QUOTA_MARKERS = ("429", "resource_exhausted", "quota exceeded", "rate limit")


def canonical_article_url(url: str) -> str:
    """Normalize an article URL for pre-LLM deduplication."""
    return url.strip().rstrip("/")


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in _QUOTA_MARKERS)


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
        key = canonical_article_url(item.url)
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


def extract_articles_parallel(
    articles: list[RawArticle],
    extractor: StartupExtractorProtocol,
    *,
    max_workers: int = 8,
    batch_size: int = 10,
    progress_fn: ProgressCallback | None = None,
) -> tuple[list[Lead], list[str], list[str]]:
    """Extract leads using batching (when supported) or threads, stopping early on 429 quota.

    Returns (leads, succeeded_canonical_urls, errors).
    """
    if not articles:
        return [], [], []

    total = len(articles)
    leads: list[Lead] = []
    succeeded_urls: list[str] = []
    errors: list[str] = []

    batch_fn = getattr(extractor, "extract_batch", None)
    if callable(batch_fn):
        processed = 0
        for start in range(0, total, max(1, batch_size)):
            chunk = articles[start : start + max(1, batch_size)]
            try:
                extracted_items = batch_fn(chunk)
                for item in extracted_items:
                    leads.extend(extracted_to_leads(item))
                for art in chunk:
                    succeeded_urls.append(canonical_article_url(art.url))
                processed += len(chunk)
                if progress_fn:
                    progress_fn(f"  [discover] extracted {processed}/{total} articles...")
            except Exception as exc:  # noqa: BLE001
                if _is_quota_error(exc):
                    errors.append(
                        f"LLM quota/rate limit reached at {processed}/{total} articles; "
                        f"stopping remaining extraction ({exc})"
                    )
                    break
                errors.append(f"Batch extraction failed ({len(chunk)} articles): {exc}")
        return leads, succeeded_urls, errors

    workers = min(max(1, max_workers), total)
    results_by_idx: dict[int, list[Lead]] = {}

    if workers == 1:
        for idx, article in enumerate(articles):
            try:
                extracted = extractor.extract(article)
                if extracted is not None:
                    results_by_idx[idx] = extracted_to_leads(extracted)
                succeeded_urls.append(canonical_article_url(article.url))
            except Exception as exc:  # noqa: BLE001
                if _is_quota_error(exc):
                    errors.append(f"LLM quota/rate limit reached: {exc}")
                    break
                errors.append(f"Extraction failed for {article.url}: {exc}")
            if progress_fn and ((idx + 1) % 5 == 0 or idx + 1 == total):
                progress_fn(f"  [discover] extracted {idx + 1}/{total} articles...")
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(extractor.extract, article): (idx, article)
                for idx, article in enumerate(articles)
            }
            for future in as_completed(future_map):
                idx, article = future_map[future]
                completed += 1
                try:
                    extracted = future.result()
                    if extracted is not None:
                        results_by_idx[idx] = extracted_to_leads(extracted)
                    succeeded_urls.append(canonical_article_url(article.url))
                except Exception as exc:  # noqa: BLE001
                    if _is_quota_error(exc):
                        errors.append(f"LLM quota/rate limit reached: {exc}")
                        for pending in future_map:
                            pending.cancel()
                        break
                    errors.append(f"Extraction failed for {article.url}: {exc}")
                if progress_fn and (completed % 5 == 0 or completed == total):
                    progress_fn(f"  [discover] extracted {completed}/{total} articles...")

    for idx in range(total):
        leads.extend(results_by_idx.get(idx, []))
    return leads, succeeded_urls, errors


def discover_and_extract(
    *,
    repo: LeadRepository,
    cfg: Settings,
    scope: str,
    lookback_days: int,
    widen_count: int,
    offline_fixture: bool,
    seen_article_urls: set[str],
    extractor_override: StartupExtractorProtocol | None = None,
    article_fetcher: ArticleFetcher | None = None,
    progress_fn: ProgressCallback | None = None,
) -> tuple[list[RawArticle], list[Lead], set[str], list[str]]:
    """Fetch unseen articles, run batched/parallel extraction, and cache ONLY succeeded URLs."""
    if article_fetcher is not None:
        raw_articles, fetch_errors = article_fetcher(scope, lookback_days)
    elif widen_count == 0:
        raw_articles, fetch_errors = default_article_fetcher(
            scope,
            lookback_days,
            tavily_api_key=cfg.tavily_api_key,
        )
    else:
        raw_articles, fetch_errors = discover_via_search(
            scope,
            tavily_api_key=cfg.tavily_api_key,
            lookback_days=lookback_days,
        )

    unseen_articles = [
        article
        for article in raw_articles
        if canonical_article_url(article.url) not in seen_article_urls
    ]
    if progress_fn:
        progress_fn(
            f"[discover] scope={scope} lookback={lookback_days}d | "
            f"fetched={len(raw_articles)} unseen={len(unseen_articles)}"
        )

    active_extractor = resolve_extractor(
        cfg,
        offline=offline_fixture,
        override=extractor_override,
    )
    extracted_leads, succeeded_urls, extract_errors = extract_articles_parallel(
        unseen_articles,
        active_extractor,
        progress_fn=progress_fn,
    )
    corroborated = corroborate_founder_sources(extracted_leads, raw_articles)

    updated_seen = set(seen_article_urls) | set(succeeded_urls)
    if not offline_fixture and succeeded_urls:
        repo.mark_articles_processed(succeeded_urls)

    return raw_articles, corroborated, updated_seen, [*fetch_errors, *extract_errors]
