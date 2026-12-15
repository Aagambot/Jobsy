"""Optional web search discovery (Tracxn + cross-source founder verification)."""

from __future__ import annotations

from urllib.parse import quote_plus, urlparse

import httpx

from jobsy.discovery.rss import parse_rss_xml
from jobsy.models import Lead, RawArticle, normalize_founder_name

GOOGLE_NEWS_RSS_TEMPLATE = "https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"


def build_scope_queries(scope: str) -> list[str]:
    """Build search queries prioritized by location scope for Tracxn and news discovery."""
    normalized = scope.strip().lower()
    if normalized == "mumbai":
        geo = "Mumbai"
    elif normalized == "maharashtra":
        geo = "(Mumbai OR Pune OR Maharashtra)"
    else:
        geo = "India"
    return [
        f"site:tracxn.com {geo} startup funding seed OR series A",
        f"{geo} startup raises seed OR pre-seed OR series A funding",
    ]


def search_google_news_rss(
    query: str,
    *,
    source_name: str = "GoogleNews",
    lookback_days: int = 30,
    max_results: int = 10,
    client: httpx.Client | None = None,
) -> list[RawArticle]:
    """Query free Google News RSS for funding coverage without requiring an API key."""
    url = GOOGLE_NEWS_RSS_TEMPLATE.format(query=quote_plus(query))
    owns_client = client is None
    http = client or httpx.Client(timeout=15.0, follow_redirects=True)
    try:
        resp = http.get(url)
        resp.raise_for_status()
        articles = parse_rss_xml(
            resp.text,
            source_name=source_name,
            lookback_days=lookback_days,
            only_funding_candidates=False,
        )
        return articles[:max_results]
    finally:
        if owns_client:
            http.close()


def search_tavily(
    query: str,
    api_key: str,
    *,
    max_results: int = 5,
    client: httpx.Client | None = None,
) -> list[RawArticle]:
    """Query Tavily web search API when TAVILY_API_KEY is configured."""
    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    try:
        resp = http.post(
            TAVILY_SEARCH_URL,
            json={
                "api_key": api_key,
                "query": query,
                "search_depth": "basic",
                "max_results": max_results,
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("results", [])
        return [
            RawArticle(
                title=str(item.get("title", "")).strip() or query,
                url=str(item.get("url", "")).strip(),
                source_name="Tavily",
                content=str(item.get("content", "")).strip(),
            )
            for item in results
            if item.get("url")
        ]
    finally:
        if owns_client:
            http.close()


def discover_via_search(
    scope: str,
    *,
    tavily_api_key: str = "",
    lookback_days: int = 30,
    client: httpx.Client | None = None,
) -> tuple[list[RawArticle], list[str]]:
    """Run Tracxn & funding web search via Tavily (if keyed) or Google News RSS."""
    articles: list[RawArticle] = []
    errors: list[str] = []
    for query in build_scope_queries(scope):
        try:
            if tavily_api_key:
                articles.extend(search_tavily(query, tavily_api_key, max_results=5, client=client))
            else:
                articles.extend(
                    search_google_news_rss(
                        query,
                        source_name="Tracxn/NewsSearch",
                        lookback_days=lookback_days,
                        max_results=8,
                        client=client,
                    )
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Search discovery failed for {query!r}: {exc}")
    return articles, errors


def corroborate_founder_sources(
    leads: list[Lead],
    all_articles: list[RawArticle],
) -> list[Lead]:
    """Count distinct publisher hosts/URLs mentioning both the company and founder name."""
    updated: list[Lead] = []
    for lead in leads:
        company_l = lead.company.lower()
        founder_norm = normalize_founder_name(lead.founder_name)
        matched_urls: list[str] = list(lead.sources)
        matched_hosts: set[str] = {
            urlparse(u).netloc.lower() for u in matched_urls if urlparse(u).netloc
        }

        if founder_norm and company_l:
            for article in all_articles:
                haystack = normalize_founder_name(f"{article.title} {article.content}")
                if company_l in f"{article.title} {article.content}".lower() and (
                    founder_norm in haystack
                ):
                    host = urlparse(article.url).netloc.lower()
                    if article.url not in matched_urls:
                        matched_urls.append(article.url)
                    if host:
                        matched_hosts.add(host)

        source_count = max(lead.founder_source_count, len(matched_hosts) or len(matched_urls) or 1)
        updated.append(
            lead.model_copy(
                update={
                    "sources": matched_urls,
                    "founder_source_count": source_count,
                }
            )
        )
    return updated
