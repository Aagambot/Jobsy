"""Tests for RSS parsing, HTTP error isolation, and founder corroboration."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import respx

from jobsy.discovery.extractor import LLMStartupExtractor, extracted_to_leads
from jobsy.discovery.rss import fetch_rss_feeds, parse_rss_xml
from jobsy.discovery.search import corroborate_founder_sources
from jobsy.models import ExtractedStartup, Lead, RawArticle


def test_parse_rss_filters_non_funding_and_old_articles() -> None:
    xml_path = Path(__file__).parent / "fixtures" / "sample_rss.xml"
    xml_text = xml_path.read_text(encoding="utf-8")

    articles = parse_rss_xml(
        xml_text,
        source_name="TestFeed",
        lookback_days=30,
        reference_now=datetime(2026, 12, 16, tzinfo=UTC),
    )
    titles = [a.title for a in articles]
    assert len(articles) == 3
    assert any("KalaAI" in t for t in titles)
    assert not any("opinion column" in t for t in titles)


@respx.mock
def test_fetch_rss_feeds_isolates_failures() -> None:
    xml_text = (Path(__file__).parent / "fixtures" / "sample_rss.xml").read_text(encoding="utf-8")

    respx.get("https://entrackr.com/feed/").mock(return_value=httpx.Response(200, text=xml_text))
    respx.get("https://inc42.com/feed/").mock(return_value=httpx.Response(503, text="unavailable"))

    with httpx.Client() as client:
        articles, errors = fetch_rss_feeds(
            feeds={
                "Entrackr": "https://entrackr.com/feed/",
                "Inc42": "https://inc42.com/feed/",
            },
            lookback_days=3650,
            client=client,
        )

    assert len(articles) == 3
    assert len(errors) == 1
    assert "Inc42" in errors[0]


def test_corroborate_founder_sources_across_two_publishers() -> None:
    lead = Lead(
        company="KalaAI",
        domain="kalaai.in",
        founder_name="Rohan Mehta",
        source_url="https://entrackr.com/kalaai",
    )
    articles = [
        RawArticle(
            title="KalaAI raises $2.5M seed round",
            url="https://entrackr.com/kalaai",
            source_name="Entrackr",
            content="Founded by Rohan Mehta in Mumbai.",
        ),
        RawArticle(
            title="Mumbai AI startup KalaAI bags seed funding",
            url="https://inc42.com/buzz/kalaai-seed",
            source_name="Inc42",
            content="Co-founder Rohan Mehta confirmed the $2.5M round.",
        ),
    ]
    corroborated = corroborate_founder_sources([lead], articles)
    assert corroborated[0].founder_source_count == 2
    assert len(corroborated[0].sources) == 2


class _FakeStructuredModel:
    def __init__(self, payload: ExtractedStartup) -> None:
        self._payload = payload

    def invoke(self, _messages: object) -> ExtractedStartup:
        return self._payload


class _FakeChatModel:
    def __init__(self, payload: ExtractedStartup) -> None:
        self._payload = payload

    def with_structured_output(self, _schema: object) -> _FakeStructuredModel:
        return _FakeStructuredModel(self._payload)


def test_llm_startup_extractor_and_lead_expansion() -> None:
    expected = ExtractedStartup(
        company="KalaAI",
        domain="https://www.kalaai.in/",
        founder_names=["Rohan Mehta", "Priya Nair"],
        location="Mumbai, India",
        stage="seed",
        summary="AI backend tooling.",
        is_funding_round=True,
    )
    extractor = LLMStartupExtractor(_FakeChatModel(expected))  # type: ignore[arg-type]
    article = RawArticle(
        title="KalaAI raises seed",
        url="https://entrackr.com/kalaai",
        source_name="Entrackr",
        published_at=datetime(2026, 12, 8, tzinfo=UTC),
        content="Mumbai startup KalaAI raised seed funding.",
    )
    extracted = extractor.extract(article)
    assert extracted is not None
    assert extracted.domain == "kalaai.in"
    assert extracted.source_url == "https://entrackr.com/kalaai"

    leads = extracted_to_leads(extracted)
    assert len(leads) == 2
    assert {lead.founder_name for lead in leads} == {"Rohan Mehta", "Priya Nair"}
