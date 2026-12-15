"""Structured startup & founder extraction from funding articles (FR1)."""

from __future__ import annotations

import re
from typing import Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from jobsy.models import ExtractedStartup, Lead, RawArticle, normalize_domain

_EXTRACTION_SYSTEM_PROMPT = """You extract structured startup funding data from news articles.
Rules:
- Extract ONLY facts explicitly stated in the article. Never invent founders, domains, or cities.
- Normalize stage to one of: 'pre-seed', 'seed', 'series a', 'series b+', or 'unknown'.
- If the article is NOT about a startup funding round, set is_funding_round=false.
- Return the company domain (e.g. 'acme.ai') only if stated in the text; else empty string.
"""


class StartupExtractorProtocol(Protocol):
    """Interface for article-to-startup extraction (LLM or deterministic test stub)."""

    def extract(self, article: RawArticle) -> ExtractedStartup | None:
        """Extract structured startup details from a RawArticle."""
        ...


class LLMStartupExtractor:
    """Uses a configured LangChain chat model with Pydantic structured output."""

    def __init__(self, chat_model: BaseChatModel) -> None:
        self._structured_llm = chat_model.with_structured_output(ExtractedStartup)

    def extract(self, article: RawArticle) -> ExtractedStartup | None:
        pub = article.published_at.date().isoformat() if article.published_at else "unknown"
        user_prompt = (
            f"Source: {article.source_name}\n"
            f"URL: {article.url}\n"
            f"Published Date: {pub}\n"
            f"Title: {article.title}\n\n"
            f"Content:\n{article.content}"
        )
        result = self._structured_llm.invoke(
            [
                SystemMessage(content=_EXTRACTION_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        if not isinstance(result, ExtractedStartup):
            result = ExtractedStartup.model_validate(result)
        if not result.source_url:
            result.source_url = article.url
        if not result.source_name:
            result.source_name = article.source_name
        if result.funding_date is None and article.published_at is not None:
            result.funding_date = article.published_at.date()
        return result


class FixtureStartupExtractor:
    """Deterministic regex extractor used ONLY for offline fixture runs without LLM API keys."""

    _STAGE_RE = re.compile(r"\b(pre-seed|seed|series\s+a|series\s+b)\b", re.IGNORECASE)
    _DOMAIN_RE = re.compile(r"\b([a-z0-9-]+\.(?:ai|io|in|com|co|tech))\b", re.IGNORECASE)
    _FOUNDED_BY_RE = re.compile(
        r"(?:founded by|co-founders?|founders?)\s+"
        r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+(?:\s+and\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)*)"
    )

    def extract(self, article: RawArticle) -> ExtractedStartup | None:
        text = f"{article.title}. {article.content}"
        company = (
            article.title.split(" raises ")[0].split(" secures ")[0].split(" bags ")[0].strip()
        )
        if len(company.split()) > 6:
            company = " ".join(company.split()[:3])

        stage_match = self._STAGE_RE.search(text)
        stage = stage_match.group(1).lower() if stage_match else "unknown"

        domain_match = self._DOMAIN_RE.search(article.content)
        domain = normalize_domain(domain_match.group(1)) if domain_match else ""
        if not domain and company:
            slug = re.sub(r"[^a-z0-9]", "", company.lower())
            domain = f"{slug}.in" if slug else ""

        founders: list[str] = []
        founder_match = self._FOUNDED_BY_RE.search(article.content)
        if founder_match:
            raw_names = re.split(r"\s+and\s+|,\s*", founder_match.group(1))
            founders = [name.strip() for name in raw_names if name.strip()]

        location = "India"
        cities = ("Mumbai", "Navi Mumbai", "Thane", "Pune", "Maharashtra", "Bengaluru", "Delhi")
        for candidate in cities:
            if candidate.lower() in text.lower():
                if candidate in {"Mumbai", "Navi Mumbai", "Thane"}:
                    location = f"{candidate}, Maharashtra, India"
                elif candidate == "Pune":
                    location = "Pune, Maharashtra, India"
                else:
                    location = f"{candidate}, India"
                break

        return ExtractedStartup(
            company=company,
            domain=domain,
            founder_names=founders,
            location=location,
            stage=stage,
            funding_date=article.published_at.date() if article.published_at else None,
            summary=article.content[:400],
            is_funding_round=True,
            source_url=article.url,
            source_name=article.source_name,
        )


def extracted_to_leads(extracted: ExtractedStartup) -> list[Lead]:
    """Convert an ExtractedStartup into one Lead per named founder (or a single anonymous lead)."""
    if not extracted.is_funding_round or not extracted.company.strip():
        return []

    domain = extracted.domain or normalize_domain(
        re.sub(r"[^a-z0-9]", "", extracted.company.lower()) + ".unknown"
    )
    founders = extracted.founder_names or ["Unknown Founder"]
    leads: list[Lead] = []
    for idx, founder in enumerate(founders):
        linkedin = (
            extracted.founder_linkedin_urls[idx]
            if idx < len(extracted.founder_linkedin_urls)
            else None
        )
        leads.append(
            Lead(
                company=extracted.company.strip(),
                domain=domain,
                founder_name=founder.strip(),
                founder_linkedin_url=linkedin,
                location=extracted.location.strip(),
                stage=extracted.stage.strip().lower() or "unknown",
                funding_date=extracted.funding_date,
                summary=extracted.summary.strip(),
                source_url=extracted.source_url,
                sources=[extracted.source_url] if extracted.source_url else [],
                founder_source_count=1,
            )
        )
    return leads
