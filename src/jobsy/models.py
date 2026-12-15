"""Domain models and LangGraph state definitions for Jobsy."""

from __future__ import annotations

import re
from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator


class LeadStatus(StrEnum):
    """Lifecycle states for a discovered startup lead (PRD Section 8)."""

    NEW = "new"
    QUEUED = "queued"
    SELECTED = "selected"
    NO_EMAIL = "no_email"
    DRAFTED = "drafted"
    SENT = "sent"
    REPLIED = "replied"
    BOUNCED = "bounced"
    CLOSED = "closed"
    SKIPPED = "skipped"


class FundingStage(StrEnum):
    """Normalized funding stage categories."""

    PRE_SEED = "pre-seed"
    SEED = "seed"
    SERIES_A = "series a"
    SERIES_B_PLUS = "series b+"
    UNKNOWN = "unknown"


def normalize_domain(raw_domain: str | None) -> str:
    """Normalize a company URL or domain to bare lowercase hostname without www."""
    if not raw_domain:
        return ""
    value = raw_domain.strip().lower()
    if "://" in value:
        parsed = urlparse(value)
        value = parsed.netloc or parsed.path
    else:
        value = value.split("/")[0]
    value = value.split(":")[0].strip()
    if value.startswith("www."):
        value = value[4:]
    return value


def normalize_founder_name(name: str | None) -> str:
    """Normalize a founder name for pre-enrichment deduplication."""
    if not name:
        return ""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", name.lower())
    return " ".join(cleaned.split())


def normalize_linkedin_url(url: str | None) -> str | None:
    """Normalize LinkedIn profile URLs for consistent dedupe comparison."""
    if not url:
        return None
    cleaned = url.strip().lower().rstrip("/")
    if not cleaned:
        return None
    if "://" in cleaned:
        parsed = urlparse(cleaned)
        path = parsed.path.rstrip("/")
        return f"https://www.linkedin.com{path}" if "linkedin.com" in parsed.netloc else cleaned
    return cleaned


class RawArticle(BaseModel):
    """Unparsed funding news item returned by RSS or search discovery."""

    title: str
    url: str
    source_name: str
    published_at: datetime | None = None
    content: str = ""


class ExtractedStartup(BaseModel):
    """Structured startup funding extraction produced by the LLM (FR1)."""

    company: str = Field(description="Startup brand/company name")
    domain: str = Field(default="", description="Primary company website domain, e.g. acme.ai")
    founder_names: list[str] = Field(
        default_factory=list,
        description="Named founders or co-founders explicitly mentioned in the article",
    )
    founder_linkedin_urls: list[str] = Field(
        default_factory=list,
        description="Founder LinkedIn URLs if explicitly present in the article",
    )
    location: str = Field(
        default="",
        description="Headquarters city/state/country, e.g. 'Mumbai, Maharashtra, India'",
    )
    stage: str = Field(
        default="unknown",
        description="Funding stage: pre-seed, seed, series a, series b+, or unknown",
    )
    funding_date: date | None = Field(
        default=None,
        description="Funding announcement date (YYYY-MM-DD) if stated",
    )
    summary: str = Field(
        default="",
        description="Concise factual summary of what the startup builds and the funding round",
    )
    is_funding_round: bool = Field(
        default=True,
        description="True if the article announces or covers a startup funding round",
    )
    source_url: str = Field(default="", description="Canonical URL of the source article")
    source_name: str = Field(default="", description="Publisher name, e.g. Entrackr, Inc42")

    @field_validator("domain", mode="before")
    @classmethod
    def _clean_domain(cls, value: Any) -> str:
        return normalize_domain(str(value) if value is not None else "")


class ExtractedStartupBatch(BaseModel):
    """Batch of structured startup funding extractions from multiple articles."""

    items: list[ExtractedStartup] = Field(default_factory=list)


class ScoreBreakdown(BaseModel):
    """Detailed FR3 scoring breakdown (0-100)."""

    location: int = 0
    recency: int = 0
    stage_fit: int = 0
    skill_fit: int = 0
    founder_identifiable: int = 0
    total: int = 0
    matched_keywords: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class Lead(BaseModel):
    """Persisted startup + founder outreach lead."""

    id: int | None = None
    company: str
    domain: str
    founder_name: str
    normalized_founder_name: str = ""
    founder_linkedin_url: str | None = None
    email: str | None = None
    no_email_until: date | None = None
    location: str = ""
    stage: str = FundingStage.UNKNOWN.value
    funding_date: date | None = None
    summary: str = ""
    source_url: str = ""
    sources: list[str] = Field(default_factory=list)
    founder_source_count: int = 1
    score: int = 0
    score_breakdown: ScoreBreakdown = Field(default_factory=ScoreBreakdown)
    status: LeadStatus = LeadStatus.NEW
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @field_validator("domain", mode="before")
    @classmethod
    def _norm_domain(cls, value: Any) -> str:
        return normalize_domain(str(value) if value is not None else "")

    @field_validator("founder_linkedin_url", mode="before")
    @classmethod
    def _norm_linkedin(cls, value: Any) -> str | None:
        return normalize_linkedin_url(str(value) if value is not None else None)

    def model_post_init(self, __context: Any) -> None:
        if not self.normalized_founder_name:
            self.normalized_founder_name = normalize_founder_name(self.founder_name)
        if self.source_url and self.source_url not in self.sources:
            self.sources = [self.source_url, *self.sources]


def _append_errors(existing: list[str], new_items: list[str]) -> list[str]:
    return [*existing, *new_items]


class OutreachState(dict):
    """Typed dictionary wrapper kept flexible for LangGraph M1->M4 state keys."""


class BudgetAllocation(BaseModel):
    """FR4 daily budget calculation with day-20 credit reserve."""

    run_date: date
    credits_left: int
    days_left_in_month: int
    total_budget: int
    normal_budget: int
    exceptional_budget: int
    reserve_active: bool = False


class M1GraphState(BaseModel):
    """LangGraph state schema for Milestone 1 (Discovery -> Dedupe -> Score -> Persist)."""

    run_id: str = ""
    run_date: date = Field(default_factory=date.today)
    scope: str = "mumbai"
    lookback_days: int = 30
    offline_fixture: bool = False
    credits_left: int = 50
    known_dedupe_keys: set[str] = Field(default_factory=set)
    raw_articles: list[RawArticle] = Field(default_factory=list)
    extracted_leads: list[Lead] = Field(default_factory=list)
    deduped_leads: list[Lead] = Field(default_factory=list)
    scored_leads: list[Lead] = Field(default_factory=list)
    persisted_count: int = 0
    skipped_duplicates: int = 0
    errors: Annotated[list[str], _append_errors] = Field(default_factory=list)


class M2GraphState(BaseModel):
    """LangGraph state schema for Milestone 2 (Budget + Backlog + Adaptive Widening)."""

    run_id: str = ""
    run_date: date = Field(default_factory=date.today)
    scope: str = "mumbai"
    lookback_days: int = 30
    offline_fixture: bool = False
    widen_count: int = 0
    max_widens: int = 2
    credits_left: int = 50
    budget: BudgetAllocation | None = None
    known_dedupe_keys: set[str] = Field(default_factory=set)
    seen_article_urls: set[str] = Field(default_factory=set)
    backlog: list[Lead] = Field(default_factory=list)
    raw_articles: list[RawArticle] = Field(default_factory=list)
    extracted_leads: list[Lead] = Field(default_factory=list)
    deduped_leads: list[Lead] = Field(default_factory=list)
    good_leads_new: list[Lead] = Field(default_factory=list)
    skipped_leads: list[Lead] = Field(default_factory=list)
    selected: list[Lead] = Field(default_factory=list)
    remaining_backlog: list[Lead] = Field(default_factory=list)
    persisted_count: int = 0
    skipped_duplicates: int = 0
    errors: Annotated[list[str], _append_errors] = Field(default_factory=list)


class EnrichmentResult(BaseModel):
    """Outcome of a single SalesQL lookup."""

    found: bool
    email: str | None = None
    founder_linkedin_url: str | None = None
    credits_consumed: int = 1
    source: str = "salesql"


class SalesQLAccountStatus(BaseModel):
    """Live quota/rate-limit snapshot returned by SalesQL MCP get_account_status."""

    plan: str = "free"
    credits_remaining: int | None = None
    daily_limit: int | None = None
    daily_remaining: int | None = None
    per_minute_limit: int | None = None


class M3GraphState(M2GraphState):
    """LangGraph state schema for Milestone 3 (Budget + Selection + SalesQL Enrichment)."""

    enriched_leads: list[Lead] = Field(default_factory=list)
    no_email_leads: list[Lead] = Field(default_factory=list)
    held_unverified_leads: list[Lead] = Field(default_factory=list)
    credits_spent_this_run: int = 0


class DraftPersonalization(BaseModel):
    """LLM-generated personalized observation constrained to cited source facts."""

    personalized_observation: str = Field(
        description="1-2 concise sentences about the startup grounded strictly in source text."
    )
    cited_quotes: list[str] = Field(
        default_factory=list,
        description="Short verbatim phrases from the source text backing every claim.",
    )
    ungrounded_claims: list[str] = Field(
        default_factory=list,
        description="Any claims that could not be verified from the source text (must be empty).",
    )


class DraftValidationResult(BaseModel):
    """Deterministic validation result for FR7 email drafts."""

    is_valid: bool
    word_count: int
    errors: list[str] = Field(default_factory=list)


class EmailDraft(BaseModel):
    """Persisted outreach email draft and lifecycle metadata."""

    id: int | None = None
    lead_id: int
    to_email: str
    subject: str
    body: str
    personalized_observation: str = ""
    relevant_project: str = ""
    cited_quotes: list[str] = Field(default_factory=list)
    ungrounded_claims: list[str] = Field(default_factory=list)
    draft_id: str | None = None
    thread_id: str | None = None
    drafted_at: datetime | None = None
    sent_at: datetime | None = None
    followup_due: date | None = None
    replied_at: datetime | None = None


class M4GraphState(M3GraphState):
    """LangGraph state schema for Milestone 4 (Drafting + Gmail Drafts + Sheets Sync)."""

    drafted_emails: list[EmailDraft] = Field(default_factory=list)
    rejected_drafts: list[str] = Field(default_factory=list)
    gmail_draft_ids: list[str] = Field(default_factory=list)
    sheets_synced: bool = False


class TrackedThread(BaseModel):
    """Joined email + lead record monitored by the M5 followup graph."""

    email_id: int
    lead_id: int
    company: str
    founder_name: str
    to_email: str
    stage: str = "unknown"
    thread_id: str
    draft_id: str | None = None
    lead_status: LeadStatus
    drafted_at: datetime | None = None
    sent_at: datetime | None = None
    followup_due: date | None = None
    replied_at: datetime | None = None
    followup_draft_id: str | None = None


class FollowupGraphState(BaseModel):
    """LangGraph state schema for Milestone 5 separate followup graph."""

    run_id: str = ""
    run_date: date = Field(default_factory=date.today)
    tracked_threads: list[TrackedThread] = Field(default_factory=list)
    newly_sent_count: int = 0
    replied_count: int = 0
    bounced_count: int = 0
    due_followups: list[TrackedThread] = Field(default_factory=list)
    followup_draft_ids: list[str] = Field(default_factory=list)
    sheets_synced: bool = False
    errors: Annotated[list[str], _append_errors] = Field(default_factory=list)


class ScoreBucketStats(BaseModel):
    """Outcome breakdown for a score tier (M6 analytics)."""

    bucket: str
    total_leads: int = 0
    sent_count: int = 0
    replied_count: int = 0
    bounced_count: int = 0
    reply_rate: float = 0.0


class AnalyticsReport(BaseModel):
    """M6 calibration and outreach metrics summary."""

    total_leads: int = 0
    status_counts: dict[str, int] = Field(default_factory=dict)
    credits_spent: int = 0
    credits_found: int = 0
    credits_not_found: int = 0
    credit_waste_rate: float = 0.0
    sent_total: int = 0
    replied_total: int = 0
    bounced_total: int = 0
    reply_rate: float = 0.0
    bounce_rate: float = 0.0
    score_buckets: list[ScoreBucketStats] = Field(default_factory=list)
    recommended_threshold: int = 70
    recommendation_reason: str = ""
