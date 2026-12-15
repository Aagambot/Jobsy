"""Tests for FR3 deterministic lead scoring rubric (0-100)."""

from __future__ import annotations

from datetime import date

from jobsy.models import Lead, LeadStatus
from jobsy.scoring.scorer import score_lead


def test_mumbai_ai_seed_scores_max_and_is_queued() -> None:
    ref = date(2026, 12, 16)
    lead = Lead(
        company="KalaAI",
        domain="kalaai.in",
        founder_name="Rohan Mehta",
        location="Mumbai, Maharashtra, India",
        stage="seed",
        funding_date=date(2026, 12, 8),
        summary="Builds AI LLM agents, backend APIs, cloud data pipelines, and ML infra.",
    )
    scored = score_lead(lead, reference_date=ref)
    assert scored.score_breakdown.location == 30
    assert scored.score_breakdown.recency == 20
    assert scored.score_breakdown.stage_fit == 15
    assert scored.score_breakdown.skill_fit == 25
    assert scored.score_breakdown.founder_identifiable == 10
    assert scored.score == 100
    assert scored.status == LeadStatus.QUEUED


def test_recency_and_location_boundaries() -> None:
    ref = date(2026, 12, 16)

    # 30 days -> 20, Pune -> 20, pre-seed -> 15, ai(8)+backend(6)=14, founder -> 10 => 79
    pune_lead = Lead(
        company="PuneFlow",
        domain="puneflow.io",
        founder_name="Siddharth Kulkarni",
        location="Pune, Maharashtra",
        stage="pre-seed",
        funding_date=date(2026, 11, 16),
        summary="AI backend workflows",
    )
    scored_pune = score_lead(pune_lead, reference_date=ref)
    assert scored_pune.score_breakdown.location == 20
    assert scored_pune.score_breakdown.recency == 20
    assert scored_pune.score == 79
    assert scored_pune.status == LeadStatus.QUEUED

    # 31 days -> 12, India -> 10, Series B+ -> 0, no tech keywords -> 0, unknown founder -> 0 => 22
    weak_lead = Lead(
        company="FreshBite",
        domain="freshbite.in",
        founder_name="Unknown Founder",
        location="Bengaluru, India",
        stage="series b+",
        funding_date=date(2026, 11, 15),
        summary="Quick-commerce grocery dark stores and fleet logistics",
    )
    scored_weak = score_lead(weak_lead, reference_date=ref)
    assert scored_weak.score_breakdown.location == 10
    assert scored_weak.score_breakdown.recency == 12
    assert scored_weak.score_breakdown.stage_fit == 0
    assert scored_weak.score_breakdown.skill_fit == 0
    assert scored_weak.score_breakdown.founder_identifiable == 0
    assert scored_weak.score == 22
    assert scored_weak.status == LeadStatus.SKIPPED


def test_recency_90_and_180_day_tiers() -> None:
    ref = date(2026, 12, 16)
    base = Lead(
        company="TestCo",
        domain="test.in",
        founder_name="Asha Verma",
        location="India",
        stage="series a",
        summary="Cloud platform",
    )
    d90 = score_lead(
        base.model_copy(update={"funding_date": date(2026, 9, 17)}),
        reference_date=ref,
    )
    d180 = score_lead(
        base.model_copy(update={"funding_date": date(2026, 6, 19)}),
        reference_date=ref,
    )
    d200 = score_lead(
        base.model_copy(update={"funding_date": date(2026, 5, 30)}),
        reference_date=ref,
    )
    assert d90.score_breakdown.recency == 12
    assert d180.score_breakdown.recency == 5
    assert d200.score_breakdown.recency == 0
