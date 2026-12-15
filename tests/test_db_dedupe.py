"""Tests for SQLite repository, schema, and FR2 dual-key deduplication."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from jobsy.db.repository import LeadRepository
from jobsy.models import Lead, LeadStatus


def test_dedupe_pre_enrichment_and_linkedin_merge(tmp_path: Path) -> None:
    repo = LeadRepository(tmp_path / "test.db")

    first = Lead(
        company="KalaAI",
        domain="https://www.KalaAI.in/about",
        founder_name="Rohan  Mehta",
        location="Mumbai, Maharashtra",
        stage="seed",
        funding_date=date(2026, 12, 8),
        summary="AI backend startup",
        source_url="https://entrackr.com/kalaai",
        score=85,
        status=LeadStatus.QUEUED,
    )
    saved1, created1 = repo.upsert_lead(first)
    assert created1 is True
    assert saved1.domain == "kalaai.in"
    assert saved1.founder_source_count == 1

    # Duplicate by normalized (domain, founder_name) from a second source with LinkedIn URL
    second = Lead(
        company="KalaAI",
        domain="kalaai.in",
        founder_name="rohan mehta",
        founder_linkedin_url="https://in.linkedin.com/in/rohan-mehta-ai/",
        source_url="https://inc42.com/kalaai-seed",
        score=88,
        status=LeadStatus.QUEUED,
    )
    assert repo.is_duplicate("kalaai.in", "Rohan Mehta") is True
    saved2, created2 = repo.upsert_lead(second)
    assert created2 is False
    assert saved2.id == saved1.id
    assert saved2.founder_linkedin_url == "https://www.linkedin.com/in/rohan-mehta-ai"
    assert saved2.founder_source_count == 2
    assert saved2.score == 88

    # Duplicate by (domain, founder_linkedin_url) even if founder name differs slightly
    assert (
        repo.is_duplicate(
            "kalaai.in",
            "R. Mehta",
            "https://www.linkedin.com/in/rohan-mehta-ai",
        )
        is True
    )


def test_export_csv_and_credit_ledger_count(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    repo = LeadRepository(db_path)
    saved, _ = repo.upsert_lead(
        Lead(
            company="PuneFlow",
            domain="puneflow.io",
            founder_name="Siddharth Kulkarni",
            location="Pune, Maharashtra",
            stage="pre-seed",
            funding_date=date(2026, 12, 11),
            score=78,
            status=LeadStatus.QUEUED,
        )
    )
    assert saved.id is not None

    with repo._connect() as conn:  # noqa: SLF001
        conn.execute(
            "INSERT INTO credit_ledger (date, lead_id, credits_used, result) VALUES (?, ?, ?, ?)",
            ("2026-12-12", saved.id, 1, "found"),
        )
    assert repo.get_credits_used_this_month(date(2026, 12, 16)) == 1
    assert repo.get_credits_used_this_month(date(2026, 11, 16)) == 0

    csv_path = tmp_path / "out.csv"
    count = repo.export_leads_csv(csv_path)
    assert count == 1
    assert "PuneFlow" in csv_path.read_text(encoding="utf-8")
