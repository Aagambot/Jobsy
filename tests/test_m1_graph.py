"""End-to-end Milestone 1 LangGraph tests with SqliteSaver and fixture feeds."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from jobsy.config import Settings
from jobsy.db.repository import LeadRepository
from jobsy.graph.m1_pipeline import run_m1_pipeline
from jobsy.models import LeadStatus


def test_m1_pipeline_end_to_end_and_idempotent_rerun(tmp_path: Path) -> None:
    db_path = tmp_path / "jobsy.db"
    ckpt_path = tmp_path / "checkpoints.db"
    settings = Settings(
        db_path=db_path,
        checkpoint_db_path=ckpt_path,
        config_dir=Path(__file__).resolve().parents[1] / "config",
    )

    first_run = run_m1_pipeline(
        scope="mumbai",
        lookback_days=30,
        offline_fixture=True,
        run_date=date(2026, 12, 16),
        settings=settings,
    )

    # Fixture has 3 funding items: KalaAI (2 founders), PuneFlow (1), FreshBite (1)
    assert len(first_run.raw_articles) == 3
    assert len(first_run.extracted_leads) == 4
    assert first_run.persisted_count == 4
    assert first_run.skipped_duplicates == 0

    repo = LeadRepository(db_path)
    queued = repo.list_leads(min_score=70, status=LeadStatus.QUEUED)
    skipped = repo.list_leads(status=LeadStatus.SKIPPED)

    # KalaAI (Mumbai, seed, AI/cloud/backend/data) + PuneFlow (Pune, pre-seed, cloud/backend) >= 70
    assert {lead.company for lead in queued} == {"KalaAI", "PuneFlow"}
    assert {lead.company for lead in skipped} == {"FreshBite"}

    # Second run on the exact same articles must dedupe everything and persist 0 new rows
    second_run = run_m1_pipeline(
        scope="mumbai",
        lookback_days=30,
        offline_fixture=True,
        run_date=date(2026, 12, 16),
        settings=settings,
    )
    assert second_run.skipped_duplicates == 4
    assert second_run.persisted_count == 0
    assert len(repo.list_leads()) == 4
