"""Tests for Milestone 5 (follow-up LangGraph) and Milestone 6 (analytics/calibration)."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

from jobsy.analytics import compute_analytics_report
from jobsy.config import Settings
from jobsy.db.repository import LeadRepository
from jobsy.graph.followup_pipeline import run_followup_pipeline
from jobsy.integrations.gmail import GmailThreadStatus, MockGmailClient
from jobsy.integrations.sheets import LocalCSVSheetsSync
from jobsy.models import EmailDraft, Lead, LeadStatus


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=tmp_path / "jobsy.db",
        checkpoint_db_path=tmp_path / "checkpoints.db",
        drafts_preview_dir=tmp_path / "drafts",
        sheets_export_dir=tmp_path / "sheets_sync",
        config_dir=Path(__file__).resolve().parents[1] / "config",
        followup_delay_days=6,
    )


def _seed_drafted_lead(
    repo: LeadRepository,
    *,
    company: str,
    domain: str,
    founder: str,
    email: str,
    thread_id: str,
    score: int = 88,
) -> Lead:
    lead, _ = repo.upsert_lead(
        Lead(
            company=company,
            domain=domain,
            founder_name=founder,
            email=email,
            stage="seed",
            score=score,
            status=LeadStatus.SELECTED,
        )
    )
    assert lead.id is not None
    repo.save_email_draft(
        EmailDraft(
            lead_id=lead.id,
            to_email=email,
            subject=f"Quick note on {company}",
            body=f"Hi {founder.split()[0]}",
            draft_id=f"drf-{lead.id}",
            thread_id=thread_id,
            drafted_at=datetime(2026, 12, 1, 10, 0),
        )
    )
    return lead


def test_followup_lifecycle_sent_reply_bounce_and_single_followup(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    repo = LeadRepository(cfg.db_path)

    lead_due = _seed_drafted_lead(
        repo,
        company="DueCo",
        domain="due.ai",
        founder="Rohan Mehta",
        email="rohan@due.ai",
        thread_id="thr-due",
    )
    lead_replied = _seed_drafted_lead(
        repo,
        company="ReplyCo",
        domain="reply.ai",
        founder="Priya Nair",
        email="priya@reply.ai",
        thread_id="thr-replied",
    )
    lead_bounced = _seed_drafted_lead(
        repo,
        company="BounceCo",
        domain="bounce.ai",
        founder="Amit Shah",
        email="amit@bounce.ai",
        thread_id="thr-bounced",
    )

    gmail = MockGmailClient(
        preview_dir=cfg.drafts_preview_dir,
        thread_statuses={
            "thr-due": GmailThreadStatus(
                thread_id="thr-due",
                sent=True,
                sent_at=datetime(2026, 12, 2, 10, 0),
            ),
            "thr-replied": GmailThreadStatus(
                thread_id="thr-replied",
                sent=True,
                replied=True,
                sent_at=datetime(2026, 12, 2, 10, 0),
                replied_at=datetime(2026, 12, 4, 15, 0),
            ),
            "thr-bounced": GmailThreadStatus(
                thread_id="thr-bounced",
                sent=True,
                bounced=True,
                sent_at=datetime(2026, 12, 2, 10, 0),
            ),
        },
    )
    sheets = LocalCSVSheetsSync(cfg.sheets_export_dir)

    # Day 4 after send (2026-12-06): due_date is 2026-12-08, so NO follow-up yet
    day4 = run_followup_pipeline(
        run_date=date(2026, 12, 6),
        settings=cfg,
        gmail_client=gmail,
        sheets_sync=sheets,
    )
    assert day4.newly_sent_count == 1
    assert day4.replied_count == 1
    assert day4.bounced_count == 1
    assert day4.followup_draft_ids == []

    # Day 6 after send (2026-12-08): DueCo gets ONE follow-up draft; ReplyCo & BounceCo get NONE
    day6 = run_followup_pipeline(
        run_date=date(2026, 12, 8),
        settings=cfg,
        gmail_client=gmail,
        sheets_sync=sheets,
    )
    assert len(day6.followup_draft_ids) == 1
    assert gmail.created_drafts[0]["to"] == "rohan@due.ai"
    assert gmail.created_drafts[0]["thread_id"] == "thr-due"

    # Day 10 after send (2026-12-12): DueCo must NOT receive a second follow-up
    day10 = run_followup_pipeline(
        run_date=date(2026, 12, 12),
        settings=cfg,
        gmail_client=gmail,
        sheets_sync=sheets,
    )
    assert day10.followup_draft_ids == []

    statuses = {lead.id: lead.status for lead in repo.list_leads()}
    assert statuses[lead_due.id] == LeadStatus.CLOSED
    assert statuses[lead_replied.id] == LeadStatus.REPLIED
    assert statuses[lead_bounced.id] == LeadStatus.BOUNCED


def test_m6_analytics_and_threshold_calibration(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    repo = LeadRepository(cfg.db_path)

    # Seed 5 sent in 70-79 (0 replies -> 0%) and 5 sent in 80-89 (2 replies -> 40%)
    for i in range(5):
        lead, _ = repo.upsert_lead(
            Lead(
                company=f"LowTier{i}",
                domain=f"low{i}.in",
                founder_name=f"Founder L{i}",
                score=74,
                status=LeadStatus.SENT,
            )
        )
        assert lead.id is not None
        with repo._connect() as conn:  # noqa: SLF001
            conn.execute(
                "INSERT INTO credit_ledger (date, lead_id, credits_used, result) "
                "VALUES ('2026-12-01', ?, 1, 'found')",
                (lead.id,),
            )

    for i in range(5):
        st = LeadStatus.REPLIED if i < 2 else LeadStatus.SENT
        lead, _ = repo.upsert_lead(
            Lead(
                company=f"HighTier{i}",
                domain=f"high{i}.in",
                founder_name=f"Founder H{i}",
                score=85,
                status=st,
            )
        )
        assert lead.id is not None
        with repo._connect() as conn:  # noqa: SLF001
            res = "not_found" if i == 4 else "found"
            conn.execute(
                "INSERT INTO credit_ledger (date, lead_id, credits_used, result) "
                "VALUES ('2026-12-01', ?, 1, ?)",
                (lead.id, res),
            )

    report = compute_analytics_report(repo, current_threshold=70)
    assert report.total_leads == 10
    assert report.sent_total == 10
    assert report.replied_total == 2
    assert report.reply_rate == 0.2
    assert report.credit_waste_rate == 0.1
    assert report.recommended_threshold == 80
    assert "70-79" in report.recommendation_reason
