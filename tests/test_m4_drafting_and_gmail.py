"""Tests for Milestone 4: FR7 source-grounded drafting/validation, Gmail drafts, and Sheets."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from jobsy.config import Settings, load_profile_config
from jobsy.db.repository import LeadRepository
from jobsy.drafting.drafter import (
    OfflinePersonalizationGenerator,
    compose_email_draft,
    select_relevant_project,
)
from jobsy.drafting.validator import validate_email_draft
from jobsy.enrichment.salesql import MockSalesQLClient
from jobsy.graph.m4_pipeline import run_m4_pipeline
from jobsy.integrations.gmail import (
    GMAIL_SCOPES,
    GoogleGmailClient,
    MockGmailClient,
    build_mime_message,
)
from jobsy.integrations.sheets import LocalCSVSheetsSync
from jobsy.models import DraftPersonalization, EmailDraft, Lead, LeadStatus, RawArticle


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    resume = tmp_path / "Aagam_Resume.pdf"
    resume.write_bytes(b"%PDF-1.4 dummy resume")
    overrides.setdefault("require_two_source_founder", False)
    return Settings(
        db_path=tmp_path / "jobsy.db",
        checkpoint_db_path=tmp_path / "checkpoints.db",
        resume_path=resume,
        drafts_preview_dir=tmp_path / "drafts",
        sheets_export_dir=tmp_path / "sheets_sync",
        config_dir=Path(__file__).resolve().parents[1] / "config",
        **overrides,
    )


def test_select_relevant_project_matches_domain_tags() -> None:
    live_profile = load_profile_config(Path(__file__).resolve().parents[1] / "config")
    assert len(live_profile.get("candidate", {}).get("projects", [])) >= 1

    profile = {
        "candidate": {
            "projects": [
                {
                    "name": "Multi-Agent LangGraph Pipeline",
                    "tags": ["ai", "llm", "agents", "langgraph", "python"],
                    "summary": "Built stateful LLM workflows.",
                },
                {
                    "name": "Cloud-Native Backend Service",
                    "tags": ["backend", "cloud", "fastapi", "api", "docker"],
                    "summary": "Designed async Python APIs.",
                },
            ]
        }
    }
    ai_lead = Lead(
        company="AgentCo",
        domain="agent.ai",
        founder_name="Rohan Mehta",
        summary="Builds LLM agents with LangGraph and Python.",
    )
    cloud_lead = Lead(
        company="ApiCo",
        domain="api.io",
        founder_name="Neha Rao",
        summary="High-throughput FastAPI cloud docker API backend service.",
    )
    assert select_relevant_project(ai_lead, profile)["name"] == "Multi-Agent LangGraph Pipeline"
    assert select_relevant_project(cloud_lead, profile)["name"] == "Cloud-Native Backend Service"


def test_validator_rejects_bad_drafts() -> None:
    lead = Lead(
        id=1,
        company="KalaAI",
        domain="kalaai.in",
        founder_name="Rohan Mehta",
        email="rohan@kalaai.in",
        stage="seed",
        summary="KalaAI builds LLM agents for finance teams in Mumbai.",
    )
    source = lead.summary

    # Unresolved placeholder + missing company + missing founder + >150 words + ungrounded claim
    long_filler = " ".join(["word"] * 155)
    bad = EmailDraft(
        lead_id=1,
        to_email="rohan@kalaai.in",
        subject="Hello {company}",
        body=f"Hi there, [PERSONALIZED OBSERVATION] {long_filler}",
        personalized_observation="Built for Fortune 500 banks.",
        cited_quotes=["Fortune 500 banks"],
        ungrounded_claims=["Fortune 500 claim not in source"],
    )
    res = validate_email_draft(bad, lead, source_text=source, max_words=150, require_citations=True)
    assert res.is_valid is False
    joined = " | ".join(res.errors)
    assert "Unresolved placeholder" in joined
    assert "exceeds 150 words" in joined
    assert "Missing target company name" in joined
    assert "Missing founder first name" in joined
    assert "ungrounded claims" in joined
    assert "Cited quote not found" in joined


def test_compose_email_draft_and_validate_passes(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    lead = Lead(
        id=1,
        company="KalaAI",
        domain="kalaai.in",
        founder_name="Rohan Mehta",
        email="rohan@kalaai.in",
        stage="seed",
        summary="Mumbai-based KalaAI builds enterprise LLM agents and cloud backend APIs.",
    )
    draft, source_text = compose_email_draft(
        lead,
        settings=cfg,
        generator=OfflinePersonalizationGenerator(),
    )
    validation = validate_email_draft(
        draft,
        lead,
        source_text=source_text,
        max_words=cfg.max_draft_words,
    )
    assert validation.is_valid is True
    assert validation.word_count <= 150
    assert "Rohan" in draft.body
    assert "KalaAI" in draft.body


def test_gmail_mime_and_google_client_never_sends(tmp_path: Path) -> None:
    pdf_path = tmp_path / "resume.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 test")

    raw_b64, attached = build_mime_message(
        to_email="rohan@kalaai.in",
        subject="Quick note",
        body="Hi Rohan",
        attachment_path=pdf_path,
    )
    assert attached is True
    assert len(raw_b64) > 20

    # Mock Google Gmail API service: ensure drafts.create is called and send is NEVER called
    service = MagicMock()
    users = service.users.return_value
    users.labels.return_value.list.return_value.execute.return_value = {"labels": []}
    users.labels.return_value.create.return_value.execute.return_value = {"id": "LBL_1"}
    users.drafts.return_value.create.return_value.execute.return_value = {
        "id": "DRF_1",
        "message": {"id": "MSG_1", "threadId": "THR_1"},
    }

    client = GoogleGmailClient(service)
    res = client.create_draft(
        to_email="rohan@kalaai.in",
        subject="Quick note",
        body="Hi Rohan",
        label_name="Outreach/Pending",
        attachment_path=pdf_path,
    )
    assert res.draft_id == "DRF_1"
    assert res.thread_id == "THR_1"
    assert res.attachment_included is True
    users.drafts.return_value.send.assert_not_called()
    users.messages.return_value.send.assert_not_called()

    # MockGmailClient preview output
    mock_gmail = MockGmailClient(preview_dir=tmp_path / "previews")
    mock_res = mock_gmail.create_draft(
        to_email="rohan@kalaai.in",
        subject="Quick note",
        body="Hi Rohan",
        label_name="Outreach/Pending",
        attachment_path=pdf_path,
    )
    preview = json.loads((tmp_path / "previews" / f"{mock_res.draft_id}.json").read_text())
    assert preview["label"] == "Outreach/Pending"
    assert preview["attachment"] == str(pdf_path)


class _HallucinatingGenerator:
    def generate(self, _lead: Lead, _source_text: str) -> DraftPersonalization:
        return DraftPersonalization(
            personalized_observation="I saw you partnered with NASA.",
            cited_quotes=["partnered with NASA"],
            ungrounded_claims=["NASA partnership is not in article"],
        )


def test_m4_pipeline_end_to_end_and_rejection(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, require_two_source_founder=True)

    def fetcher(_scope: str, _days: int) -> tuple[list[RawArticle], list[str]]:
        return [
            RawArticle(
                title="KalaAI raises $2.5M seed round",
                url="https://entrackr.com/kalaai-seed",
                source_name="Entrackr",
                published_at=datetime(2026, 12, 8, tzinfo=UTC),
                content=(
                    "Mumbai AI cloud backend startup KalaAI (kalaai.in), "
                    "founded by Rohan Mehta, raised $2.5M seed for LLM agents."
                ),
            ),
            RawArticle(
                title="KalaAI confirms seed funding in Mumbai",
                url="https://inc42.com/kalaai-seed",
                source_name="Inc42",
                published_at=datetime(2026, 12, 9, tzinfo=UTC),
                content="KalaAI co-founder Rohan Mehta leads the Mumbai AI backend startup.",
            ),
        ], []

    mock_gmail = MockGmailClient(preview_dir=cfg.drafts_preview_dir)
    sheets_sync = LocalCSVSheetsSync(cfg.sheets_export_dir)

    result = run_m4_pipeline(
        scope="mumbai",
        offline_fixture=True,
        run_date=date(2026, 12, 16),
        settings=cfg,
        article_fetcher=fetcher,
        enrichment_client=MockSalesQLClient(),
        gmail_client=mock_gmail,
        sheets_sync=sheets_sync,
        fetch_site_context=False,
    )

    assert len(result.gmail_draft_ids) == 1
    assert result.sheets_synced is True
    assert mock_gmail.created_drafts[0]["label"] == "Outreach/Pending"
    assert mock_gmail.created_drafts[0]["attachment"] is not None

    repo = LeadRepository(cfg.db_path)
    drafted_leads = repo.list_leads(status=LeadStatus.DRAFTED)
    assert len(drafted_leads) == 1
    assert len(repo.list_emails()) == 1
    assert (cfg.sheets_export_dir / "leads.csv").is_file()
    assert (cfg.sheets_export_dir / "credit_ledger.csv").is_file()
    assert (cfg.sheets_export_dir / "emails.csv").is_file()

    # Verify hallucinated draft is rejected cleanly without creating a Gmail draft
    bad_tmp = tmp_path / "bad_case"
    bad_tmp.mkdir()
    bad_cfg = _make_settings(bad_tmp, require_two_source_founder=True)
    bad_gmail = MockGmailClient(preview_dir=bad_cfg.drafts_preview_dir)
    bad_run = run_m4_pipeline(
        scope="mumbai",
        offline_fixture=True,
        run_date=date(2026, 12, 16),
        settings=bad_cfg,
        article_fetcher=fetcher,
        enrichment_client=MockSalesQLClient(),
        draft_generator=_HallucinatingGenerator(),
        gmail_client=bad_gmail,
        sheets_sync=LocalCSVSheetsSync(bad_cfg.sheets_export_dir),
        fetch_site_context=False,
    )
    assert len(bad_run.rejected_drafts) == 1
    assert len(bad_run.gmail_draft_ids) == 0
    assert bad_gmail.created_drafts == []


def test_gmail_scopes_include_modify_and_label_403_does_not_lose_draft() -> None:
    assert "https://www.googleapis.com/auth/gmail.modify" in GMAIL_SCOPES

    service = MagicMock()
    users = service.users.return_value
    users.drafts.return_value.create.return_value.execute.return_value = {
        "id": "DRF_OK",
        "message": {"id": "MSG_OK", "threadId": "THR_OK"},
    }
    users.labels.return_value.list.return_value.execute.side_effect = RuntimeError("403 Forbidden")

    client = GoogleGmailClient(service)
    res = client.create_draft(
        to_email="rohan@kalaai.in",
        subject="Quick note",
        body="Hi Rohan",
        label_name="Outreach/Pending",
    )
    assert res.draft_id == "DRF_OK"
    assert res.label_id is None


def test_one_per_domain_limits_multi_founder_company_to_single_outreach(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, one_lead_per_company=True)
    repo = LeadRepository(cfg.db_path)

    for idx, name in enumerate(["Vaibhav Tambe", "Pulak Jain", "Sachin Gupta"]):
        repo.upsert_lead(
            Lead(
                company="TBX",
                domain="tbx.in",
                founder_name=name,
                email=f"f{idx}@tbx.in",
                stage="seed",
                summary="TBX builds AI backend tools.",
                score=85,
                status=LeadStatus.SELECTED,
            )
        )

    ready = repo.get_leads_ready_for_drafting(one_per_domain=True)
    assert len(ready) == 1
    assert ready[0].founder_name == "Vaibhav Tambe"

    # Once drafted, subsequent calls must return 0 ready leads for tbx.in
    repo.save_email_draft(
        EmailDraft(
            lead_id=ready[0].id or 1,
            to_email=ready[0].email or "",
            subject="Hi",
            body="Body",
            draft_id="d-1",
            thread_id="t-1",
        )
    )
    assert repo.get_leads_ready_for_drafting(one_per_domain=True) == []


def test_validator_rejects_congrats_and_funding_mentions() -> None:
    lead = Lead(
        id=1,
        company="KalaAI",
        domain="kalaai.in",
        founder_name="Rohan Mehta",
        email="rohan@kalaai.in",
        stage="seed",
        summary="KalaAI builds multi-agent finance workflows.",
    )
    bad_obs = EmailDraft(
        lead_id=1,
        to_email="rohan@kalaai.in",
        subject="AI/Backend/Cloud intern/engineer interested in KalaAI",
        body="Hi Rohan,\n\nCongrats on KalaAI raising $2.5M in your seed round!",
        personalized_observation="Congrats on KalaAI raising $2.5M in your seed round!",
        cited_quotes=["KalaAI"],
    )
    res = validate_email_draft(bad_obs, lead, source_text=lead.summary)
    assert res.is_valid is False
    joined = " | ".join(res.errors)
    assert "congratulations" in joined
    assert "funding announcement" in joined
    assert "funding round" in joined
