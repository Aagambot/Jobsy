"""Tests for Milestone 3: SalesQL enrichment, 50-credit cap, cooldowns, and backoff."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from jobsy.config import Settings
from jobsy.db.repository import LeadRepository
from jobsy.enrichment.salesql import (
    MockSalesQLClient,
    SalesQLMCPClient,
    SalesQLRateLimitError,
    SalesQLRestClient,
    SalesQLStreamableMCPTransport,
    build_enrichment_client,
)
from jobsy.enrichment.service import enrich_leads
from jobsy.graph.m3_pipeline import run_m3_pipeline
from jobsy.models import Lead, LeadStatus, RawArticle


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    overrides.setdefault("require_two_source_founder", False)
    return Settings(
        db_path=tmp_path / "jobsy.db",
        checkpoint_db_path=tmp_path / "checkpoints.db",
        config_dir=Path(__file__).resolve().parents[1] / "config",
        **overrides,
    )


def test_credit_ledger_hard_50_cap_and_no_double_spend(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    repo = LeadRepository(cfg.db_path)

    dummy, _ = repo.upsert_lead(
        Lead(
            company="SeedLedgerCo",
            domain="seedledger.in",
            founder_name="Dummy Founder",
            status=LeadStatus.CLOSED,
        )
    )
    assert dummy.id is not None

    # Pre-fill 49 credits in December 2026
    with repo._connect() as conn:  # noqa: SLF001
        for _ in range(49):
            conn.execute(
                "INSERT INTO credit_ledger (date, lead_id, credits_used, result) "
                "VALUES (?, ?, 1, 'found')",
                ("2026-12-05", dummy.id),
            )

    lead_a, _ = repo.upsert_lead(
        Lead(
            company="AlphaAI",
            domain="alpha.ai",
            founder_name="Rohan Mehta",
            score=95,
            status=LeadStatus.SELECTED,
        )
    )
    lead_b, _ = repo.upsert_lead(
        Lead(
            company="BetaCloud",
            domain="beta.io",
            founder_name="Neha Kapoor",
            score=90,
            status=LeadStatus.SELECTED,
        )
    )

    client = MockSalesQLClient()
    run_dt = date(2026, 12, 16)
    summary = enrich_leads(repo, [lead_a, lead_b], run_date=run_dt, client=client, settings=cfg)

    assert summary.credits_spent == 1
    assert len(summary.enriched_leads) == 1
    assert summary.enriched_leads[0].email == "rohan@alpha.ai"
    assert client.calls == ["alpha.ai:Rohan Mehta"]
    assert repo.get_credits_used_this_month(run_dt) == 50
    assert any("Monthly SalesQL credit cap" in err for err in summary.errors)

    # Re-running on AlphaAI must spend 0 credits and make 0 API calls (cached email)
    rerun = enrich_leads(repo, [lead_a], run_date=run_dt, client=client, settings=cfg)
    assert rerun.credits_spent == 0
    assert len(rerun.enriched_leads) == 1
    assert client.calls == ["alpha.ai:Rohan Mehta"]


def test_no_email_30_day_cooldown(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, no_email_cooldown_days=30)
    repo = LeadRepository(cfg.db_path)

    lead, _ = repo.upsert_lead(
        Lead(
            company="DeadEndCo",
            domain="deadend.in",
            founder_name="Vikram Rao",
            score=85,
            status=LeadStatus.SELECTED,
        )
    )
    client = MockSalesQLClient(not_found_domains={"deadend.in"})
    day0 = date(2026, 12, 1)

    res0 = enrich_leads(repo, [lead], run_date=day0, client=client, settings=cfg)
    assert res0.credits_spent == 0
    assert repo.get_credits_used_this_month(day0) == 0
    assert repo.get_daily_requests_used(day0) == 1
    assert len(res0.no_email_leads) == 1
    assert res0.no_email_leads[0].status == LeadStatus.NO_EMAIL
    assert res0.no_email_leads[0].no_email_until == day0 + timedelta(days=30)

    # Even if forced back to selected within 30 days, cooldown blocks API spend
    repo.save_selection_results(selected=[res0.no_email_leads[0]], backlog=[], skipped=[])
    day15 = day0 + timedelta(days=15)
    res15 = enrich_leads(
        repo,
        [res0.no_email_leads[0]],
        run_date=day15,
        client=client,
        settings=cfg,
    )
    assert res15.credits_spent == 0
    assert len(client.calls) == 1

    # After 31 days (cooldown expired), retry is permitted
    day31 = day0 + timedelta(days=31)
    live_client = MockSalesQLClient()
    res31 = enrich_leads(
        repo,
        [res0.no_email_leads[0]],
        run_date=day31,
        client=live_client,
        settings=cfg,
    )
    assert res31.credits_spent == 1
    assert res31.enriched_leads[0].email == "vikram@deadend.in"


def test_two_source_founder_gate_holds_unverified_leads(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, require_two_source_founder=True)
    repo = LeadRepository(cfg.db_path)

    unverified, _ = repo.upsert_lead(
        Lead(
            company="SingleSourceAI",
            domain="single.ai",
            founder_name="Amit Shah",
            founder_source_count=1,
            score=90,
            status=LeadStatus.SELECTED,
        )
    )
    verified, _ = repo.upsert_lead(
        Lead(
            company="TwoSourceAI",
            domain="two.ai",
            founder_name="Priya Nair",
            sources=["https://entrackr.com/two", "https://inc42.com/two"],
            founder_source_count=2,
            score=92,
            status=LeadStatus.SELECTED,
        )
    )

    client = MockSalesQLClient()
    summary = enrich_leads(
        repo,
        [unverified, verified],
        run_date=date(2026, 12, 16),
        client=client,
        settings=cfg,
    )
    assert summary.credits_spent == 1
    assert [lead.company for lead in summary.held_unverified_leads] == ["SingleSourceAI"]
    assert [lead.company for lead in summary.enriched_leads] == ["TwoSourceAI"]


@respx.mock
def test_salesql_rest_client_exponential_backoff_and_mcp_adapter(tmp_path: Path) -> None:
    sleeps: list[float] = []
    route = respx.get("https://api-public.salesql.com/v1/persons/enrich").mock(
        side_effect=[
            httpx.Response(429, text="rate limited"),
            httpx.Response(429, text="rate limited"),
            httpx.Response(
                200,
                json={
                    "emails": [{"email": "rohan@kalaai.in", "status": "valid"}],
                    "linkedin_url": "https://linkedin.com/in/rohan-mehta",
                },
            ),
        ]
    )
    with httpx.Client() as http:
        client = SalesQLRestClient(
            "test-key",
            max_retries=2,
            base_backoff_seconds=1.0,
            client=http,
            sleep_fn=sleeps.append,
        )
        lead = Lead(company="KalaAI", domain="kalaai.in", founder_name="Rohan Mehta")
        result = client.lookup_email(lead)

    assert route.call_count == 3
    assert sleeps == [1.0, 2.0]
    assert result.found is True
    assert result.email == "rohan@kalaai.in"
    assert result.founder_linkedin_url == "https://www.linkedin.com/in/rohan-mehta"

    # Exhausted 429 raises SalesQLRateLimitError and halts batch while keeping ledger reserved
    respx.get("https://api-public.salesql.com/v1/persons/enrich").mock(
        return_value=httpx.Response(429, text="rate limited")
    )
    cfg = _make_settings(tmp_path)
    repo = LeadRepository(cfg.db_path)
    saved_lead, _ = repo.upsert_lead(
        Lead(
            company="RateCo", domain="rate.in", founder_name="Test User", status=LeadStatus.SELECTED
        )
    )
    with httpx.Client() as http:
        limited_client = SalesQLRestClient(
            "test-key",
            max_retries=1,
            base_backoff_seconds=0.5,
            client=http,
            sleep_fn=sleeps.append,
        )
        batch = enrich_leads(
            repo,
            [saved_lead],
            run_date=date(2026, 12, 16),
            client=limited_client,
            settings=cfg,
        )
    assert batch.credits_spent == 1
    assert any("rate limit" in err.lower() for err in batch.errors)
    # Retry after crash/rate-limit must NOT double-spend on the same person
    assert repo.reserve_credit(saved_lead.id or 0, date(2026, 12, 16)) is None

    # Verify MCP adapter + SalesQLRateLimitError direct raise
    mcp_client = SalesQLMCPClient(
        lambda _tool, _args: {
            "email": "asha@mcp.ai",
            "linkedin_url": "https://linkedin.com/in/asha",
        }
    )
    mcp_res = mcp_client.lookup_email(
        Lead(
            company="McpCo",
            domain="mcp.ai",
            founder_name="Asha Rao",
            founder_linkedin_url="https://linkedin.com/in/asha",
        )
    )
    assert mcp_res.found is True
    assert mcp_res.email == "asha@mcp.ai"
    with pytest.raises(SalesQLRateLimitError), httpx.Client() as http:
        SalesQLRestClient("k", max_retries=0, client=http).lookup_email(saved_lead)


def test_m3_pipeline_end_to_end_with_two_source_corroboration(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, require_two_source_founder=True)

    def corroborated_fetcher(_scope: str, _days: int) -> tuple[list[RawArticle], list[str]]:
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
                title="Mumbai startup KalaAI secures seed funding from angels",
                url="https://inc42.com/kalaai-seed",
                source_name="Inc42",
                published_at=datetime(2026, 12, 9, tzinfo=UTC),
                content=(
                    "KalaAI co-founder Rohan Mehta confirmed the Mumbai AI startup's seed round."
                ),
            ),
        ], []

    result = run_m3_pipeline(
        scope="mumbai",
        offline_fixture=True,
        run_date=date(2026, 12, 16),
        settings=cfg,
        article_fetcher=corroborated_fetcher,
        enrichment_client=MockSalesQLClient(),
    )
    assert result.credits_spent_this_run == 1
    assert len(result.enriched_leads) == 1
    assert result.enriched_leads[0].email == "rohan@kalaai.in"
    assert result.credits_left == 49


@respx.mock
def test_salesql_streamable_mcp_transport_sse_and_429_backoff() -> None:
    sleeps: list[float] = []
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        calls.append(body)
        if '"method":"initialize"' in body or '"method": "initialize"' in body:
            return httpx.Response(
                200,
                headers={"Mcp-Session-Id": "sess-123"},
                json={"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-03-26"}},
            )
        if "notifications/initialized" in body:
            return httpx.Response(202)
        if len([c for c in calls if "tools/call" in c]) == 1:
            return httpx.Response(429, headers={"Retry-After": "2"}, text="burst")
        sse_body = (
            'data: {"jsonrpc":"2.0","id":2,"result":{"content":[{"type":"text",'
            '"text":"{\\"plan\\":\\"free\\",\\"credits_remaining\\":42,\\"daily_limit\\":10}"}]}}\n\n'
        )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text=sse_body,
        )

    respx.post("https://mcp.salesql.com/mcp").mock(side_effect=handler)

    with httpx.Client() as http:
        transport = SalesQLStreamableMCPTransport(
            "mcp-free-key",
            max_retries=2,
            client=http,
            sleep_fn=sleeps.append,
        )
        client = SalesQLMCPClient(transport.call_tool)
        status = client.get_account_status()

    assert sleeps == [2.0]
    assert status.plan == "free"
    assert status.credits_remaining == 42
    assert status.daily_limit == 10


def test_mcp_two_step_search_then_enrich_and_quota_sync(tmp_path: Path) -> None:
    tool_calls: list[tuple[str, dict[str, Any]]] = []

    def fake_mcp(tool: str, args: dict[str, Any]) -> dict[str, Any]:
        tool_calls.append((tool, args))
        if tool == "get_account_status":
            return {"plan": "free", "credits_remaining": 1, "daily_remaining": 5}
        if tool == "search_people":
            if args.get("organization_domain") == "missing.in":
                return {"people": []}
            return {
                "people": [
                    {
                        "id": "p-99",
                        "full_name": "Rohan Mehta",
                        "organization_domain": "kalaai.in",
                        "linkedin_url": "https://linkedin.com/in/rohan-mehta",
                    }
                ]
            }
        if tool == "enrich_person":
            return {
                "emails": [{"email": "rohan@kalaai.in", "status": "valid"}],
                "linkedin_url": args.get("linkedin_url"),
            }
        return {}

    cfg = _make_settings(
        tmp_path,
        dry_run=False,
        salesql_provider="mcp",
        salesql_api_key="mcp-key",
        salesql_request_delay_seconds=0.25,
    )
    assert isinstance(build_enrichment_client(cfg), SalesQLMCPClient)

    repo = LeadRepository(cfg.db_path)
    lead_miss, _ = repo.upsert_lead(
        Lead(
            company="MissingCo",
            domain="missing.in",
            founder_name="Nobody Here",
            score=95,
            status=LeadStatus.SELECTED,
        )
    )
    lead_hit, _ = repo.upsert_lead(
        Lead(
            company="KalaAI",
            domain="kalaai.in",
            founder_name="Rohan Mehta",
            score=90,
            status=LeadStatus.SELECTED,
        )
    )
    lead_capped, _ = repo.upsert_lead(
        Lead(
            company="CappedCo",
            domain="capped.in",
            founder_name="Priya Nair",
            score=85,
            status=LeadStatus.SELECTED,
        )
    )

    pacing_sleeps: list[float] = []
    client = SalesQLMCPClient(fake_mcp)
    summary = enrich_leads(
        repo,
        [lead_miss, lead_hit, lead_capped],
        run_date=date(2026, 12, 16),
        client=client,
        settings=cfg,
        sleep_fn=pacing_sleeps.append,
    )

    # MissingCo stopped at 0-credit search_people (no enrich_person call, 0 credits spent)
    # KalaAI resolved LinkedIn via search_people -> enrich_person (1 credit, live cap=1)
    # CappedCo halted by synced live cap=1
    assert summary.credits_spent == 1
    assert [lead.company for lead in summary.no_email_leads] == ["MissingCo"]
    assert [lead.company for lead in summary.enriched_leads] == ["KalaAI"]
    assert pacing_sleeps == [0.25]
    assert [name for name, _ in tool_calls] == [
        "get_account_status",
        "search_people",
        "search_people",
        "enrich_person",
    ]
    assert any("Monthly SalesQL credit cap (1)" in err for err in summary.errors)
