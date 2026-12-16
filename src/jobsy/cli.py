"""Typer CLI entrypoint for Jobsy."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from jobsy.analytics import compute_analytics_report
from jobsy.config import get_settings, load_scoring_config
from jobsy.db.repository import LeadRepository
from jobsy.drafting.drafter import (
    LLMPersonalizationGenerator,
    OfflinePersonalizationGenerator,
    compose_email_draft,
)
from jobsy.drafting.validator import validate_email_draft
from jobsy.enrichment.salesql import (
    SalesQLMCPClient,
    SalesQLStreamableMCPTransport,
    build_enrichment_client,
)
from jobsy.enrichment.salesql_oauth import SalesQLOAuthTokenStore, run_salesql_oauth_login
from jobsy.enrichment.service import enrich_leads
from jobsy.graph.followup_pipeline import run_followup_pipeline
from jobsy.graph.m1_pipeline import run_m1_pipeline
from jobsy.graph.m2_pipeline import run_m2_pipeline
from jobsy.graph.m3_pipeline import run_m3_pipeline
from jobsy.graph.m4_pipeline import run_m4_pipeline
from jobsy.integrations.gmail import build_gmail_client
from jobsy.integrations.sheets import build_sheets_sync
from jobsy.llm.factory import build_chat_model

app = typer.Typer(help="Jobsy — Automated Startup Outreach Pipeline (LangGraph)")
console = Console()


@app.command()
def discover(
    scope: Annotated[
        str,
        typer.Option(help="Discovery geography scope: mumbai | maharashtra | india"),
    ] = "mumbai",
    lookback_days: Annotated[
        int,
        typer.Option(help="Lookback window in days"),
    ] = 30,
    offline_fixture: Annotated[
        bool,
        typer.Option(
            "--offline-fixture",
            help="Run M1 using local RSS fixture & deterministic extractor (no network/API keys)",
        ),
    ] = False,
    fixture_path: Annotated[
        Path | None,
        typer.Option(help="Optional custom RSS XML fixture path"),
    ] = None,
    export_csv: Annotated[
        Path | None,
        typer.Option(help="Optional CSV export path after persistence"),
    ] = None,
) -> None:
    """Run Milestone 1 discovery -> dedupe -> score -> SQLite persistence."""
    settings = get_settings()
    final_state = run_m1_pipeline(
        scope=scope,
        lookback_days=lookback_days,
        offline_fixture=offline_fixture,
        fixture_path=fixture_path,
        settings=settings,
    )

    console.print(
        f"[bold green]Run {final_state.run_id} complete[/bold green] | "
        f"articles={len(final_state.raw_articles)} | "
        f"extracted={len(final_state.extracted_leads)} | "
        f"deduped={len(final_state.deduped_leads)} | "
        f"skipped_dupes={final_state.skipped_duplicates} | "
        f"persisted={final_state.persisted_count}"
    )

    if final_state.errors:
        console.print("[yellow]Warnings/Errors:[/yellow]")
        for err in final_state.errors:
            console.print(f"  - {err}")

    if export_csv is not None:
        repo = LeadRepository(settings.db_path)
        count = repo.export_leads_csv(export_csv)
        console.print(f"Exported {count} leads to {export_csv}")


@app.command()
def run(
    scope: Annotated[
        str,
        typer.Option(help="Initial discovery scope: mumbai | maharashtra | india"),
    ] = "mumbai",
    lookback_days: Annotated[
        int,
        typer.Option(help="Initial lookback window in days"),
    ] = 30,
    run_date_str: Annotated[
        str | None,
        typer.Option("--run-date", help="Override run date (YYYY-MM-DD)"),
    ] = None,
    offline_fixture: Annotated[
        bool,
        typer.Option(
            "--offline-fixture",
            help="Run using local RSS fixture & deterministic extractor",
        ),
    ] = False,
    with_enrich: Annotated[
        bool,
        typer.Option(
            "--enrich/--no-enrich",
            help="Run SalesQL enrichment (M3) after selection",
        ),
    ] = True,
    with_draft: Annotated[
        bool,
        typer.Option(
            "--draft/--no-draft",
            help="Run email drafting, Gmail draft creation, and Sheets sync (M4)",
        ),
    ] = True,
    skip_founder_gate: Annotated[
        bool,
        typer.Option(
            "--skip-founder-gate",
            help="Allow single-source founders into enrichment (overrides 2-source gate)",
        ),
    ] = False,
    fixture_path: Annotated[
        Path | None,
        typer.Option(help="Optional custom RSS XML fixture path"),
    ] = None,
    export_csv: Annotated[
        Path | None,
        typer.Option(help="Optional CSV export path after persistence"),
    ] = None,
) -> None:
    """Run the outreach pipeline end-to-end (M4 by default, or M2/M3 via flags)."""
    settings = get_settings()
    if skip_founder_gate:
        settings = settings.model_copy(update={"require_two_source_founder": False})
    parsed_date = date.fromisoformat(run_date_str) if run_date_str else None

    progress_cb = lambda msg: console.print(msg, markup=False)  # noqa: E731
    if with_enrich and with_draft:
        m4_state = run_m4_pipeline(
            scope=scope,
            lookback_days=lookback_days,
            offline_fixture=offline_fixture,
            fixture_path=fixture_path,
            run_date=parsed_date,
            settings=settings,
            progress_fn=progress_cb,
        )
        budget_total = m4_state.budget.total_budget if m4_state.budget else 0
        console.print(
            f"[bold green]Run {m4_state.run_id} complete[/bold green] | "
            f"scope={m4_state.scope} | widen={m4_state.widen_count} | "
            f"budget={budget_total} | selected={len(m4_state.selected)} | "
            f"enriched={len(m4_state.enriched_leads)} | "
            f"drafts={len(m4_state.gmail_draft_ids)} | "
            f"rejected={len(m4_state.rejected_drafts)} | "
            f"credits_spent={m4_state.credits_spent_this_run} | "
            f"sheets_synced={m4_state.sheets_synced}"
        )
        errors = m4_state.errors
    elif with_enrich:
        final_state = run_m3_pipeline(
            scope=scope,
            lookback_days=lookback_days,
            offline_fixture=offline_fixture,
            fixture_path=fixture_path,
            run_date=parsed_date,
            settings=settings,
            progress_fn=progress_cb,
        )
        budget_total = final_state.budget.total_budget if final_state.budget else 0
        console.print(
            f"[bold green]Run {final_state.run_id} complete[/bold green] | "
            f"scope={final_state.scope} | widen={final_state.widen_count} | "
            f"budget={budget_total} | selected={len(final_state.selected)} | "
            f"enriched={len(final_state.enriched_leads)} | "
            f"no_email={len(final_state.no_email_leads)} | "
            f"held_unverified={len(final_state.held_unverified_leads)} | "
            f"credits_spent={final_state.credits_spent_this_run} | "
            f"credits_left={final_state.credits_left}"
        )
        errors = final_state.errors
    else:
        m2_state = run_m2_pipeline(
            scope=scope,
            lookback_days=lookback_days,
            offline_fixture=offline_fixture,
            fixture_path=fixture_path,
            run_date=parsed_date,
            settings=settings,
            progress_fn=progress_cb,
        )
        budget_total = m2_state.budget.total_budget if m2_state.budget else 0
        console.print(
            f"[bold green]Run {m2_state.run_id} complete[/bold green] | "
            f"scope={m2_state.scope} | widen={m2_state.widen_count} | "
            f"budget={budget_total} | selected={len(m2_state.selected)} | "
            f"backlog={len(m2_state.remaining_backlog)}"
        )
        errors = m2_state.errors

    if errors:
        console.print("[yellow]Warnings/Errors:[/yellow]")
        for err in errors:
            console.print(f"  - {err}")

    if export_csv is not None:
        repo = LeadRepository(settings.db_path)
        count = repo.export_leads_csv(export_csv)
        console.print(f"Exported {count} leads to {export_csv}")


@app.command()
def enrich(
    run_date_str: Annotated[
        str | None,
        typer.Option("--run-date", help="Override run date (YYYY-MM-DD)"),
    ] = None,
    skip_founder_gate: Annotated[
        bool,
        typer.Option(
            "--skip-founder-gate",
            help="Allow single-source founders into enrichment",
        ),
    ] = False,
) -> None:
    """Enrich currently selected leads in SQLite via configured SalesQL client."""
    settings = get_settings()
    if skip_founder_gate:
        settings = settings.model_copy(update={"require_two_source_founder": False})
    target_date = date.fromisoformat(run_date_str) if run_date_str else date.today()
    repo = LeadRepository(settings.db_path)
    pending = repo.get_selected_leads_for_enrichment(target_date)
    client = build_enrichment_client(settings)
    summary = enrich_leads(
        repo,
        pending,
        run_date=target_date,
        client=client,
        settings=settings,
    )
    console.print(
        f"[bold green]Enrichment complete[/bold green] | "
        f"enriched={len(summary.enriched_leads)} | "
        f"no_email={len(summary.no_email_leads)} | "
        f"held_unverified={len(summary.held_unverified_leads)} | "
        f"credits_spent={summary.credits_spent}"
    )
    for err in summary.errors:
        console.print(f"  - [yellow]{err}[/yellow]")


@app.command()
def draft(
    offline_fixture: Annotated[
        bool,
        typer.Option(
            "--offline-fixture",
            help="Use deterministic offline drafter instead of live LLM",
        ),
    ] = False,
) -> None:
    """Draft validated emails, create Gmail drafts, and sync Sheets for enriched leads."""
    settings = get_settings()
    repo = LeadRepository(settings.db_path)
    ready = repo.get_leads_ready_for_drafting(one_per_domain=settings.one_lead_per_company)
    generator = (
        OfflinePersonalizationGenerator()
        if offline_fixture
        else LLMPersonalizationGenerator(build_chat_model(settings))
    )
    gmail = build_gmail_client(settings)
    sheets = build_sheets_sync(settings)
    attachment = settings.resume_path if settings.resume_path.is_file() else None

    created_count = 0
    rejected_count = 0
    for lead in ready:
        email_draft, source_text = compose_email_draft(
            lead,
            settings=settings,
            generator=generator,
        )
        validation = validate_email_draft(
            email_draft,
            lead,
            source_text=source_text,
            max_words=settings.max_draft_words,
            require_citations=not offline_fixture,
        )
        if not validation.is_valid:
            rejected_count += 1
            console.print(
                f"[yellow]Rejected {lead.company}: {'; '.join(validation.errors)}[/yellow]"
            )
            continue

        result = gmail.create_draft(
            to_email=email_draft.to_email,
            subject=email_draft.subject,
            body=email_draft.body,
            label_name=settings.gmail_draft_label,
            attachment_path=attachment,
        )
        persisted = repo.save_email_draft(
            email_draft.model_copy(
                update={
                    "draft_id": result.draft_id,
                    "thread_id": result.thread_id,
                    "drafted_at": datetime.now(),
                }
            )
        )
        created_count += 1
        console.print(f"Drafted {persisted.draft_id} -> {lead.company} ({lead.email})")

    counts = sheets.sync_all(repo)
    console.print(
        f"[bold green]Drafting complete[/bold green] | "
        f"created={created_count} | rejected={rejected_count} | synced={counts}"
    )


@app.command()
def followup(
    run_date_str: Annotated[
        str | None,
        typer.Option("--run-date", help="Override run date (YYYY-MM-DD)"),
    ] = None,
) -> None:
    """Run Milestone 5 separate followup LangGraph on tracked Gmail threads."""
    settings = get_settings()
    parsed_date = date.fromisoformat(run_date_str) if run_date_str else None
    state = run_followup_pipeline(run_date=parsed_date, settings=settings)
    console.print(
        f"[bold green]Followup {state.run_id} complete[/bold green] | "
        f"tracked={len(state.tracked_threads)} | "
        f"newly_sent={state.newly_sent_count} | "
        f"replied={state.replied_count} | "
        f"bounced={state.bounced_count} | "
        f"followup_drafts={len(state.followup_draft_ids)} | "
        f"sheets_synced={state.sheets_synced}"
    )
    for err in state.errors:
        console.print(f"  - [yellow]{err}[/yellow]")


@app.command()
def analytics() -> None:
    """Display Milestone 6 outreach metrics and score-threshold calibration report."""
    settings = get_settings()
    scoring_cfg = load_scoring_config(settings.config_dir)
    current_threshold = int(scoring_cfg.get("good_lead_threshold", 70))
    repo = LeadRepository(settings.db_path)
    report = compute_analytics_report(repo, current_threshold=current_threshold)

    console.print(
        f"[bold]Jobsy Analytics[/bold] | leads={report.total_leads} | "
        f"credits={report.credits_spent} (found={report.credits_found}, "
        f"waste={report.credit_waste_rate:.1%}) | "
        f"sent={report.sent_total} | reply_rate={report.reply_rate:.1%} | "
        f"bounce_rate={report.bounce_rate:.1%}"
    )
    table = Table(title="Outcome by Score Bucket")
    table.add_column("Score Bucket")
    table.add_column("Leads", justify="right")
    table.add_column("Sent", justify="right")
    table.add_column("Replied", justify="right")
    table.add_column("Bounced", justify="right")
    table.add_column("Reply Rate", justify="right")
    for bucket in report.score_buckets:
        table.add_row(
            bucket.bucket,
            str(bucket.total_leads),
            str(bucket.sent_count),
            str(bucket.replied_count),
            str(bucket.bounced_count),
            f"{bucket.reply_rate:.1%}",
        )
    console.print(table)
    console.print(
        f"[bold cyan]Calibration:[/bold cyan] threshold={report.recommended_threshold} "
        f"({report.recommendation_reason})"
    )


@app.command("salesql-login")
def salesql_login() -> None:
    """Sign in to SalesQL Free MCP via OAuth 2.1 + PKCE and save tokens locally."""
    settings = get_settings()
    console.print(f"Opening browser to authorize SalesQL MCP ({settings.salesql_mcp_url})...")
    run_salesql_oauth_login(
        mcp_url=settings.salesql_mcp_url,
        token_path=settings.salesql_token_path,
    )
    store = SalesQLOAuthTokenStore(settings.salesql_token_path)
    transport = SalesQLStreamableMCPTransport(
        token_provider=lambda force: store.get_access_token(force_refresh=force),
        mcp_url=settings.salesql_mcp_url,
    )
    status = SalesQLMCPClient(transport.call_tool).get_account_status()
    console.print(
        f"[bold green]SalesQL OAuth saved[/bold green] to {settings.salesql_token_path} | "
        f"plan={status.plan} | credits_remaining={status.credits_remaining} | "
        f"daily_limit={status.daily_limit}"
    )


@app.command()
def leads(
    min_score: Annotated[int, typer.Option(help="Filter leads with score >= min_score")] = 0,
    limit: Annotated[int, typer.Option(help="Max rows to display")] = 25,
) -> None:
    """Display stored leads sorted by score descending."""
    repo = LeadRepository(get_settings().db_path)
    rows = repo.list_leads(min_score=min_score, limit=limit)
    table = Table(title=f"Jobsy Leads (score >= {min_score})")
    table.add_column("ID", justify="right")
    table.add_column("Company")
    table.add_column("Founder")
    table.add_column("Location")
    table.add_column("Stage")
    table.add_column("Score", justify="right")
    table.add_column("Status")
    table.add_column("Sources", justify="right")

    for lead in rows:
        table.add_row(
            str(lead.id or ""),
            lead.company,
            lead.founder_name,
            lead.location,
            lead.stage,
            str(lead.score),
            lead.status.value,
            str(lead.founder_source_count),
        )
    console.print(table)


@app.command("export-csv")
def export_csv(
    output: Annotated[
        Path,
        typer.Option(help="Destination CSV path"),
    ] = Path("data/leads_export.csv"),
) -> None:
    """Export leads table to CSV."""
    repo = LeadRepository(get_settings().db_path)
    count = repo.export_leads_csv(output)
    console.print(f"Exported {count} leads to {output}")
