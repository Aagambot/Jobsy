"""Typer CLI entrypoint for Jobsy."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from jobsy.config import get_settings
from jobsy.db.repository import LeadRepository
from jobsy.graph.m1_pipeline import run_m1_pipeline
from jobsy.graph.m2_pipeline import run_m2_pipeline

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
            help="Run M2 using local RSS fixture & deterministic extractor",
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
    """Run Milestone 2 adaptive discovery, budget calculation, and backlog selection."""
    settings = get_settings()
    parsed_date = date.fromisoformat(run_date_str) if run_date_str else None
    final_state = run_m2_pipeline(
        scope=scope,
        lookback_days=lookback_days,
        offline_fixture=offline_fixture,
        fixture_path=fixture_path,
        run_date=parsed_date,
        settings=settings,
    )

    budget_total = final_state.budget.total_budget if final_state.budget else 0
    console.print(
        f"[bold green]Run {final_state.run_id} complete[/bold green] | "
        f"scope={final_state.scope} | "
        f"widen_count={final_state.widen_count} | "
        f"budget={budget_total} | "
        f"selected={len(final_state.selected)} | "
        f"backlog={len(final_state.remaining_backlog)} | "
        f"skipped={len(final_state.skipped_leads)}"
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
