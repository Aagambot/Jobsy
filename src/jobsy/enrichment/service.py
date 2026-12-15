"""Enrichment orchestration enforcing credit ledger caps, cooldowns, and 2-source gate."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from jobsy.config import Settings
from jobsy.db.repository import LeadRepository
from jobsy.enrichment.salesql import (
    EnrichmentClientProtocol,
    SalesQLError,
    SalesQLRateLimitError,
)
from jobsy.models import Lead, LeadStatus


@dataclass
class EnrichmentBatchSummary:
    """Result summary for an enrichment batch."""

    enriched_leads: list[Lead] = field(default_factory=list)
    no_email_leads: list[Lead] = field(default_factory=list)
    held_unverified_leads: list[Lead] = field(default_factory=list)
    credits_spent: int = 0
    errors: list[str] = field(default_factory=list)


def enrich_leads(
    repo: LeadRepository,
    leads: list[Lead],
    *,
    run_date: date,
    client: EnrichmentClientProtocol,
    settings: Settings,
) -> EnrichmentBatchSummary:
    """Enrich selected leads with pre-call credit reservation and 2-source founder gate."""
    summary = EnrichmentBatchSummary()

    for lead in leads:
        saved, _ = repo.upsert_lead(lead)
        if saved.id is None:
            continue

        if saved.email:
            summary.enriched_leads.append(saved)
            continue

        if settings.require_two_source_founder and saved.founder_source_count < 2:
            repo.save_selection_results(selected=[], backlog=[saved], skipped=[])
            held = saved.model_copy(update={"status": LeadStatus.QUEUED})
            summary.held_unverified_leads.append(held)
            continue

        ledger_id = repo.reserve_credit(
            saved.id,
            run_date,
            monthly_limit=settings.monthly_credit_limit,
            daily_limit=settings.salesql_daily_limit,
        )
        if ledger_id is None:
            if repo.get_credits_used_this_month(run_date) >= settings.monthly_credit_limit:
                summary.errors.append(
                    f"Monthly SalesQL credit cap ({settings.monthly_credit_limit}) reached; "
                    f"halting enrichment before {saved.company}."
                )
                break
            if repo.get_credits_used_on_date(run_date) >= settings.salesql_daily_limit:
                summary.errors.append(
                    f"Daily SalesQL limit ({settings.salesql_daily_limit}) reached; "
                    f"halting enrichment before {saved.company}."
                )
                break
            continue

        try:
            result = client.lookup_email(saved)
        except SalesQLRateLimitError as exc:
            summary.errors.append(f"SalesQL rate limit hit on {saved.company}: {exc}")
            summary.credits_spent += 1
            break
        except SalesQLError as exc:
            summary.errors.append(f"SalesQL error on {saved.company}: {exc}")
            summary.credits_spent += 1
            continue

        summary.credits_spent += 1
        updated = repo.finalize_credit(
            ledger_id,
            saved.id,
            email=result.email,
            founder_linkedin_url=result.founder_linkedin_url,
            run_date=run_date,
            cooldown_days=settings.no_email_cooldown_days,
        )
        if updated.email:
            summary.enriched_leads.append(updated)
        else:
            summary.no_email_leads.append(updated)

    return summary
