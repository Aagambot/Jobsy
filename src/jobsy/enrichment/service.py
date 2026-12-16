"""Enrichment orchestration enforcing credit ledger caps, cooldowns, pacing, and 2-source gate."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

from jobsy.config import Settings
from jobsy.db.repository import LeadRepository
from jobsy.enrichment.salesql import (
    EnrichmentClientProtocol,
    SalesQLError,
    SalesQLRateLimitError,
)
from jobsy.models import Lead, LeadStatus, SalesQLAccountStatus


@dataclass
class EnrichmentBatchSummary:
    """Result summary for an enrichment batch."""

    enriched_leads: list[Lead] = field(default_factory=list)
    no_email_leads: list[Lead] = field(default_factory=list)
    held_unverified_leads: list[Lead] = field(default_factory=list)
    credits_spent: int = 0
    account_status: SalesQLAccountStatus | None = None
    errors: list[str] = field(default_factory=list)


def fetch_live_account_status(
    client: EnrichmentClientProtocol,
) -> tuple[SalesQLAccountStatus | None, str | None]:
    """Query `get_account_status` if supported by client (costs 0 credits)."""
    status_fn = getattr(client, "get_account_status", None)
    if not callable(status_fn):
        return None, None
    try:
        return status_fn(), None
    except SalesQLError as exc:
        return None, f"SalesQL get_account_status failed: {exc}"


def enrich_leads(
    repo: LeadRepository,
    leads: list[Lead],
    *,
    run_date: date,
    client: EnrichmentClientProtocol,
    settings: Settings,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> EnrichmentBatchSummary:
    """Enrich leads with pre-call reservation, live quota sync, pacing, and 2-source gate."""
    summary = EnrichmentBatchSummary()

    status, status_err = fetch_live_account_status(client)
    summary.account_status = status
    if status_err:
        summary.errors.append(status_err)

    used_month = repo.get_credits_used_this_month(run_date)
    effective_monthly_limit = settings.monthly_credit_limit
    if status and status.credits_remaining is not None:
        effective_monthly_limit = min(
            settings.monthly_credit_limit,
            used_month + max(0, status.credits_remaining),
        )

    used_today = repo.get_daily_requests_used(run_date)
    effective_daily_limit = settings.salesql_daily_limit
    if status and status.daily_remaining is not None:
        effective_daily_limit = min(
            settings.salesql_daily_limit,
            used_today + max(0, status.daily_remaining),
        )

    enriched_domains: set[str] = set()
    if settings.one_lead_per_company:
        with repo._connect() as conn:  # noqa: SLF001
            rows = conn.execute(
                "SELECT DISTINCT domain FROM leads WHERE email IS NOT NULL AND email != ''"
            ).fetchall()
        enriched_domains = {str(r["domain"]).strip().lower() for r in rows if r["domain"]}

    performed_lookup = False
    for lead in leads:
        saved, _ = repo.upsert_lead(lead)
        if saved.id is None:
            continue

        domain_key = saved.domain.strip().lower()
        if saved.email:
            summary.enriched_leads.append(saved)
            if domain_key:
                enriched_domains.add(domain_key)
            continue

        if settings.one_lead_per_company and domain_key and domain_key in enriched_domains:
            repo.save_selection_results(selected=[], backlog=[], skipped=[saved])
            continue

        if settings.require_two_source_founder and saved.founder_source_count < 2:
            repo.save_selection_results(selected=[], backlog=[saved], skipped=[])
            held = saved.model_copy(update={"status": LeadStatus.QUEUED})
            summary.held_unverified_leads.append(held)
            continue

        ledger_id = repo.reserve_credit(
            saved.id,
            run_date,
            monthly_limit=effective_monthly_limit,
            daily_limit=effective_daily_limit,
        )
        if ledger_id is None:
            if repo.get_credits_used_this_month(run_date) >= effective_monthly_limit:
                summary.errors.append(
                    f"Monthly SalesQL credit cap ({effective_monthly_limit}) reached; "
                    f"halting enrichment before {saved.company}."
                )
                break
            if repo.get_daily_requests_used(run_date) >= effective_daily_limit:
                summary.errors.append(
                    f"Daily SalesQL limit ({effective_daily_limit}) reached; "
                    f"halting enrichment before {saved.company}."
                )
                break
            continue

        if performed_lookup and settings.salesql_request_delay_seconds > 0:
            sleep_fn(settings.salesql_request_delay_seconds)
        performed_lookup = True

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

        summary.credits_spent += result.credits_consumed
        updated = repo.finalize_credit(
            ledger_id,
            saved.id,
            email=result.email,
            founder_linkedin_url=result.founder_linkedin_url,
            run_date=run_date,
            cooldown_days=settings.no_email_cooldown_days,
            credits_consumed=result.credits_consumed,
        )
        if updated.email:
            summary.enriched_leads.append(updated)
            if domain_key:
                enriched_domains.add(domain_key)
        else:
            summary.no_email_leads.append(updated)

    return summary
