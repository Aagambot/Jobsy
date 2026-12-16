"""FR4 dynamic budget formula, day-20 credit reserve, selection, and FR5 widening rules."""

from __future__ import annotations

import calendar
import math
from datetime import date, datetime

from jobsy.models import BudgetAllocation, Lead, LeadStatus

_SCOPE_ORDER = ("mumbai", "maharashtra", "india")


def days_left_in_month(run_date: date) -> int:
    """Return inclusive remaining days in run_date's calendar month (>= 1)."""
    last_day = calendar.monthrange(run_date.year, run_date.month)[1]
    return max(1, last_day - run_date.day + 1)


def compute_daily_budget(
    credits_left: int,
    run_date: date,
    *,
    daily_cap: int = 15,
    reserve_day: int = 20,
    reserve_credits: int = 10,
) -> BudgetAllocation:
    """Compute today's outreach budget per FR4.

    Formula:
        budget_today = min(DAILY_CAP, credits_left, ceil(2 * credits_left / days_left_in_month))

    Reserve policy:
        - Before `reserve_day` (day < 20): protect `reserve_credits` so early-month
          runs cannot starve late-month leads.
        - From `reserve_day` onward (day >= 20): reserved credits unlock ONLY for
          exceptional leads (`score >= 90`).
    """
    remaining = max(0, credits_left)
    days_left = days_left_in_month(run_date)

    if remaining == 0:
        return BudgetAllocation(
            run_date=run_date,
            credits_left=0,
            days_left_in_month=days_left,
            total_budget=0,
            normal_budget=0,
            exceptional_budget=0,
            reserve_active=False,
        )

    raw_budget = min(daily_cap, remaining, math.ceil(2 * remaining / days_left))
    non_reserve_credits = max(0, remaining - reserve_credits)

    if run_date.day < reserve_day:
        capped_total = min(raw_budget, non_reserve_credits)
        return BudgetAllocation(
            run_date=run_date,
            credits_left=remaining,
            days_left_in_month=days_left,
            total_budget=capped_total,
            normal_budget=capped_total,
            exceptional_budget=capped_total,
            reserve_active=remaining <= reserve_credits,
        )

    normal_budget = min(raw_budget, non_reserve_credits)
    return BudgetAllocation(
        run_date=run_date,
        credits_left=remaining,
        days_left_in_month=days_left,
        total_budget=raw_budget,
        normal_budget=normal_budget,
        exceptional_budget=raw_budget,
        reserve_active=normal_budget < raw_budget,
    )


def _lead_sort_key(lead: Lead) -> tuple[int, int, float, int]:
    """Sort by score DESC, funding recency DESC, older backlog first, ID ASC."""
    funding_ord = lead.funding_date.toordinal() if lead.funding_date else 0
    created_ts = (
        lead.created_at.timestamp() if isinstance(lead.created_at, datetime) else float("inf")
    )
    return (-lead.score, -funding_ord, created_ts, lead.id or 0)


def select_leads_with_backlog(
    candidates: list[Lead],
    budget: BudgetAllocation,
    *,
    good_threshold: int = 70,
    reserve_min_score: int = 90,
    excluded_domains: set[str] | None = None,
    one_per_domain: bool = True,
) -> tuple[list[Lead], list[Lead]]:
    """Select up to `budget.total_budget` good leads, enforcing reserve & 1-per-company cap.

    Returns (selected_leads, remaining_backlog_leads).
    """
    good_candidates = [lead for lead in candidates if lead.score >= good_threshold]
    ordered = sorted(good_candidates, key=_lead_sort_key)

    selected: list[Lead] = []
    remaining_backlog: list[Lead] = []
    seen_domains = {d.lower() for d in (excluded_domains or set()) if d}
    normal_used = 0

    for lead in ordered:
        domain_key = lead.domain.strip().lower()
        if one_per_domain and domain_key and domain_key in seen_domains:
            remaining_backlog.append(lead.model_copy(update={"status": LeadStatus.QUEUED}))
            continue

        if len(selected) >= budget.total_budget:
            remaining_backlog.append(lead.model_copy(update={"status": LeadStatus.QUEUED}))
            continue

        if lead.score >= reserve_min_score:
            selected.append(lead.model_copy(update={"status": LeadStatus.SELECTED}))
            if domain_key:
                seen_domains.add(domain_key)
            continue

        if normal_used < budget.normal_budget:
            normal_used += 1
            selected.append(lead.model_copy(update={"status": LeadStatus.SELECTED}))
            if domain_key:
                seen_domains.add(domain_key)
        else:
            remaining_backlog.append(lead.model_copy(update={"status": LeadStatus.QUEUED}))

    return selected, remaining_backlog


def next_widen_params(
    widen_count: int,
    current_scope: str,
    current_lookback_days: int,
) -> tuple[int, str, int]:
    """Advance adaptive discovery scope and lookback window for FR5."""
    next_count = widen_count + 1
    norm_scope = current_scope.strip().lower()
    if norm_scope == "mumbai":
        next_scope = "maharashtra"
        next_days = max(current_lookback_days, 60)
    elif norm_scope == "maharashtra":
        next_scope = "india"
        next_days = max(current_lookback_days, 90)
    else:
        idx = min(len(_SCOPE_ORDER) - 1, next_count)
        next_scope = _SCOPE_ORDER[idx]
        next_days = max(current_lookback_days, 90 + (next_count - 1) * 30)
    return next_count, next_scope, next_days
