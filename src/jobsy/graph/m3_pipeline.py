"""Milestone 3 LangGraph pipeline: adaptive discovery + selection + SalesQL enrichment."""

from __future__ import annotations

import uuid
from datetime import date
from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from jobsy.config import Settings, get_settings, load_scoring_config
from jobsy.db.repository import LeadRepository
from jobsy.discovery.extractor import StartupExtractorProtocol, extracted_to_leads
from jobsy.discovery.search import corroborate_founder_sources
from jobsy.enrichment.salesql import EnrichmentClientProtocol, build_enrichment_client
from jobsy.enrichment.service import enrich_leads, fetch_live_account_status
from jobsy.graph.budget import (
    compute_daily_budget,
    next_widen_params,
    select_leads_with_backlog,
)
from jobsy.graph.common import (
    ArticleFetcher,
    default_article_fetcher,
    make_fixture_fetcher,
    resolve_extractor,
)
from jobsy.models import Lead, M3GraphState
from jobsy.scoring.scorer import score_lead


def build_m3_graph(
    repo: LeadRepository,
    *,
    extractor: StartupExtractorProtocol | None = None,
    article_fetcher: ArticleFetcher | None = None,
    enrichment_client: EnrichmentClientProtocol | None = None,
    scoring_config: dict[str, Any] | None = None,
    settings: Settings | None = None,
    checkpointer: Any = None,
) -> Any:
    """Construct and compile the Milestone 3 LangGraph workflow."""
    cfg = settings or get_settings()
    resolved_scoring = scoring_config or load_scoring_config(cfg.config_dir)
    good_threshold = int(resolved_scoring.get("good_lead_threshold", 70))
    active_enrichment_client = enrichment_client or build_enrichment_client(cfg)

    def load_context(state: M3GraphState) -> dict[str, Any]:
        run_id = state.run_id or f"m3-{state.run_date.isoformat()}-{uuid.uuid4().hex[:8]}"
        known_keys = repo.get_dedupe_keys()
        used = repo.get_credits_used_this_month(state.run_date)
        credits_left = max(0, cfg.monthly_credit_limit - used)
        errors: list[str] = []
        status, status_err = fetch_live_account_status(active_enrichment_client)
        if status_err:
            errors.append(status_err)
        elif status and status.credits_remaining is not None:
            credits_left = min(credits_left, max(0, status.credits_remaining))
        backlog = repo.get_backlog_leads(min_score=good_threshold)
        return {
            "run_id": run_id,
            "known_dedupe_keys": known_keys,
            "credits_left": credits_left,
            "backlog": backlog,
            "errors": errors,
        }

    def discover(state: M3GraphState) -> dict[str, Any]:
        errors: list[str] = []
        if article_fetcher is not None:
            raw_articles, fetch_errors = article_fetcher(state.scope, state.lookback_days)
        else:
            raw_articles, fetch_errors = default_article_fetcher(
                state.scope,
                state.lookback_days,
                tavily_api_key=cfg.tavily_api_key,
            )
        errors.extend(fetch_errors)

        active_extractor = resolve_extractor(
            cfg,
            offline=state.offline_fixture,
            override=extractor,
        )
        extracted_leads: list[Lead] = []
        for article in raw_articles:
            try:
                extracted = active_extractor.extract(article)
                if extracted is not None:
                    extracted_leads.extend(extracted_to_leads(extracted))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Extraction failed for {article.url}: {exc}")

        corroborated = corroborate_founder_sources(extracted_leads, raw_articles)
        return {
            "raw_articles": raw_articles,
            "extracted_leads": corroborated,
            "errors": errors,
        }

    def dedupe(state: M3GraphState) -> dict[str, Any]:
        seen = set(state.known_dedupe_keys)
        deduped: list[Lead] = []
        skipped = state.skipped_duplicates

        for lead in state.extracted_leads:
            name_key = repo.make_name_key(lead.domain, lead.founder_name)
            li_key = repo.make_linkedin_key(lead.domain, lead.founder_linkedin_url)

            if name_key in seen or (li_key is not None and li_key in seen):
                skipped += 1
                continue

            seen.add(name_key)
            if li_key is not None:
                seen.add(li_key)
            deduped.append(lead)

        return {
            "known_dedupe_keys": seen,
            "deduped_leads": deduped,
            "skipped_duplicates": skipped,
        }

    def score(state: M3GraphState) -> dict[str, Any]:
        new_good = list(state.good_leads_new)
        new_skipped = list(state.skipped_leads)

        for lead in state.deduped_leads:
            scored = score_lead(
                lead,
                reference_date=state.run_date,
                scoring_config=resolved_scoring,
            )
            if scored.score >= good_threshold:
                new_good.append(scored)
            else:
                new_skipped.append(scored)

        return {
            "good_leads_new": new_good,
            "skipped_leads": new_skipped,
        }

    def compute_budget(state: M3GraphState) -> dict[str, Any]:
        budget = compute_daily_budget(
            state.credits_left,
            state.run_date,
            daily_cap=cfg.daily_cap,
            reserve_day=cfg.reserve_day,
            reserve_credits=cfg.reserve_credits,
        )
        return {"budget": budget}

    def select(state: M3GraphState) -> dict[str, Any]:
        assert state.budget is not None
        combined_by_key: dict[str, Lead] = {}
        for lead in [*state.backlog, *state.good_leads_new]:
            key = repo.make_name_key(lead.domain, lead.founder_name)
            if key not in combined_by_key:
                combined_by_key[key] = lead

        selected, remaining_backlog = select_leads_with_backlog(
            list(combined_by_key.values()),
            state.budget,
            good_threshold=good_threshold,
            reserve_min_score=cfg.reserve_min_score,
        )
        return {
            "selected": selected,
            "remaining_backlog": remaining_backlog,
        }

    def route(state: M3GraphState) -> Literal["widen", "persist_selection"]:
        if state.budget is None or state.budget.total_budget <= 0:
            return "persist_selection"
        if len(state.selected) < state.budget.total_budget and state.widen_count < state.max_widens:
            return "widen"
        return "persist_selection"

    def widen(state: M3GraphState) -> dict[str, Any]:
        next_count, next_scope, next_days = next_widen_params(
            state.widen_count,
            state.scope,
            state.lookback_days,
        )
        return {
            "widen_count": next_count,
            "scope": next_scope,
            "lookback_days": next_days,
            "raw_articles": [],
            "extracted_leads": [],
            "deduped_leads": [],
        }

    def persist_selection(state: M3GraphState) -> dict[str, Any]:
        persisted = repo.save_selection_results(
            selected=state.selected,
            backlog=state.remaining_backlog,
            skipped=state.skipped_leads,
        )
        selected_hydrated = repo.get_selected_leads_for_enrichment(state.run_date)
        return {
            "persisted_count": persisted,
            "selected": selected_hydrated,
        }

    def enrich(state: M3GraphState) -> dict[str, Any]:
        batch = enrich_leads(
            repo,
            state.selected,
            run_date=state.run_date,
            client=active_enrichment_client,
            settings=cfg,
        )
        used = repo.get_credits_used_this_month(state.run_date)
        return {
            "enriched_leads": batch.enriched_leads,
            "no_email_leads": batch.no_email_leads,
            "held_unverified_leads": batch.held_unverified_leads,
            "credits_spent_this_run": batch.credits_spent,
            "credits_left": max(0, cfg.monthly_credit_limit - used),
            "errors": batch.errors,
        }

    def log_run(state: M3GraphState) -> dict[str, Any]:
        repo.record_run_log(
            run_id=state.run_id,
            run_date=state.run_date,
            scope=state.scope,
            discovered_count=len(state.good_leads_new) + len(state.skipped_leads),
            deduped_count=len(state.good_leads_new) + len(state.skipped_leads),
            good_leads_count=len(state.good_leads_new),
            errors=state.errors,
        )
        return {}

    builder = StateGraph(M3GraphState)
    builder.add_node("load_context", load_context)
    builder.add_node("discover", discover)
    builder.add_node("dedupe", dedupe)
    builder.add_node("score", score)
    builder.add_node("compute_budget", compute_budget)
    builder.add_node("select", select)
    builder.add_node("widen", widen)
    builder.add_node("persist_selection", persist_selection)
    builder.add_node("enrich", enrich)
    builder.add_node("log_run", log_run)

    builder.add_edge(START, "load_context")
    builder.add_edge("load_context", "discover")
    builder.add_edge("discover", "dedupe")
    builder.add_edge("dedupe", "score")
    builder.add_edge("score", "compute_budget")
    builder.add_edge("compute_budget", "select")
    builder.add_conditional_edges(
        "select",
        route,
        {"widen": "widen", "persist_selection": "persist_selection"},
    )
    builder.add_edge("widen", "discover")
    builder.add_edge("persist_selection", "enrich")
    builder.add_edge("enrich", "log_run")
    builder.add_edge("log_run", END)

    return builder.compile(checkpointer=checkpointer)


def run_m3_pipeline(
    *,
    scope: str = "mumbai",
    lookback_days: int = 30,
    offline_fixture: bool = False,
    fixture_path: Path | None = None,
    run_date: date | None = None,
    settings: Settings | None = None,
    extractor: StartupExtractorProtocol | None = None,
    article_fetcher: ArticleFetcher | None = None,
    enrichment_client: EnrichmentClientProtocol | None = None,
) -> M3GraphState:
    """Run the Milestone 3 pipeline (discovery + budget + selection + SalesQL enrichment)."""
    cfg = settings or get_settings()
    if offline_fixture:
        cfg = cfg.model_copy(update={"dry_run": True})
    repo = LeadRepository(cfg.db_path)
    target_date = run_date or date.today()
    run_id = f"m3-{target_date.isoformat()}-{uuid.uuid4().hex[:8]}"

    resolved_fetcher = article_fetcher
    if offline_fixture and resolved_fetcher is None:
        resolved_fetcher = make_fixture_fetcher(fixture_path)

    checkpoint_path = Path(cfg.checkpoint_db_path)
    if str(checkpoint_path) != ":memory:":
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    with SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        graph = build_m3_graph(
            repo,
            extractor=extractor,
            article_fetcher=resolved_fetcher,
            enrichment_client=enrichment_client,
            settings=cfg,
            checkpointer=saver,
        )
        initial_state = M3GraphState(
            run_id=run_id,
            run_date=target_date,
            scope=scope,
            lookback_days=lookback_days,
            offline_fixture=offline_fixture,
        )
        raw_result = graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": run_id}},
        )
        return M3GraphState.model_validate(raw_result)
