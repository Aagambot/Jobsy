"""Milestone 4 LangGraph pipeline: discovery -> budget -> enrich -> draft -> gmail_draft -> log."""

from __future__ import annotations

import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from jobsy.config import Settings, get_settings, load_scoring_config
from jobsy.db.repository import LeadRepository
from jobsy.discovery.extractor import StartupExtractorProtocol
from jobsy.drafting.drafter import (
    LLMPersonalizationGenerator,
    OfflinePersonalizationGenerator,
    PersonalizationGeneratorProtocol,
    compose_email_draft,
    fetch_company_site_text,
)
from jobsy.drafting.validator import validate_email_draft
from jobsy.enrichment.salesql import EnrichmentClientProtocol, build_enrichment_client
from jobsy.enrichment.service import enrich_leads, fetch_live_account_status
from jobsy.graph.budget import (
    compute_daily_budget,
    next_widen_params,
    select_leads_with_backlog,
)
from jobsy.graph.common import (
    ArticleFetcher,
    ProgressCallback,
    discover_and_extract,
    make_fixture_fetcher,
)
from jobsy.integrations.gmail import GmailClientProtocol, build_gmail_client
from jobsy.integrations.sheets import SheetsSyncProtocol, build_sheets_sync
from jobsy.llm.factory import build_chat_model
from jobsy.models import EmailDraft, Lead, M4GraphState
from jobsy.scoring.scorer import score_lead


def build_m4_graph(
    repo: LeadRepository,
    *,
    extractor: StartupExtractorProtocol | None = None,
    article_fetcher: ArticleFetcher | None = None,
    enrichment_client: EnrichmentClientProtocol | None = None,
    draft_generator: PersonalizationGeneratorProtocol | None = None,
    gmail_client: GmailClientProtocol | None = None,
    sheets_sync: SheetsSyncProtocol | None = None,
    fetch_site_context: bool = True,
    scoring_config: dict[str, Any] | None = None,
    settings: Settings | None = None,
    checkpointer: Any = None,
    progress_fn: ProgressCallback | None = None,
) -> Any:
    """Construct and compile the full Milestone 4 outreach LangGraph."""
    cfg = settings or get_settings()
    resolved_scoring = scoring_config or load_scoring_config(cfg.config_dir)
    good_threshold = int(resolved_scoring.get("good_lead_threshold", 70))
    active_enrichment = enrichment_client or build_enrichment_client(cfg)
    active_gmail = gmail_client or build_gmail_client(cfg)
    active_sheets = sheets_sync or build_sheets_sync(cfg)

    def _resolve_draft_generator(offline: bool) -> PersonalizationGeneratorProtocol:
        if draft_generator is not None:
            return draft_generator
        if offline:
            return OfflinePersonalizationGenerator()
        return LLMPersonalizationGenerator(build_chat_model(cfg))

    def load_context(state: M4GraphState) -> dict[str, Any]:
        run_id = state.run_id or f"m4-{state.run_date.isoformat()}-{uuid.uuid4().hex[:8]}"
        known_keys = repo.get_dedupe_keys()
        used = repo.get_credits_used_this_month(state.run_date)
        credits_left = max(0, cfg.monthly_credit_limit - used)
        errors: list[str] = []
        status, status_err = fetch_live_account_status(active_enrichment)
        if status_err:
            errors.append(status_err)
        elif status and status.credits_remaining is not None:
            credits_left = min(credits_left, max(0, status.credits_remaining))
        backlog = repo.get_backlog_leads(min_score=good_threshold)
        seen_urls = set() if state.offline_fixture else repo.get_processed_article_urls()
        if progress_fn:
            progress_fn(
                f"[load_context] credits_left={credits_left} | "
                f"backlog={len(backlog)} | cached_urls={len(seen_urls)}"
            )
        return {
            "run_id": run_id,
            "known_dedupe_keys": known_keys,
            "seen_article_urls": seen_urls,
            "credits_left": credits_left,
            "backlog": backlog,
            "errors": errors,
        }

    def discover(state: M4GraphState) -> dict[str, Any]:
        raw_articles, corroborated, updated_seen, errors = discover_and_extract(
            repo=repo,
            cfg=cfg,
            scope=state.scope,
            lookback_days=state.lookback_days,
            widen_count=state.widen_count,
            offline_fixture=state.offline_fixture,
            seen_article_urls=state.seen_article_urls,
            extractor_override=extractor,
            article_fetcher=article_fetcher,
            progress_fn=progress_fn,
        )
        return {
            "raw_articles": raw_articles,
            "extracted_leads": corroborated,
            "seen_article_urls": updated_seen,
            "errors": errors,
        }

    def dedupe(state: M4GraphState) -> dict[str, Any]:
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

    def score(state: M4GraphState) -> dict[str, Any]:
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

    def compute_budget(state: M4GraphState) -> dict[str, Any]:
        budget = compute_daily_budget(
            state.credits_left,
            state.run_date,
            daily_cap=cfg.daily_cap,
            reserve_day=cfg.reserve_day,
            reserve_credits=cfg.reserve_credits,
        )
        return {"budget": budget}

    def select(state: M4GraphState) -> dict[str, Any]:
        assert state.budget is not None
        combined_by_key: dict[str, Lead] = {}
        for lead in [*state.backlog, *state.good_leads_new]:
            key = repo.make_name_key(lead.domain, lead.founder_name)
            if key not in combined_by_key:
                combined_by_key[key] = lead

        excluded = repo.get_contacted_domains() if cfg.one_lead_per_company else set()
        selected, remaining_backlog = select_leads_with_backlog(
            list(combined_by_key.values()),
            state.budget,
            good_threshold=good_threshold,
            reserve_min_score=cfg.reserve_min_score,
            excluded_domains=excluded,
            one_per_domain=cfg.one_lead_per_company,
        )
        return {
            "selected": selected,
            "remaining_backlog": remaining_backlog,
        }

    def route(state: M4GraphState) -> Literal["widen", "persist_selection"]:
        if state.budget is None or state.budget.total_budget <= 0:
            return "persist_selection"
        if len(state.selected) < state.budget.total_budget and state.widen_count < state.max_widens:
            return "widen"
        return "persist_selection"

    def widen(state: M4GraphState) -> dict[str, Any]:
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

    def persist_selection(state: M4GraphState) -> dict[str, Any]:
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

    def enrich(state: M4GraphState) -> dict[str, Any]:
        if progress_fn:
            progress_fn(f"[enrich] enriching {len(state.selected)} selected lead(s)...")
        batch = enrich_leads(
            repo,
            state.selected,
            run_date=state.run_date,
            client=active_enrichment,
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

    def draft(state: M4GraphState) -> dict[str, Any]:
        generator = _resolve_draft_generator(state.offline_fixture)
        ready_leads = repo.get_leads_ready_for_drafting(one_per_domain=cfg.one_lead_per_company)
        if progress_fn:
            progress_fn(f"[draft] drafting {len(ready_leads)} email(s)...")
        valid_drafts: list[EmailDraft] = []
        rejected: list[str] = []
        errors: list[str] = []

        for lead in ready_leads:
            site_text = ""
            if fetch_site_context and not state.offline_fixture:
                site_text = fetch_company_site_text(lead.domain)
            try:
                candidate, source_text = compose_email_draft(
                    lead,
                    settings=cfg,
                    generator=generator,
                    site_text=site_text,
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Draft generation failed for {lead.company}: {exc}")
                continue

            validation = validate_email_draft(
                candidate,
                lead,
                source_text=source_text,
                max_words=cfg.max_draft_words,
                require_citations=not state.offline_fixture,
            )
            if not validation.is_valid:
                msg = f"Rejected draft for {lead.company} ({lead.founder_name}): " + "; ".join(
                    validation.errors
                )
                rejected.append(msg)
                errors.append(msg)
                continue

            valid_drafts.append(candidate)

        return {
            "drafted_emails": valid_drafts,
            "rejected_drafts": rejected,
            "errors": errors,
        }

    def gmail_draft(state: M4GraphState) -> dict[str, Any]:
        if progress_fn and state.drafted_emails:
            progress_fn(f"[gmail_draft] creating {len(state.drafted_emails)} Gmail draft(s)...")
        saved_drafts: list[EmailDraft] = []
        gmail_ids: list[str] = []
        errors: list[str] = []
        attachment = cfg.resume_path if cfg.resume_path.is_file() else None

        for email_draft in state.drafted_emails:
            try:
                result = active_gmail.create_draft(
                    to_email=email_draft.to_email,
                    subject=email_draft.subject,
                    body=email_draft.body,
                    label_name=cfg.gmail_draft_label,
                    attachment_path=attachment,
                )
                enriched_draft = email_draft.model_copy(
                    update={
                        "draft_id": result.draft_id,
                        "thread_id": result.thread_id,
                        "drafted_at": datetime.now(),
                    }
                )
                persisted = repo.save_email_draft(enriched_draft)
                saved_drafts.append(persisted)
                gmail_ids.append(result.draft_id)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Gmail draft creation failed for {email_draft.to_email}: {exc}")

        return {
            "drafted_emails": saved_drafts,
            "gmail_draft_ids": gmail_ids,
            "errors": errors,
        }

    def log_run(state: M4GraphState) -> dict[str, Any]:
        errors: list[str] = []
        synced = False
        try:
            active_sheets.sync_all(repo)
            synced = True
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Sheets sync failed: {exc}")

        repo.record_run_log(
            run_id=state.run_id,
            run_date=state.run_date,
            scope=state.scope,
            discovered_count=len(state.good_leads_new) + len(state.skipped_leads),
            deduped_count=len(state.good_leads_new) + len(state.skipped_leads),
            good_leads_count=len(state.good_leads_new),
            errors=[*state.errors, *errors],
        )
        return {
            "sheets_synced": synced,
            "errors": errors,
        }

    builder = StateGraph(M4GraphState)
    builder.add_node("load_context", load_context)
    builder.add_node("discover", discover)
    builder.add_node("dedupe", dedupe)
    builder.add_node("score", score)
    builder.add_node("compute_budget", compute_budget)
    builder.add_node("select", select)
    builder.add_node("widen", widen)
    builder.add_node("persist_selection", persist_selection)
    builder.add_node("enrich", enrich)
    builder.add_node("draft", draft)
    builder.add_node("gmail_draft", gmail_draft)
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
    builder.add_edge("enrich", "draft")
    builder.add_edge("draft", "gmail_draft")
    builder.add_edge("gmail_draft", "log_run")
    builder.add_edge("log_run", END)

    return builder.compile(checkpointer=checkpointer)


def run_m4_pipeline(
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
    draft_generator: PersonalizationGeneratorProtocol | None = None,
    gmail_client: GmailClientProtocol | None = None,
    sheets_sync: SheetsSyncProtocol | None = None,
    fetch_site_context: bool = True,
    progress_fn: ProgressCallback | None = None,
) -> M4GraphState:
    """Run the full Milestone 4 end-to-end outreach pipeline."""
    cfg = settings or get_settings()
    if offline_fixture:
        cfg = cfg.model_copy(update={"dry_run": True})
    repo = LeadRepository(cfg.db_path)
    target_date = run_date or date.today()
    run_id = f"m4-{target_date.isoformat()}-{uuid.uuid4().hex[:8]}"

    resolved_fetcher = article_fetcher
    if offline_fixture and resolved_fetcher is None:
        resolved_fetcher = make_fixture_fetcher(fixture_path)

    checkpoint_path = Path(cfg.checkpoint_db_path)
    if str(checkpoint_path) != ":memory:":
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    with SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        graph = build_m4_graph(
            repo,
            extractor=extractor,
            article_fetcher=resolved_fetcher,
            enrichment_client=enrichment_client,
            draft_generator=draft_generator,
            gmail_client=gmail_client,
            sheets_sync=sheets_sync,
            fetch_site_context=fetch_site_context,
            settings=cfg,
            checkpointer=saver,
            progress_fn=progress_fn,
        )
        initial_state = M4GraphState(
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
        return M4GraphState.model_validate(raw_result)
