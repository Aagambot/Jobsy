"""Milestone 1 LangGraph pipeline: load_context -> discover -> dedupe -> score -> persist_leads."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from jobsy.config import Settings, get_settings, load_scoring_config
from jobsy.db.repository import LeadRepository
from jobsy.discovery.extractor import (
    FixtureStartupExtractor,
    LLMStartupExtractor,
    StartupExtractorProtocol,
    extracted_to_leads,
)
from jobsy.discovery.rss import fetch_rss_feeds
from jobsy.discovery.search import corroborate_founder_sources, discover_via_search
from jobsy.llm.factory import build_chat_model
from jobsy.models import Lead, M1GraphState, RawArticle
from jobsy.scoring.scorer import score_lead

ArticleFetcher = Callable[[str, int], tuple[list[RawArticle], list[str]]]


def _default_article_fetcher(
    scope: str,
    lookback_days: int,
    *,
    tavily_api_key: str = "",
) -> tuple[list[RawArticle], list[str]]:
    rss_articles, rss_errors = fetch_rss_feeds(lookback_days=lookback_days)
    search_articles, search_errors = discover_via_search(
        scope,
        tavily_api_key=tavily_api_key,
        lookback_days=lookback_days,
    )
    seen_urls: set[str] = set()
    merged: list[RawArticle] = []
    for item in [*rss_articles, *search_articles]:
        key = item.url.strip().rstrip("/")
        if key not in seen_urls:
            seen_urls.add(key)
            merged.append(item)
    return merged, [*rss_errors, *search_errors]


def build_m1_graph(
    repo: LeadRepository,
    *,
    extractor: StartupExtractorProtocol | None = None,
    article_fetcher: ArticleFetcher | None = None,
    scoring_config: dict[str, Any] | None = None,
    settings: Settings | None = None,
    checkpointer: Any = None,
) -> Any:
    """Construct and compile the Milestone 1 LangGraph workflow."""
    cfg = settings or get_settings()
    resolved_scoring = scoring_config or load_scoring_config(cfg.config_dir)

    def _resolve_extractor(offline: bool) -> StartupExtractorProtocol:
        if extractor is not None:
            return extractor
        if offline:
            return FixtureStartupExtractor()
        return LLMStartupExtractor(build_chat_model(cfg))

    def load_context(state: M1GraphState) -> dict[str, Any]:
        run_id = state.run_id or f"m1-{state.run_date.isoformat()}-{uuid.uuid4().hex[:8]}"
        known_keys = repo.get_dedupe_keys()
        used = repo.get_credits_used_this_month(state.run_date)
        return {
            "run_id": run_id,
            "known_dedupe_keys": known_keys,
            "credits_left": max(0, 50 - used),
        }

    def discover(state: M1GraphState) -> dict[str, Any]:
        errors: list[str] = []
        if article_fetcher is not None:
            raw_articles, fetch_errors = article_fetcher(state.scope, state.lookback_days)
        else:
            raw_articles, fetch_errors = _default_article_fetcher(
                state.scope,
                state.lookback_days,
                tavily_api_key=cfg.tavily_api_key,
            )
        errors.extend(fetch_errors)

        active_extractor = _resolve_extractor(state.offline_fixture)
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

    def dedupe(state: M1GraphState) -> dict[str, Any]:
        seen = set(state.known_dedupe_keys)
        deduped: list[Lead] = []
        skipped = 0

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
            "deduped_leads": deduped,
            "skipped_duplicates": skipped,
        }

    def score(state: M1GraphState) -> dict[str, Any]:
        scored = [
            score_lead(
                lead,
                reference_date=state.run_date,
                scoring_config=resolved_scoring,
            )
            for lead in state.deduped_leads
        ]
        return {"scored_leads": scored}

    def persist_leads(state: M1GraphState) -> dict[str, Any]:
        persisted = 0
        good_count = 0
        threshold = int(resolved_scoring.get("good_lead_threshold", 70))
        for lead in state.scored_leads:
            _, created = repo.upsert_lead(lead)
            if created:
                persisted += 1
            if lead.score >= threshold:
                good_count += 1

        repo.record_run_log(
            run_id=state.run_id,
            run_date=state.run_date,
            scope=state.scope,
            discovered_count=len(state.extracted_leads),
            deduped_count=len(state.deduped_leads),
            good_leads_count=good_count,
            errors=state.errors,
        )
        return {"persisted_count": persisted}

    builder = StateGraph(M1GraphState)
    builder.add_node("load_context", load_context)
    builder.add_node("discover", discover)
    builder.add_node("dedupe", dedupe)
    builder.add_node("score", score)
    builder.add_node("persist_leads", persist_leads)

    builder.add_edge(START, "load_context")
    builder.add_edge("load_context", "discover")
    builder.add_edge("discover", "dedupe")
    builder.add_edge("dedupe", "score")
    builder.add_edge("score", "persist_leads")
    builder.add_edge("persist_leads", END)

    return builder.compile(checkpointer=checkpointer)


def run_m1_pipeline(
    *,
    scope: str = "mumbai",
    lookback_days: int = 30,
    offline_fixture: bool = False,
    fixture_path: Path | None = None,
    run_date: date | None = None,
    settings: Settings | None = None,
    extractor: StartupExtractorProtocol | None = None,
    article_fetcher: ArticleFetcher | None = None,
) -> M1GraphState:
    """Run the Milestone 1 pipeline with SQLite checkpointing and return final state."""
    cfg = settings or get_settings()
    repo = LeadRepository(cfg.db_path)
    target_date = run_date or date.today()
    run_id = f"m1-{target_date.isoformat()}-{uuid.uuid4().hex[:8]}"

    resolved_fetcher = article_fetcher
    if offline_fixture and resolved_fetcher is None:
        from jobsy.discovery.rss import parse_rss_xml

        sample_file = fixture_path or (
            Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "sample_rss.xml"
        )

        def _fixture_fetcher(_scope: str, _days: int) -> tuple[list[RawArticle], list[str]]:
            xml_text = sample_file.read_text(encoding="utf-8")
            articles = parse_rss_xml(
                xml_text,
                source_name="OfflineFixture",
                lookback_days=3650,
            )
            return articles, []

        resolved_fetcher = _fixture_fetcher

    checkpoint_path = Path(cfg.checkpoint_db_path)
    if str(checkpoint_path) != ":memory:":
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    with SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        graph = build_m1_graph(
            repo,
            extractor=extractor,
            article_fetcher=resolved_fetcher,
            settings=cfg,
            checkpointer=saver,
        )
        initial_state = M1GraphState(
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
        return M1GraphState.model_validate(raw_result)
