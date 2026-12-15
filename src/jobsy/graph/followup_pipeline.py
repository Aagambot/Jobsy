"""Milestone 5 scheduled LangGraph: scan sent threads, detect replies, draft 1 follow-up."""

from __future__ import annotations

import uuid
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from jobsy.config import Settings, get_settings
from jobsy.db.repository import LeadRepository
from jobsy.drafting.drafter import _parse_subject_and_body
from jobsy.integrations.gmail import GmailClientProtocol, build_gmail_client
from jobsy.integrations.sheets import SheetsSyncProtocol, build_sheets_sync
from jobsy.models import FollowupGraphState, LeadStatus, TrackedThread


def compose_followup_email(thread: TrackedThread, *, config_dir: Path) -> tuple[str, str]:
    """Render config/followup_template.txt into (subject, body)."""
    template = (config_dir / "followup_template.txt").read_text(encoding="utf-8")
    first_name = thread.founder_name.strip().split()[0] if thread.founder_name.strip() else "there"
    stage_label = thread.stage if thread.stage and thread.stage != "unknown" else "funding"
    rendered = template.format(
        company=thread.company,
        stage=stage_label,
        founder_first_name=first_name,
    )
    return _parse_subject_and_body(rendered)


def build_followup_graph(
    repo: LeadRepository,
    *,
    gmail_client: GmailClientProtocol | None = None,
    sheets_sync: SheetsSyncProtocol | None = None,
    settings: Settings | None = None,
    checkpointer: Any = None,
) -> Any:
    """Construct and compile the separate Milestone 5 follow-up LangGraph."""
    cfg = settings or get_settings()
    active_gmail = gmail_client or build_gmail_client(cfg)
    active_sheets = sheets_sync or build_sheets_sync(cfg)

    def load_threads(state: FollowupGraphState) -> dict[str, Any]:
        run_id = state.run_id or f"followup-{state.run_date.isoformat()}-{uuid.uuid4().hex[:8]}"
        tracked = repo.get_tracked_threads()
        return {
            "run_id": run_id,
            "tracked_threads": tracked,
        }

    def scan_threads(state: FollowupGraphState) -> dict[str, Any]:
        newly_sent = 0
        replied = 0
        bounced = 0
        due_followups: list[TrackedThread] = []
        errors: list[str] = []

        for thread in state.tracked_threads:
            try:
                status = active_gmail.inspect_thread(thread.thread_id)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Thread inspection failed for {thread.thread_id}: {exc}")
                continue

            if status.bounced:
                repo.mark_thread_bounced(thread.lead_id)
                bounced += 1
                continue

            if status.replied:
                replied_at = status.replied_at or datetime.combine(state.run_date, time(12, 0))
                repo.mark_thread_replied(thread.email_id, thread.lead_id, replied_at=replied_at)
                replied += 1
                continue

            followup_due = thread.followup_due
            if status.sent and thread.lead_status == LeadStatus.DRAFTED:
                sent_at = status.sent_at or datetime.combine(state.run_date, time(10, 0))
                followup_due = sent_at.date() + timedelta(days=cfg.followup_delay_days)
                repo.mark_thread_sent(
                    thread.email_id,
                    thread.lead_id,
                    sent_at=sent_at,
                    followup_due=followup_due,
                )
                newly_sent += 1

            is_sent_state = status.sent or thread.lead_status == LeadStatus.SENT
            if (
                is_sent_state
                and thread.followup_draft_id is None
                and followup_due is not None
                and followup_due <= state.run_date
            ):
                due_followups.append(thread.model_copy(update={"followup_due": followup_due}))

        return {
            "newly_sent_count": newly_sent,
            "replied_count": replied,
            "bounced_count": bounced,
            "due_followups": due_followups,
            "errors": errors,
        }

    def draft_followups(state: FollowupGraphState) -> dict[str, Any]:
        created_ids: list[str] = []
        errors: list[str] = []

        for thread in state.due_followups:
            if not thread.to_email:
                errors.append(f"Missing recipient email for follow-up on {thread.company}.")
                continue
            try:
                subject, body = compose_followup_email(thread, config_dir=cfg.config_dir)
                result = active_gmail.create_draft(
                    to_email=thread.to_email,
                    subject=subject,
                    body=body,
                    label_name=cfg.gmail_draft_label,
                    attachment_path=None,
                    thread_id=thread.thread_id,
                )
                repo.record_followup_draft(
                    thread.email_id,
                    thread.lead_id,
                    followup_draft_id=result.draft_id,
                    followup_drafted_at=datetime.combine(state.run_date, time(10, 0)),
                )
                created_ids.append(result.draft_id)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Follow-up draft failed for {thread.company}: {exc}")

        return {
            "followup_draft_ids": created_ids,
            "errors": errors,
        }

    def log_followups(state: FollowupGraphState) -> dict[str, Any]:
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
            scope="followup",
            discovered_count=len(state.tracked_threads),
            deduped_count=state.newly_sent_count + state.replied_count + state.bounced_count,
            good_leads_count=len(state.followup_draft_ids),
            errors=[*state.errors, *errors],
        )
        return {
            "sheets_synced": synced,
            "errors": errors,
        }

    builder = StateGraph(FollowupGraphState)
    builder.add_node("load_threads", load_threads)
    builder.add_node("scan_threads", scan_threads)
    builder.add_node("draft_followups", draft_followups)
    builder.add_node("log_followups", log_followups)

    builder.add_edge(START, "load_threads")
    builder.add_edge("load_threads", "scan_threads")
    builder.add_edge("scan_threads", "draft_followups")
    builder.add_edge("draft_followups", "log_followups")
    builder.add_edge("log_followups", END)

    return builder.compile(checkpointer=checkpointer)


def run_followup_pipeline(
    *,
    run_date: date | None = None,
    settings: Settings | None = None,
    gmail_client: GmailClientProtocol | None = None,
    sheets_sync: SheetsSyncProtocol | None = None,
) -> FollowupGraphState:
    """Execute the separate Milestone 5 follow-up LangGraph workflow."""
    cfg = settings or get_settings()
    repo = LeadRepository(cfg.db_path)
    target_date = run_date or date.today()
    run_id = f"followup-{target_date.isoformat()}-{uuid.uuid4().hex[:8]}"

    checkpoint_path = Path(cfg.checkpoint_db_path)
    if str(checkpoint_path) != ":memory:":
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    with SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        graph = build_followup_graph(
            repo,
            gmail_client=gmail_client,
            sheets_sync=sheets_sync,
            settings=cfg,
            checkpointer=saver,
        )
        initial_state = FollowupGraphState(run_id=run_id, run_date=target_date)
        raw_result = graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": run_id}},
        )
        return FollowupGraphState.model_validate(raw_result)
