"""SQLite repository for leads, deduplication keys, credit ledger, and run logs."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path

from jobsy.models import (
    EmailDraft,
    Lead,
    LeadStatus,
    ScoreBreakdown,
    TrackedThread,
    normalize_domain,
    normalize_founder_name,
    normalize_linkedin_url,
)

_SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class LeadRepository:
    """Transactional SQLite store implementing PRD Section 8 and FR2 deduplication."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        schema_sql = _SCHEMA_PATH.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(schema_sql)
            lead_cols = {row["name"] for row in conn.execute("PRAGMA table_info(leads)").fetchall()}
            if "email" not in lead_cols:
                conn.execute("ALTER TABLE leads ADD COLUMN email TEXT;")
            if "no_email_until" not in lead_cols:
                conn.execute("ALTER TABLE leads ADD COLUMN no_email_until TEXT;")

            email_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(emails)").fetchall()
            }
            if "followup_draft_id" not in email_cols:
                conn.execute("ALTER TABLE emails ADD COLUMN followup_draft_id TEXT;")
            if "followup_drafted_at" not in email_cols:
                conn.execute("ALTER TABLE emails ADD COLUMN followup_drafted_at TEXT;")

    @staticmethod
    def make_name_key(domain: str, founder_name: str) -> str:
        """Build canonical pre-enrichment dedupe key."""
        return f"name::{normalize_domain(domain)}::{normalize_founder_name(founder_name)}"

    @staticmethod
    def make_linkedin_key(domain: str, linkedin_url: str | None) -> str | None:
        """Build canonical LinkedIn dedupe key when URL is present."""
        norm_url = normalize_linkedin_url(linkedin_url)
        if not norm_url:
            return None
        return f"li::{normalize_domain(domain)}::{norm_url}"

    def get_dedupe_keys(self) -> set[str]:
        """Return all known dedupe keys from persisted leads."""
        keys: set[str] = set()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT domain, normalized_founder_name, founder_linkedin_url FROM leads"
            ).fetchall()
        for row in rows:
            keys.add(f"name::{row['domain']}::{row['normalized_founder_name']}")
            if row["founder_linkedin_url"]:
                keys.add(f"li::{row['domain']}::{row['founder_linkedin_url']}")
        return keys

    def is_duplicate(
        self,
        domain: str,
        founder_name: str,
        founder_linkedin_url: str | None = None,
    ) -> bool:
        """Check whether a lead matches existing (domain, founder) or (domain, linkedin)."""
        norm_domain = normalize_domain(domain)
        norm_name = normalize_founder_name(founder_name)
        norm_li = normalize_linkedin_url(founder_linkedin_url)

        with self._connect() as conn:
            if norm_li:
                row = conn.execute(
                    """
                    SELECT id FROM leads
                    WHERE domain = ? AND (normalized_founder_name = ? OR founder_linkedin_url = ?)
                    LIMIT 1
                    """,
                    (norm_domain, norm_name, norm_li),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT id FROM leads
                    WHERE domain = ? AND normalized_founder_name = ?
                    LIMIT 1
                    """,
                    (norm_domain, norm_name),
                ).fetchone()
        return row is not None

    def upsert_lead(self, lead: Lead) -> tuple[Lead, bool]:
        """Insert a new lead or merge sources/LinkedIn URL if already present.

        Returns (saved_lead, created_new).
        """
        norm_domain = normalize_domain(lead.domain)
        norm_name = normalize_founder_name(lead.founder_name)
        norm_li = normalize_linkedin_url(lead.founder_linkedin_url)

        with self._connect() as conn:
            existing = None
            if norm_li:
                existing = conn.execute(
                    """
                    SELECT * FROM leads
                    WHERE domain = ? AND (founder_linkedin_url = ? OR normalized_founder_name = ?)
                    LIMIT 1
                    """,
                    (norm_domain, norm_li, norm_name),
                ).fetchone()
            else:
                existing = conn.execute(
                    """
                    SELECT * FROM leads
                    WHERE domain = ? AND normalized_founder_name = ?
                    LIMIT 1
                    """,
                    (norm_domain, norm_name),
                ).fetchone()

            if existing is not None:
                existing_sources: list[str] = json.loads(existing["sources_json"] or "[]")
                merged_sources = list(dict.fromkeys([*existing_sources, *lead.sources]))
                merged_li = existing["founder_linkedin_url"] or norm_li
                source_count = max(existing["founder_source_count"], len(merged_sources))
                best_score = max(existing["score"], lead.score)
                breakdown_json = (
                    lead.score_breakdown.model_dump_json()
                    if lead.score >= existing["score"]
                    else existing["score_breakdown_json"]
                )
                conn.execute(
                    """
                    UPDATE leads
                    SET founder_linkedin_url = ?,
                        email = COALESCE(email, ?),
                        no_email_until = COALESCE(no_email_until, ?),
                        sources_json = ?,
                        founder_source_count = ?,
                        score = ?,
                        score_breakdown_json = ?,
                        updated_at = datetime('now')
                    WHERE id = ?
                    """,
                    (
                        merged_li,
                        lead.email,
                        lead.no_email_until.isoformat() if lead.no_email_until else None,
                        json.dumps(merged_sources),
                        source_count,
                        best_score,
                        breakdown_json,
                        existing["id"],
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM leads WHERE id = ?",
                    (existing["id"],),
                ).fetchone()
                return self._row_to_lead(row), False

            sources = list(dict.fromkeys(lead.sources))
            source_count = max(lead.founder_source_count, len(sources) or 1)
            cursor = conn.execute(
                """
                INSERT INTO leads (
                    company, domain, founder_name, normalized_founder_name,
                    founder_linkedin_url, email, no_email_until, location, stage,
                    funding_date, summary, source_url, sources_json,
                    founder_source_count, score, score_breakdown_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lead.company,
                    norm_domain,
                    lead.founder_name,
                    norm_name,
                    norm_li,
                    lead.email,
                    lead.no_email_until.isoformat() if lead.no_email_until else None,
                    lead.location,
                    lead.stage,
                    lead.funding_date.isoformat() if lead.funding_date else None,
                    lead.summary,
                    lead.source_url,
                    json.dumps(sources),
                    source_count,
                    lead.score,
                    lead.score_breakdown.model_dump_json(),
                    lead.status.value,
                ),
            )
            row = conn.execute(
                "SELECT * FROM leads WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
            return self._row_to_lead(row), True

    def get_backlog_leads(self, min_score: int = 70, limit: int = 500) -> list[Lead]:
        """Return queued good leads from previous runs, sorted by score & recency."""
        return self.list_leads(
            min_score=min_score,
            status=LeadStatus.QUEUED,
            limit=limit,
        )

    def save_selection_results(
        self,
        *,
        selected: list[Lead],
        backlog: list[Lead],
        skipped: list[Lead],
    ) -> int:
        """Persist M2 selection, remaining backlog, and skipped leads with updated statuses."""
        created_count = 0
        status_updates: list[tuple[str, int]] = []
        for lead, target_status in [
            *[(item, LeadStatus.SELECTED) for item in selected],
            *[(item, LeadStatus.QUEUED) for item in backlog],
            *[(item, LeadStatus.SKIPPED) for item in skipped],
        ]:
            saved, created = self.upsert_lead(lead.model_copy(update={"status": target_status}))
            if created:
                created_count += 1
            if saved.id is not None and saved.status != target_status:
                status_updates.append((target_status.value, saved.id))

        if status_updates:
            with self._connect() as conn:
                conn.executemany(
                    """
                    UPDATE leads
                    SET status = ?, updated_at = datetime('now')
                    WHERE id = ?
                      AND status IN ('new', 'queued', 'selected', 'skipped')
                    """,
                    status_updates,
                )
        return created_count

    def list_leads(
        self,
        min_score: int | None = None,
        status: LeadStatus | None = None,
        limit: int = 100,
    ) -> list[Lead]:
        """Query leads sorted by score descending, then funding_date descending."""
        clauses: list[str] = []
        params: list[object] = []
        if min_score is not None:
            clauses.append("score >= ?")
            params.append(min_score)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM leads
            {where_sql}
            ORDER BY score DESC, funding_date DESC, id DESC
            LIMIT ?
        """
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_lead(row) for row in rows]

    def get_credits_used_this_month(self, ref_date: date | None = None) -> int:
        """Count SalesQL credits consumed in the current calendar month."""
        target = ref_date or date.today()
        prefix = target.strftime("%Y-%m")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(credits_used), 0) AS total
                FROM credit_ledger
                WHERE substr(date, 1, 7) = ?
                """,
                (prefix,),
            ).fetchone()
        return int(row["total"] if row else 0)

    def get_daily_requests_used(self, ref_date: date | None = None) -> int:
        """Count total SalesQL calls attempted on a date (including 0-credit misses)."""
        target = (ref_date or date.today()).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS total
                FROM credit_ledger
                WHERE date = ?
                """,
                (target,),
            ).fetchone()
        return int(row["total"] if row else 0)

    def reserve_credit(
        self,
        lead_id: int,
        run_date: date,
        *,
        monthly_limit: int = 50,
        daily_limit: int = 15,
    ) -> int | None:
        """Atomically reserve 1 SalesQL credit in credit_ledger BEFORE calling the API.

        Returns the ledger row ID if reserved, or None if blocked by cache, cooldown,
        monthly cap, or daily cap.
        """
        date_str = run_date.isoformat()
        month_prefix = run_date.strftime("%Y-%m")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            lead_row = conn.execute(
                "SELECT id, email, status, no_email_until FROM leads WHERE id = ?",
                (lead_id,),
            ).fetchone()
            if lead_row is None:
                return None
            if lead_row["email"]:
                return None
            if lead_row["no_email_until"] and lead_row["no_email_until"] >= date_str:
                return None

            prior_spend = conn.execute(
                """
                SELECT id FROM credit_ledger
                WHERE lead_id = ? AND result IN ('reserved', 'found')
                LIMIT 1
                """,
                (lead_id,),
            ).fetchone()
            if prior_spend is not None:
                return None

            month_row = conn.execute(
                """
                SELECT COALESCE(SUM(credits_used), 0) AS total
                FROM credit_ledger
                WHERE substr(date, 1, 7) = ?
                """,
                (month_prefix,),
            ).fetchone()
            if int(month_row["total"]) >= monthly_limit:
                return None

            day_row = conn.execute(
                """
                SELECT COUNT(*) AS total
                FROM credit_ledger
                WHERE date = ?
                """,
                (date_str,),
            ).fetchone()
            if int(day_row["total"]) >= daily_limit:
                return None

            cursor = conn.execute(
                """
                INSERT INTO credit_ledger (date, lead_id, credits_used, result)
                VALUES (?, ?, 1, 'reserved')
                """,
                (date_str, lead_id),
            )
            return int(cursor.lastrowid)

    def finalize_credit(
        self,
        ledger_id: int,
        lead_id: int,
        *,
        email: str | None,
        founder_linkedin_url: str | None,
        run_date: date,
        cooldown_days: int = 30,
        credits_consumed: int | None = None,
    ) -> Lead:
        """Persist enrichment result permanently on both credit_ledger and leads."""
        norm_li = normalize_linkedin_url(founder_linkedin_url)
        with self._connect() as conn:
            if email:
                spent = 1 if credits_consumed is None else credits_consumed
                conn.execute(
                    "UPDATE credit_ledger SET result = 'found', credits_used = ? WHERE id = ?",
                    (spent, ledger_id),
                )
                conn.execute(
                    """
                    UPDATE leads
                    SET email = ?,
                        founder_linkedin_url = COALESCE(founder_linkedin_url, ?),
                        no_email_until = NULL,
                        updated_at = datetime('now')
                    WHERE id = ?
                    """,
                    (email.strip(), norm_li, lead_id),
                )
            else:
                spent = 0 if credits_consumed is None else credits_consumed
                cooldown_until = (run_date + timedelta(days=cooldown_days)).isoformat()
                conn.execute(
                    "UPDATE credit_ledger SET result = 'not_found', credits_used = ? WHERE id = ?",
                    (spent, ledger_id),
                )
                conn.execute(
                    """
                    UPDATE leads
                    SET status = ?,
                        no_email_until = ?,
                        founder_linkedin_url = COALESCE(founder_linkedin_url, ?),
                        updated_at = datetime('now')
                    WHERE id = ?
                    """,
                    (LeadStatus.NO_EMAIL.value, cooldown_until, norm_li, lead_id),
                )
            row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
        return self._row_to_lead(row)

    def get_selected_leads_for_enrichment(
        self,
        run_date: date | None = None,
        limit: int = 100,
    ) -> list[Lead]:
        """Return selected leads needing enrichment and not in no_email cooldown."""
        date_str = (run_date or date.today()).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM leads
                WHERE status = ?
                  AND (email IS NULL OR email = '')
                  AND (no_email_until IS NULL OR no_email_until < ?)
                ORDER BY score DESC, funding_date DESC, id ASC
                LIMIT ?
                """,
                (LeadStatus.SELECTED.value, date_str, limit),
            ).fetchall()
        return [self._row_to_lead(row) for row in rows]

    def get_contacted_domains(self) -> set[str]:
        """Return domains that already have an active/contacted lead or email."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT domain FROM leads
                WHERE status IN ('selected', 'drafted', 'sent', 'replied', 'bounced', 'closed')
                   OR (email IS NOT NULL AND email != '')
                """
            ).fetchall()
        return {str(row["domain"]).strip().lower() for row in rows if row["domain"]}

    def get_leads_ready_for_drafting(
        self,
        limit: int = 100,
        *,
        one_per_domain: bool = True,
    ) -> list[Lead]:
        """Return enriched leads with an email and no existing draft (max 1 per domain)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT l.* FROM leads l
                WHERE l.status = ?
                  AND l.email IS NOT NULL AND l.email != ''
                  AND NOT EXISTS (
                      SELECT 1 FROM emails e WHERE e.lead_id = l.id
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM emails e2
                      JOIN leads l2 ON l2.id = e2.lead_id
                      WHERE l2.domain = l.domain
                  )
                ORDER BY l.score DESC, l.funding_date DESC, l.id ASC
                LIMIT ?
                """,
                (LeadStatus.SELECTED.value, limit),
            ).fetchall()
        leads = [self._row_to_lead(row) for row in rows]
        if not one_per_domain:
            return leads
        seen_domains: set[str] = set()
        unique: list[Lead] = []
        for lead in leads:
            key = lead.domain.strip().lower()
            if key and key in seen_domains:
                continue
            if key:
                seen_domains.add(key)
            unique.append(lead)
        return unique

    def save_email_draft(self, draft: EmailDraft) -> EmailDraft:
        """Persist a Gmail draft record and mark the lead status as drafted."""
        drafted_iso = (draft.drafted_at or datetime.now()).isoformat(timespec="seconds")
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO emails (
                    lead_id, draft_id, thread_id, subject, body, drafted_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    draft.lead_id,
                    draft.draft_id,
                    draft.thread_id,
                    draft.subject,
                    draft.body,
                    drafted_iso,
                ),
            )
            conn.execute(
                """
                UPDATE leads
                SET status = ?, updated_at = datetime('now')
                WHERE id = ?
                """,
                (LeadStatus.DRAFTED.value, draft.lead_id),
            )
            row = conn.execute(
                "SELECT * FROM emails WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        return EmailDraft(
            id=row["id"],
            lead_id=row["lead_id"],
            to_email=draft.to_email,
            subject=row["subject"],
            body=row["body"],
            personalized_observation=draft.personalized_observation,
            relevant_project=draft.relevant_project,
            cited_quotes=draft.cited_quotes,
            ungrounded_claims=draft.ungrounded_claims,
            draft_id=row["draft_id"],
            thread_id=row["thread_id"],
            drafted_at=datetime.fromisoformat(row["drafted_at"]) if row["drafted_at"] else None,
        )

    def list_credit_ledger(self) -> list[dict[str, object]]:
        """Return all credit_ledger rows ordered chronologically."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM credit_ledger ORDER BY id ASC").fetchall()
        return [dict(row) for row in rows]

    def list_emails(self) -> list[dict[str, object]]:
        """Return all persisted email tracking rows."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM emails ORDER BY id ASC").fetchall()
        return [dict(row) for row in rows]

    def get_tracked_threads(self) -> list[TrackedThread]:
        """Return active outreach threads awaiting sent detection, reply check, or follow-up."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    e.id AS email_id,
                    e.lead_id AS lead_id,
                    l.company AS company,
                    l.founder_name AS founder_name,
                    COALESCE(l.email, '') AS to_email,
                    l.stage AS stage,
                    e.thread_id AS thread_id,
                    e.draft_id AS draft_id,
                    l.status AS lead_status,
                    e.drafted_at AS drafted_at,
                    e.sent_at AS sent_at,
                    e.followup_due AS followup_due,
                    e.replied_at AS replied_at,
                    e.followup_draft_id AS followup_draft_id
                FROM emails e
                JOIN leads l ON l.id = e.lead_id
                WHERE e.thread_id IS NOT NULL AND e.thread_id != ''
                  AND l.status IN ('drafted', 'sent', 'closed')
                  AND e.replied_at IS NULL
                ORDER BY e.id ASC
                """
            ).fetchall()
        return [
            TrackedThread(
                email_id=row["email_id"],
                lead_id=row["lead_id"],
                company=row["company"],
                founder_name=row["founder_name"],
                to_email=row["to_email"],
                stage=row["stage"],
                thread_id=row["thread_id"],
                draft_id=row["draft_id"],
                lead_status=LeadStatus(row["lead_status"]),
                drafted_at=(
                    datetime.fromisoformat(row["drafted_at"]) if row["drafted_at"] else None
                ),
                sent_at=datetime.fromisoformat(row["sent_at"]) if row["sent_at"] else None,
                followup_due=(
                    date.fromisoformat(row["followup_due"]) if row["followup_due"] else None
                ),
                replied_at=(
                    datetime.fromisoformat(row["replied_at"]) if row["replied_at"] else None
                ),
                followup_draft_id=row["followup_draft_id"],
            )
            for row in rows
        ]

    def mark_thread_sent(
        self,
        email_id: int,
        lead_id: int,
        *,
        sent_at: datetime,
        followup_due: date,
    ) -> None:
        """Record sent timestamp + follow-up due date and transition lead to sent."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE emails
                SET sent_at = COALESCE(sent_at, ?),
                    followup_due = COALESCE(followup_due, ?)
                WHERE id = ?
                """,
                (sent_at.isoformat(timespec="seconds"), followup_due.isoformat(), email_id),
            )
            conn.execute(
                """
                UPDATE leads
                SET status = ?, updated_at = datetime('now')
                WHERE id = ? AND status = 'drafted'
                """,
                (LeadStatus.SENT.value, lead_id),
            )

    def mark_thread_replied(
        self,
        email_id: int,
        lead_id: int,
        *,
        replied_at: datetime,
    ) -> None:
        """Record reply timestamp and stop any future follow-ups."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE emails SET replied_at = ? WHERE id = ?",
                (replied_at.isoformat(timespec="seconds"), email_id),
            )
            conn.execute(
                "UPDATE leads SET status = ?, updated_at = datetime('now') WHERE id = ?",
                (LeadStatus.REPLIED.value, lead_id),
            )

    def mark_thread_bounced(self, lead_id: int) -> None:
        """Mark lead as bounced and stop follow-ups."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE leads SET status = ?, updated_at = datetime('now') WHERE id = ?",
                (LeadStatus.BOUNCED.value, lead_id),
            )

    def record_followup_draft(
        self,
        email_id: int,
        lead_id: int,
        *,
        followup_draft_id: str,
        followup_drafted_at: datetime,
    ) -> None:
        """Record the single allowed follow-up draft and close follow-up sequence."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE emails
                SET followup_draft_id = ?, followup_drafted_at = ?
                WHERE id = ?
                """,
                (
                    followup_draft_id,
                    followup_drafted_at.isoformat(timespec="seconds"),
                    email_id,
                ),
            )
            conn.execute(
                "UPDATE leads SET status = ?, updated_at = datetime('now') WHERE id = ?",
                (LeadStatus.CLOSED.value, lead_id),
            )

    def get_processed_article_urls(self) -> set[str]:
        """Return canonical article URLs already processed by live extraction."""
        with self._connect() as conn:
            rows = conn.execute("SELECT url FROM processed_articles").fetchall()
        return {str(row["url"]).strip().rstrip("/") for row in rows}

    def mark_articles_processed(self, urls: Iterable[str]) -> None:
        """Persist processed article URLs so future runs skip redundant LLM calls."""
        cleaned = [(u.strip().rstrip("/"),) for u in urls if u.strip()]
        if not cleaned:
            return
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO processed_articles (url) VALUES (?)",
                cleaned,
            )

    def record_run_log(
        self,
        run_id: str,
        run_date: date,
        scope: str,
        discovered_count: int,
        deduped_count: int,
        good_leads_count: int,
        errors: list[str],
    ) -> None:
        """Persist an auditable summary of a pipeline execution."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO run_logs (
                    run_id, run_date, scope, discovered_count,
                    deduped_count, good_leads_count, errors_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    discovered_count = excluded.discovered_count,
                    deduped_count = excluded.deduped_count,
                    good_leads_count = excluded.good_leads_count,
                    errors_json = excluded.errors_json
                """,
                (
                    run_id,
                    run_date.isoformat(),
                    scope,
                    discovered_count,
                    deduped_count,
                    good_leads_count,
                    json.dumps(errors),
                ),
            )

    def export_leads_csv(self, output_path: Path) -> int:
        """Export all persisted leads to a CSV file (offline fallback for Sheets)."""
        leads = self.list_leads(limit=10_000)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "id",
            "company",
            "domain",
            "founder_name",
            "founder_linkedin_url",
            "email",
            "no_email_until",
            "location",
            "stage",
            "funding_date",
            "score",
            "status",
            "founder_source_count",
            "source_url",
            "summary",
        ]
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for lead in leads:
                writer.writerow(
                    {
                        "id": lead.id,
                        "company": lead.company,
                        "domain": lead.domain,
                        "founder_name": lead.founder_name,
                        "founder_linkedin_url": lead.founder_linkedin_url or "",
                        "email": lead.email or "",
                        "no_email_until": (
                            lead.no_email_until.isoformat() if lead.no_email_until else ""
                        ),
                        "location": lead.location,
                        "stage": lead.stage,
                        "funding_date": lead.funding_date.isoformat() if lead.funding_date else "",
                        "score": lead.score,
                        "status": lead.status.value,
                        "founder_source_count": lead.founder_source_count,
                        "source_url": lead.source_url,
                        "summary": lead.summary,
                    }
                )
        return len(leads)

    @staticmethod
    def _row_to_lead(row: sqlite3.Row) -> Lead:
        funding_dt = date.fromisoformat(row["funding_date"]) if row["funding_date"] else None
        breakdown_raw = json.loads(row["score_breakdown_json"] or "{}")
        breakdown = ScoreBreakdown(**breakdown_raw) if breakdown_raw else ScoreBreakdown()
        sources = json.loads(row["sources_json"] or "[]")
        return Lead(
            id=row["id"],
            company=row["company"],
            domain=row["domain"],
            founder_name=row["founder_name"],
            normalized_founder_name=row["normalized_founder_name"],
            founder_linkedin_url=row["founder_linkedin_url"],
            email=row["email"],
            no_email_until=(
                date.fromisoformat(row["no_email_until"]) if row["no_email_until"] else None
            ),
            location=row["location"],
            stage=row["stage"],
            funding_date=funding_dt,
            summary=row["summary"],
            source_url=row["source_url"],
            sources=sources,
            founder_source_count=row["founder_source_count"],
            score=row["score"],
            score_breakdown=breakdown,
            status=LeadStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]) if row["created_at"] else None,
            updated_at=datetime.fromisoformat(row["updated_at"]) if row["updated_at"] else None,
        )
