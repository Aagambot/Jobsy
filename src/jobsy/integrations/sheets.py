"""Google Sheets sync adapter with local CSV fallback when offline."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Protocol

from jobsy.config import Settings
from jobsy.db.repository import LeadRepository
from jobsy.integrations.gmail import _load_google_credentials

SHEETS_SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]


class SheetsSyncProtocol(Protocol):
    """Protocol implemented by GoogleSheetsSync and LocalCSVSheetsSync."""

    def sync_all(self, repo: LeadRepository) -> dict[str, int]:
        """Mirror leads, credit_ledger, and emails from SQLite."""
        ...


def _build_sheet_tables(repo: LeadRepository) -> dict[str, list[list[str]]]:
    leads_rows = [
        [
            "id",
            "company",
            "domain",
            "founder_name",
            "email",
            "location",
            "stage",
            "funding_date",
            "score",
            "status",
            "source_url",
        ]
    ]
    for lead in repo.list_leads(limit=10_000):
        leads_rows.append(
            [
                str(lead.id or ""),
                lead.company,
                lead.domain,
                lead.founder_name,
                lead.email or "",
                lead.location,
                lead.stage,
                lead.funding_date.isoformat() if lead.funding_date else "",
                str(lead.score),
                lead.status.value,
                lead.source_url,
            ]
        )

    ledger_rows = [["id", "date", "lead_id", "credits_used", "result"]]
    for entry in repo.list_credit_ledger():
        ledger_rows.append(
            [
                str(entry["id"]),
                str(entry["date"]),
                str(entry["lead_id"]),
                str(entry["credits_used"]),
                str(entry["result"]),
            ]
        )

    email_rows = [
        [
            "id",
            "lead_id",
            "draft_id",
            "thread_id",
            "subject",
            "drafted_at",
            "sent_at",
            "followup_due",
            "replied_at",
            "followup_draft_id",
            "followup_drafted_at",
        ]
    ]
    for em in repo.list_emails():
        email_rows.append(
            [
                str(em["id"]),
                str(em["lead_id"]),
                str(em["draft_id"] or ""),
                str(em["thread_id"] or ""),
                str(em["subject"]),
                str(em["drafted_at"] or ""),
                str(em["sent_at"] or ""),
                str(em["followup_due"] or ""),
                str(em["replied_at"] or ""),
                str(em.get("followup_draft_id") or ""),
                str(em.get("followup_drafted_at") or ""),
            ]
        )

    return {
        "leads": leads_rows,
        "credit_ledger": ledger_rows,
        "emails": email_rows,
    }


class LocalCSVSheetsSync:
    """Writes mirror CSVs for leads, credit_ledger, and emails when Sheets is offline."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def sync_all(self, repo: LeadRepository) -> dict[str, int]:
        tables = _build_sheet_tables(repo)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        counts: dict[str, int] = {}
        for tab_name, rows in tables.items():
            csv_path = self.output_dir / f"{tab_name}.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerows(rows)
            counts[tab_name] = max(0, len(rows) - 1)
        return counts


class GoogleSheetsSync:
    """Syncs SQLite tables to a Google Spreadsheet (tabs: leads, credit_ledger, emails)."""

    def __init__(self, service: Any, spreadsheet_id: str) -> None:
        self._service = service
        self.spreadsheet_id = spreadsheet_id

    @classmethod
    def from_oauth_files(
        cls,
        client_secrets_path: Path,
        token_path: Path,
        spreadsheet_id: str,
    ) -> GoogleSheetsSync:
        from googleapiclient.discovery import build

        creds = _load_google_credentials(client_secrets_path, token_path, SHEETS_SCOPES)
        service = build("sheets", "v4", credentials=creds)
        return cls(service, spreadsheet_id)

    def sync_all(self, repo: LeadRepository) -> dict[str, int]:
        tables = _build_sheet_tables(repo)
        counts: dict[str, int] = {}
        sheets_api = self._service.spreadsheets()
        for tab_name, rows in tables.items():
            range_name = f"{tab_name}!A1"
            sheets_api.values().clear(
                spreadsheetId=self.spreadsheet_id,
                range=f"{tab_name}!A:Z",
                body={},
            ).execute()
            sheets_api.values().update(
                spreadsheetId=self.spreadsheet_id,
                range=range_name,
                valueInputOption="USER_ENTERED",
                body={"values": rows},
            ).execute()
            counts[tab_name] = max(0, len(rows) - 1)
        return counts


def build_sheets_sync(settings: Settings) -> SheetsSyncProtocol:
    """Instantiate GoogleSheetsSync when configured, else LocalCSVSheetsSync."""
    if (
        settings.dry_run
        or not settings.google_sheets_spreadsheet_id
        or not settings.google_oauth_client_secrets_path.exists()
    ):
        return LocalCSVSheetsSync(settings.sheets_export_dir)
    return GoogleSheetsSync.from_oauth_files(
        settings.google_oauth_client_secrets_path,
        settings.google_oauth_token_path,
        settings.google_sheets_spreadsheet_id,
    )
