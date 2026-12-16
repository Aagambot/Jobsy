"""Gmail OAuth2 adapter (draft-only + thread reading, NEVER sends email)."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Protocol

from jobsy.config import Settings

GMAIL_SCOPES = [
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.modify",
]


@dataclass
class GmailDraftResult:
    """Identifier metadata returned when a Gmail draft is created."""

    draft_id: str
    thread_id: str | None = None
    label_id: str | None = None
    attachment_included: bool = False


@dataclass
class GmailThreadStatus:
    """Thread inspection result used in M5 follow-up tracking."""

    thread_id: str
    sent: bool = False
    replied: bool = False
    bounced: bool = False
    message_count: int = 0
    sent_at: datetime | None = None
    replied_at: datetime | None = None


class GmailClientProtocol(Protocol):
    """Protocol implemented by GoogleGmailClient and MockGmailClient."""

    def create_draft(
        self,
        *,
        to_email: str,
        subject: str,
        body: str,
        label_name: str,
        attachment_path: Path | None = None,
        thread_id: str | None = None,
    ) -> GmailDraftResult:
        """Create a Gmail draft (never send) with optional PDF attachment and label."""
        ...

    def inspect_thread(self, thread_id: str, sender_email: str = "") -> GmailThreadStatus:
        """Read Gmail thread state for sent/reply/bounce detection."""
        ...


def build_mime_message(
    *,
    to_email: str,
    subject: str,
    body: str,
    attachment_path: Path | None = None,
) -> tuple[str, bool]:
    """Construct base64url-encoded MIME draft payload with optional PDF attachment."""
    has_attachment = attachment_path is not None and attachment_path.is_file()
    if has_attachment and attachment_path is not None:
        msg: MIMEMultipart | MIMEText = MIMEMultipart()
        msg["to"] = to_email
        msg["subject"] = subject
        msg.attach(MIMEText(body, "plain", "utf-8"))
        pdf_bytes = attachment_path.read_bytes()
        part = MIMEApplication(pdf_bytes, _subtype="pdf")
        part.add_header("Content-Disposition", "attachment", filename=attachment_path.name)
        msg.attach(part)
    else:
        msg = MIMEText(body, "plain", "utf-8")
        msg["to"] = to_email
        msg["subject"] = subject

    raw_b64 = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")
    return raw_b64, has_attachment


def _load_google_credentials(
    client_secrets_path: Path,
    token_path: Path,
    scopes: list[str],
) -> Any:
    """Load or refresh OAuth2 user credentials outside the repository."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), scopes)
        if creds and not set(scopes).issubset(set(creds.scopes or [])):
            creds = None
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not client_secrets_path.exists():
                raise FileNotFoundError(
                    f"Google OAuth client secrets not found at {client_secrets_path}"
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(client_secrets_path), scopes)
            creds = flow.run_local_server(port=0)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")
    return creds


class GoogleGmailClient:
    """Google Gmail REST API client (strictly draft-create + thread-read only)."""

    def __init__(self, service: Any) -> None:
        self._service = service

    @classmethod
    def from_oauth_files(
        cls,
        client_secrets_path: Path,
        token_path: Path,
        *,
        scopes: list[str] | None = None,
    ) -> GoogleGmailClient:
        from googleapiclient.discovery import build

        creds = _load_google_credentials(
            client_secrets_path,
            token_path,
            scopes or GMAIL_SCOPES,
        )
        service = build("gmail", "v1", credentials=creds)
        return cls(service)

    def ensure_label(self, label_name: str) -> str:
        """Return Gmail label ID for `label_name`, creating it if absent."""
        resp = self._service.users().labels().list(userId="me").execute()
        for label in resp.get("labels", []):
            if label.get("name") == label_name:
                return str(label["id"])
        created = (
            self._service.users()
            .labels()
            .create(
                userId="me",
                body={
                    "name": label_name,
                    "labelListVisibility": "labelShow",
                    "messageListVisibility": "show",
                },
            )
            .execute()
        )
        return str(created["id"])

    def create_draft(
        self,
        *,
        to_email: str,
        subject: str,
        body: str,
        label_name: str,
        attachment_path: Path | None = None,
        thread_id: str | None = None,
    ) -> GmailDraftResult:
        raw_b64, has_attachment = build_mime_message(
            to_email=to_email,
            subject=subject,
            body=body,
            attachment_path=attachment_path,
        )
        message_payload: dict[str, Any] = {"raw": raw_b64}
        if thread_id:
            message_payload["threadId"] = thread_id

        created = (
            self._service.users()
            .drafts()
            .create(userId="me", body={"message": message_payload})
            .execute()
        )
        draft_id = str(created["id"])
        msg_obj = created.get("message", {})
        msg_id = msg_obj.get("id")
        created_thread_id = msg_obj.get("threadId") or thread_id

        label_id: str | None = None
        try:
            label_id = self.ensure_label(label_name)
            if msg_id and label_id:
                self._service.users().messages().modify(
                    userId="me",
                    id=msg_id,
                    body={"addLabelIds": [label_id]},
                ).execute()
        except Exception:  # noqa: BLE001
            label_id = None

        return GmailDraftResult(
            draft_id=draft_id,
            thread_id=created_thread_id,
            label_id=label_id,
            attachment_included=has_attachment,
        )

    def inspect_thread(self, thread_id: str, sender_email: str = "") -> GmailThreadStatus:
        thread = self._service.users().threads().get(userId="me", id=thread_id).execute()
        messages = thread.get("messages", [])
        sent = False
        replied = False
        bounced = False
        sent_at: datetime | None = None
        replied_at: datetime | None = None
        sender_l = sender_email.lower().strip()

        for msg in messages:
            label_ids = set(msg.get("labelIds", []))
            if "DRAFT" in label_ids:
                continue
            internal_ms = msg.get("internalDate")
            msg_dt = (
                datetime.fromtimestamp(int(internal_ms) / 1000, tz=UTC).replace(tzinfo=None)
                if internal_ms and str(internal_ms).isdigit()
                else None
            )
            if "SENT" in label_ids:
                sent = True
                if sent_at is None and msg_dt is not None:
                    sent_at = msg_dt
            headers = {
                str(h.get("name", "")).lower(): str(h.get("value", ""))
                for h in msg.get("payload", {}).get("headers", [])
            }
            from_hdr = headers.get("from", "").lower()
            subject_hdr = headers.get("subject", "").lower()
            if "mailer-daemon" in from_hdr or "delivery status notification" in subject_hdr:
                bounced = True
            elif "SENT" not in label_ids and (not sender_l or sender_l not in from_hdr):
                replied = True
                if replied_at is None and msg_dt is not None:
                    replied_at = msg_dt

        return GmailThreadStatus(
            thread_id=thread_id,
            sent=sent,
            replied=replied,
            bounced=bounced,
            message_count=len(messages),
            sent_at=sent_at,
            replied_at=replied_at,
        )


@dataclass
class MockGmailClient:
    """Local dry-run Gmail client storing draft previews as JSON files (never sends)."""

    preview_dir: Path | None = None
    created_drafts: list[dict[str, Any]] = field(default_factory=list)
    thread_statuses: dict[str, GmailThreadStatus] = field(default_factory=dict)

    def create_draft(
        self,
        *,
        to_email: str,
        subject: str,
        body: str,
        label_name: str,
        attachment_path: Path | None = None,
        thread_id: str | None = None,
    ) -> GmailDraftResult:
        idx = len(self.created_drafts) + 1
        draft_id = f"mock-draft-{idx:04d}"
        resolved_thread = thread_id or f"mock-thread-{idx:04d}"
        has_attachment = attachment_path is not None and attachment_path.is_file()

        record = {
            "draft_id": draft_id,
            "thread_id": resolved_thread,
            "to": to_email,
            "subject": subject,
            "body": body,
            "label": label_name,
            "attachment": str(attachment_path) if has_attachment else None,
        }
        self.created_drafts.append(record)

        if self.preview_dir is not None:
            self.preview_dir.mkdir(parents=True, exist_ok=True)
            out_file = self.preview_dir / f"{draft_id}.json"
            out_file.write_text(json.dumps(record, indent=2), encoding="utf-8")

        return GmailDraftResult(
            draft_id=draft_id,
            thread_id=resolved_thread,
            label_id=f"mock-label:{label_name}",
            attachment_included=has_attachment,
        )

    def inspect_thread(self, thread_id: str, sender_email: str = "") -> GmailThreadStatus:  # noqa: ARG002
        return self.thread_statuses.get(
            thread_id,
            GmailThreadStatus(thread_id=thread_id),
        )


def build_gmail_client(settings: Settings) -> GmailClientProtocol:
    """Instantiate GoogleGmailClient when configured, else MockGmailClient."""
    if settings.dry_run or not settings.google_oauth_client_secrets_path.exists():
        return MockGmailClient(preview_dir=settings.drafts_preview_dir)
    return GoogleGmailClient.from_oauth_files(
        settings.google_oauth_client_secrets_path,
        settings.google_oauth_token_path,
    )
