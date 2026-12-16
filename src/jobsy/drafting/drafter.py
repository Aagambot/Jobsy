"""Source-grounded email drafting from profile.yaml, funding summary, and company site."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Protocol

import httpx
from bs4 import BeautifulSoup
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from jobsy.config import Settings, load_profile_config
from jobsy.models import DraftPersonalization, EmailDraft, Lead

_DRAFT_SYSTEM_PROMPT = """You write a concise, grounded 1-2 sentence personalized observation
for a cold outreach email from a final-year B.Tech AI & Data Science student to a startup founder.
Rules:
- Highlight something unique or specific about the startup's product, technology, architecture, or problem space.
- NEVER congratulate the founder and NEVER mention their funding, round, raise amount, valuation, or investors.
- Use ONLY facts explicitly stated in the provided Source Text (company site + article).
- Do NOT invent metrics, customers, or features not in Source Text.
- Provide `cited_quotes`: verbatim substrings from Source Text backing every claim.
- If any part cannot be cited verbatim, put it in `ungrounded_claims` instead.
"""


class PersonalizationGeneratorProtocol(Protocol):
    """Protocol for generating personalized email observations."""

    def generate(self, lead: Lead, source_text: str) -> DraftPersonalization:
        """Generate a source-grounded observation and citations."""
        ...


class LLMPersonalizationGenerator:
    """Uses configured LangChain chat model with structured output."""

    def __init__(self, chat_model: BaseChatModel) -> None:
        self._structured = chat_model.with_structured_output(DraftPersonalization)

    def generate(self, lead: Lead, source_text: str) -> DraftPersonalization:
        prompt = (
            f"Company: {lead.company}\nFounder: {lead.founder_name}\n\nSource Text:\n{source_text}"
        )
        res = self._structured.invoke(
            [
                SystemMessage(content=_DRAFT_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ]
        )
        if not isinstance(res, DraftPersonalization):
            res = DraftPersonalization.model_validate(res)
        return res


class OfflinePersonalizationGenerator:
    """Deterministic source-grounded observation builder for offline/fixture runs."""

    _FUNDING_TAIL_RE = re.compile(
        r",?\s*(?:has\s+)?(?:raised|raising|secured|bagged|snagged)\b.*",
        re.IGNORECASE,
    )

    def generate(self, lead: Lead, source_text: str) -> DraftPersonalization:
        snippet = lead.summary.strip() or source_text.strip()
        snippet = " ".join(snippet.split())
        snippet = self._FUNDING_TAIL_RE.sub("", snippet).strip(" ,.;:")
        if len(snippet) > 150:
            snippet = snippet[:147].rsplit(" ", 1)[0] + "..."
        if not snippet:
            snippet = lead.company
        quote = snippet[:60]
        observation = f"I was drawn to what {lead.company} is building around {snippet}."
        return DraftPersonalization(
            personalized_observation=observation,
            cited_quotes=[quote] if quote else [],
            ungrounded_claims=[],
        )


def fetch_company_site_text(
    domain: str,
    *,
    timeout_seconds: float = 8.0,
    client: httpx.Client | None = None,
) -> str:
    """Fetch visible homepage text for additional grounded context; returns '' on failure."""
    if not domain or domain.endswith(".unknown"):
        return ""
    url = f"https://{domain}"
    owns_client = client is None
    http = client or httpx.Client(
        timeout=timeout_seconds,
        follow_redirects=True,
        headers={"User-Agent": "JobsyOutreachBot/0.1"},
    )
    try:
        resp = http.get(url)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = " ".join(soup.get_text(separator=" ").split())
        return text[:2000]
    except Exception:  # noqa: BLE001
        return ""
    finally:
        if owns_client:
            http.close()


def select_relevant_project(
    lead: Lead, profile: dict[str, Any], extra_context: str = ""
) -> dict[str, Any]:
    """Select the highest-overlap project from config/profile.yaml for the startup's domain."""
    projects: list[dict[str, Any]] = profile.get("candidate", {}).get("projects", [])
    if not projects:
        return {"name": "AI & Backend Systems", "summary": "Built production Python and LLM APIs."}

    haystack = f"{lead.summary} {extra_context}".lower()
    best_project = projects[0]
    best_hits = -1

    for project in projects:
        tags = [str(tag).lower() for tag in project.get("tags", [])]
        hits = sum(1 for tag in tags if re.search(r"\b" + re.escape(tag) + r"\b", haystack))
        if hits > best_hits:
            best_hits = hits
            best_project = project
    return best_project


def _load_template(config_dir: Path, filename: str = "email_template.txt") -> str:
    return (config_dir / filename).read_text(encoding="utf-8")


def _parse_subject_and_body(rendered: str) -> tuple[str, str]:
    lines = rendered.strip().splitlines()
    if lines and lines[0].lower().startswith("subject:"):
        subject = lines[0].split(":", 1)[1].strip()
        body = "\n".join(lines[1:]).lstrip("\n")
        return subject, body
    return "Quick note", rendered.strip()


def compose_email_draft(
    lead: Lead,
    *,
    settings: Settings,
    generator: PersonalizationGeneratorProtocol,
    site_text: str = "",
) -> tuple[EmailDraft, str]:
    """Build a rendered EmailDraft + combined source_text for validation."""
    if lead.id is None or not lead.email:
        raise ValueError(f"Lead {lead.company} must have a persisted id and email before drafting.")

    profile = load_profile_config(settings.config_dir)
    template = _load_template(settings.config_dir, "email_template.txt")

    source_parts = [part for part in (lead.summary.strip(), site_text.strip()) if part]
    source_text = "\n\n".join(source_parts) or f"{lead.company} ({lead.stage})"

    personalization = generator.generate(lead, source_text)
    project = select_relevant_project(lead, profile, extra_context=site_text)
    relevant_line = f"Recently, I built {project['name']}: {project['summary']}"

    first_name = lead.founder_name.strip().split()[0] if lead.founder_name.strip() else "there"
    stage_label = lead.stage if lead.stage and lead.stage != "unknown" else "funding"

    rendered = template.format(
        company=lead.company,
        stage=stage_label,
        founder_first_name=first_name,
        personalized_observation=personalization.personalized_observation.strip(),
        relevant_project_line=relevant_line,
    )
    subject, body = _parse_subject_and_body(rendered)

    draft = EmailDraft(
        lead_id=lead.id,
        to_email=lead.email,
        subject=subject,
        body=body,
        personalized_observation=personalization.personalized_observation.strip(),
        relevant_project=str(project.get("name", "")),
        cited_quotes=personalization.cited_quotes,
        ungrounded_claims=personalization.ungrounded_claims,
    )
    return draft, source_text
