"""Strict deterministic validation for FR7 outreach drafts."""

from __future__ import annotations

import re

from jobsy.models import DraftValidationResult, EmailDraft, Lead

_PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\{[a-zA-Z0-9_]+\}"),
    re.compile(r"\[[A-Z0-9 _-]{3,}\]"),
)

_FORBIDDEN_OBSERVATION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bcongrat(?:s|ulations?)\b", re.IGNORECASE), "congratulations"),
    (
        re.compile(r"\b(?:raised|raising|secured|bagged|snagged)\b", re.IGNORECASE),
        "funding announcement",
    ),
    (
        re.compile(r"\b(?:seed|pre-seed|series\s+[a-d]|funding)\s+round\b", re.IGNORECASE),
        "funding round",
    ),
    (
        re.compile(r"\b(?:valuation|led by|investors?)\b", re.IGNORECASE),
        "funding/investor mention",
    ),
)


def count_words(text: str) -> int:
    """Count whitespace-separated words in email body."""
    return len(text.split())


def validate_email_draft(
    draft: EmailDraft,
    lead: Lead,
    *,
    source_text: str = "",
    max_words: int = 150,
    require_citations: bool = False,
) -> DraftValidationResult:
    """Reject drafts with missing placeholders, wrong company/founder name, or >150 words."""
    errors: list[str] = []

    if not draft.subject.strip():
        errors.append("Draft subject is empty.")
    if not draft.body.strip():
        errors.append("Draft body is empty.")

    combined = f"{draft.subject}\n{draft.body}"
    for pattern in _PLACEHOLDER_PATTERNS:
        found = pattern.findall(combined)
        if found:
            errors.append(f"Unresolved placeholder(s): {', '.join(found)}")

    word_count = count_words(draft.body)
    if word_count > max_words:
        errors.append(f"Draft body exceeds {max_words} words ({word_count} words).")

    company_clean = lead.company.strip()
    if company_clean and company_clean.lower() not in combined.lower():
        errors.append(f"Missing target company name {company_clean!r} in draft.")

    first_name = lead.founder_name.strip().split()[0] if lead.founder_name.strip() else ""
    if first_name and first_name.lower() != "unknown":
        if first_name.lower() not in draft.body.lower():
            errors.append(f"Missing founder first name {first_name!r} in draft body.")
    else:
        errors.append("Founder name is missing or unknown.")

    if draft.ungrounded_claims:
        errors.append("Draft contains ungrounded claims: " + "; ".join(draft.ungrounded_claims))

    if not draft.personalized_observation.strip():
        errors.append("Personalized observation is empty.")
    else:
        for pattern, label in _FORBIDDEN_OBSERVATION_PATTERNS:
            if pattern.search(draft.personalized_observation):
                errors.append(f"Personalized observation must focus on product/tech, not {label}.")

    if require_citations and not draft.cited_quotes:
        errors.append("LLM draft has no cited source quotes.")

    if source_text and draft.cited_quotes:
        source_lower = " ".join(source_text.lower().split())
        for quote in draft.cited_quotes:
            q_norm = " ".join(quote.lower().split())
            if len(q_norm) >= 6 and q_norm not in source_lower:
                errors.append(f"Cited quote not found in source text: {quote!r}")

    return DraftValidationResult(
        is_valid=len(errors) == 0,
        word_count=word_count,
        errors=errors,
    )
