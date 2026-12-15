"""SalesQL enrichment clients with daily rate limits and exponential backoff (FR6)."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from jobsy.config import Settings
from jobsy.models import EnrichmentResult, Lead, normalize_linkedin_url


class SalesQLError(RuntimeError):
    """Base error raised by SalesQL enrichment adapters."""


class SalesQLRateLimitError(SalesQLError):
    """Raised when SalesQL returns HTTP 429 or exceeds daily limits."""


class EnrichmentClientProtocol(Protocol):
    """Protocol implemented by SalesQL REST, MCP, and Mock clients."""

    def lookup_email(self, lead: Lead) -> EnrichmentResult:
        """Look up a business email for a founder lead (1 credit per reveal)."""
        ...


def _split_name(full_name: str) -> tuple[str, str]:
    parts = [part for part in full_name.strip().split() if part]
    if not parts:
        return "", ""
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], " ".join(parts[1:])


def _extract_email_from_payload(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    """Parse common SalesQL response shapes into (email, linkedin_url)."""
    emails = payload.get("emails") or []
    chosen_email: str | None = None
    if isinstance(emails, list) and emails:
        for item in emails:
            if (
                isinstance(item, dict)
                and item.get("email")
                and str(item.get("status", "")).lower() in {"valid", "verified", ""}
            ):
                chosen_email = str(item["email"]).strip()
                break
        if chosen_email is None and isinstance(emails[0], str):
            chosen_email = emails[0].strip()
    elif isinstance(payload.get("email"), str) and payload["email"].strip():
        chosen_email = payload["email"].strip()

    raw_li = payload.get("linkedin_url") or payload.get("person_url")
    linkedin_url = normalize_linkedin_url(str(raw_li)) if raw_li else None
    return chosen_email, linkedin_url


class SalesQLRestClient:
    """SalesQL HTTP REST client with retry + exponential backoff on 429/5xx."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api-public.salesql.com/v1",
        max_retries: int = 3,
        base_backoff_seconds: float = 1.0,
        timeout_seconds: float = 15.0,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise SalesQLError("SALESQL_API_KEY is required for SalesQLRestClient.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.timeout_seconds = timeout_seconds
        self._client = client
        self._sleep = sleep_fn

    def lookup_email(self, lead: Lead) -> EnrichmentResult:
        first_name, last_name = _split_name(lead.founder_name)
        params: dict[str, str] = {}
        if lead.founder_linkedin_url:
            params["linkedin_url"] = lead.founder_linkedin_url
        else:
            params["first_name"] = first_name
            if last_name:
                params["last_name"] = last_name
            params["organization_name"] = lead.company
            if lead.domain and not lead.domain.endswith(".unknown"):
                params["organization_domain"] = lead.domain

        url = f"{self.base_url}/persons/enrich"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
        }

        owns_client = self._client is None
        http = self._client or httpx.Client(timeout=self.timeout_seconds)
        try:
            last_exc: Exception | None = None
            for attempt in range(self.max_retries + 1):
                try:
                    resp = http.get(url, params=params, headers=headers)
                    if resp.status_code == 429 or 500 <= resp.status_code < 600:
                        if attempt < self.max_retries:
                            retry_after = resp.headers.get("Retry-After")
                            delay = (
                                float(retry_after)
                                if retry_after and retry_after.isdigit()
                                else self.base_backoff_seconds * (2**attempt)
                            )
                            self._sleep(delay)
                            continue
                        if resp.status_code == 429:
                            raise SalesQLRateLimitError("SalesQL rate limit (HTTP 429) exhausted.")
                        resp.raise_for_status()

                    if resp.status_code == 404:
                        return EnrichmentResult(found=False, source="salesql_rest")

                    resp.raise_for_status()
                    payload = resp.json()
                    email, li_url = _extract_email_from_payload(payload)
                    return EnrichmentResult(
                        found=bool(email),
                        email=email,
                        founder_linkedin_url=li_url,
                        source="salesql_rest",
                    )
                except SalesQLRateLimitError:
                    raise
                except httpx.HTTPError as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        self._sleep(self.base_backoff_seconds * (2**attempt))
                        continue
                    raise SalesQLError(f"SalesQL HTTP failure: {exc}") from exc

            raise SalesQLError(f"SalesQL lookup failed: {last_exc}")
        finally:
            if owns_client:
                http.close()


class SalesQLMCPClient:
    """Adapter wrapping a SalesQL MCP tool-invoker callable."""

    def __init__(
        self,
        mcp_caller: Callable[[str, dict[str, Any]], dict[str, Any]],
        *,
        tool_name: str = "enrich_person",
    ) -> None:
        self._caller = mcp_caller
        self._tool_name = tool_name

    def lookup_email(self, lead: Lead) -> EnrichmentResult:
        first_name, last_name = _split_name(lead.founder_name)
        args: dict[str, Any] = {
            "first_name": first_name,
            "last_name": last_name,
            "company": lead.company,
            "domain": lead.domain,
        }
        if lead.founder_linkedin_url:
            args["linkedin_url"] = lead.founder_linkedin_url
        payload = self._caller(self._tool_name, args)
        email, li_url = _extract_email_from_payload(payload)
        return EnrichmentResult(
            found=bool(email),
            email=email,
            founder_linkedin_url=li_url,
            source="salesql_mcp",
        )


class MockSalesQLClient:
    """Deterministic offline enrichment client for dry-runs and unit tests."""

    def __init__(
        self,
        *,
        overrides: dict[str, str | None] | None = None,
        not_found_domains: set[str] | None = None,
    ) -> None:
        self.overrides = overrides or {}
        self.not_found_domains = not_found_domains or set()
        self.calls: list[str] = []

    def lookup_email(self, lead: Lead) -> EnrichmentResult:
        self.calls.append(f"{lead.domain}:{lead.founder_name}")
        if lead.domain in self.overrides:
            email = self.overrides[lead.domain]
            return EnrichmentResult(found=bool(email), email=email, source="salesql_mock")
        if lead.domain in self.not_found_domains or lead.domain.endswith(".unknown"):
            return EnrichmentResult(found=False, email=None, source="salesql_mock")

        first_name, _ = _split_name(lead.founder_name)
        local = "".join(ch for ch in first_name.lower() if ch.isalnum()) or "founder"
        return EnrichmentResult(
            found=True,
            email=f"{local}@{lead.domain}",
            source="salesql_mock",
        )


def build_enrichment_client(settings: Settings) -> EnrichmentClientProtocol:
    """Instantiate configured enrichment client (defaulting to Mock in dry-run)."""
    provider = settings.salesql_provider.strip().lower()
    if settings.dry_run or provider == "mock":
        return MockSalesQLClient()
    if provider == "rest":
        return SalesQLRestClient(
            settings.salesql_api_key,
            base_url=settings.salesql_base_url,
        )
    raise SalesQLError(
        f"Unsupported SALESQL_PROVIDER={provider!r} or missing MCP caller injection."
    )
