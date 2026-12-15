"""SalesQL enrichment clients: Streamable HTTP MCP (Free+Paid), REST (Paid), and Mock."""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from jobsy.config import Settings
from jobsy.enrichment.salesql_oauth import SalesQLOAuthError, SalesQLOAuthTokenStore
from jobsy.models import (
    EnrichmentResult,
    Lead,
    SalesQLAccountStatus,
    normalize_domain,
    normalize_founder_name,
    normalize_linkedin_url,
)


class SalesQLError(RuntimeError):
    """Base error raised by SalesQL enrichment adapters."""


class SalesQLRateLimitError(SalesQLError):
    """Raised when SalesQL returns HTTP 429 or exceeds daily/per-minute limits."""


class EnrichmentClientProtocol(Protocol):
    """Protocol implemented by SalesQL MCP, REST, and Mock clients."""

    def lookup_email(self, lead: Lead) -> EnrichmentResult:
        """Look up a business email for a founder lead."""
        ...


def _split_name(full_name: str) -> tuple[str, str]:
    parts = [part for part in full_name.strip().split() if part]
    if not parts:
        return "", ""
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], " ".join(parts[1:])


def _extract_email_from_payload(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    """Parse common SalesQL REST and MCP response shapes into (email, linkedin_url)."""
    person = payload.get("person") if isinstance(payload.get("person"), dict) else payload
    emails = person.get("emails") or payload.get("emails") or []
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
        if chosen_email is None and isinstance(emails[0], dict) and emails[0].get("email"):
            chosen_email = str(emails[0]["email"]).strip()
        elif chosen_email is None and isinstance(emails[0], str):
            chosen_email = emails[0].strip()
    elif isinstance(person.get("email"), str) and person["email"].strip():
        chosen_email = person["email"].strip()

    raw_li = person.get("linkedin_url") or person.get("person_url") or payload.get("linkedin_url")
    linkedin_url = normalize_linkedin_url(str(raw_li)) if raw_li else None
    return chosen_email, linkedin_url


def _parse_int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_mcp_rpc_response(response: httpx.Response) -> dict[str, Any]:
    """Extract JSON-RPC payload from application/json or text/event-stream MCP responses."""
    content_type = response.headers.get("content-type", "").lower()
    if "text/event-stream" in content_type:
        last_message: dict[str, Any] | None = None
        for line in response.text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("data:"):
                continue
            data_str = stripped[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            parsed = json.loads(data_str)
            if isinstance(parsed, dict):
                last_message = parsed
        if last_message is None:
            raise SalesQLError("Empty SSE stream received from SalesQL MCP server.")
        rpc_body = last_message
    else:
        rpc_body = response.json()

    if "error" in rpc_body and rpc_body["error"] is not None:
        err = rpc_body["error"]
        msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        code = err.get("code") if isinstance(err, dict) else None
        if code == 429 or "rate limit" in msg.lower():
            raise SalesQLRateLimitError(f"SalesQL MCP rate limit: {msg}")
        raise SalesQLError(f"SalesQL MCP RPC error: {msg}")

    result = rpc_body.get("result")
    if not isinstance(result, dict):
        return {}

    if result.get("isError"):
        content_items = result.get("content") or []
        msg = (
            str(content_items[0].get("text", "MCP tool error"))
            if content_items and isinstance(content_items[0], dict)
            else "MCP tool error"
        )
        if "rate limit" in msg.lower() or "429" in msg:
            raise SalesQLRateLimitError(msg)
        raise SalesQLError(msg)

    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured

    content = result.get("content") or []
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                text = part["text"].strip()
                if text.startswith("{") or text.startswith("["):
                    try:
                        decoded = json.loads(text)
                        if isinstance(decoded, dict):
                            return decoded
                        return {"items": decoded}
                    except json.JSONDecodeError:
                        return {"text": text}
    return result


class SalesQLStreamableMCPTransport:
    """Streamable HTTP JSON-RPC client for SalesQL MCP (https://mcp.salesql.com/mcp)."""

    def __init__(
        self,
        api_key: str = "",
        *,
        token_provider: Callable[[bool], str] | None = None,
        mcp_url: str = "https://mcp.salesql.com/mcp",
        max_retries: int = 3,
        base_backoff_seconds: float = 1.0,
        timeout_seconds: float = 20.0,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key and token_provider is None:
            raise SalesQLError(
                "Either SALESQL_API_KEY or an OAuth token_provider is required for SalesQL MCP."
            )
        self.api_key = api_key
        self._token_provider = token_provider
        self.mcp_url = mcp_url
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self.timeout_seconds = timeout_seconds
        self._client = client
        self._sleep = sleep_fn
        self._session_id: str | None = None
        self._initialized = False
        self._rpc_id = 0

    def _next_id(self) -> int:
        self._rpc_id += 1
        return self._rpc_id

    def _resolve_bearer(self, *, force_refresh: bool = False) -> str:
        if self.api_key:
            return self.api_key
        assert self._token_provider is not None
        try:
            return self._token_provider(force_refresh)
        except SalesQLOAuthError as exc:
            raise SalesQLError(str(exc)) from exc

    def _headers(self, *, force_refresh: bool = False) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._resolve_bearer(force_refresh=force_refresh)}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    def _post_with_retry(self, http: httpx.Client, payload: dict[str, Any]) -> httpx.Response:
        last_exc: Exception | None = None
        refreshed_on_401 = False
        for attempt in range(self.max_retries + 1):
            try:
                resp = http.post(
                    self.mcp_url,
                    json=payload,
                    headers=self._headers(force_refresh=refreshed_on_401),
                )
                session_hdr = resp.headers.get("mcp-session-id")
                if session_hdr:
                    self._session_id = session_hdr

                if (
                    resp.status_code == 401
                    and self._token_provider is not None
                    and not refreshed_on_401
                ):
                    refreshed_on_401 = True
                    resp = http.post(
                        self.mcp_url,
                        json=payload,
                        headers=self._headers(force_refresh=True),
                    )
                    session_hdr = resp.headers.get("mcp-session-id")
                    if session_hdr:
                        self._session_id = session_hdr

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
                        raise SalesQLRateLimitError("SalesQL MCP rate limit (HTTP 429) exhausted.")
                    resp.raise_for_status()

                resp.raise_for_status()
                return resp
            except SalesQLRateLimitError:
                raise
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    self._sleep(self.base_backoff_seconds * (2**attempt))
                    continue
                raise SalesQLError(f"SalesQL MCP HTTP failure: {exc}") from exc
        raise SalesQLError(f"SalesQL MCP request failed: {last_exc}")

    def _ensure_initialized(self, http: httpx.Client) -> None:
        if self._initialized:
            return
        init_payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "jobsy", "version": "0.1.0"},
            },
        }
        resp = self._post_with_retry(http, init_payload)
        _parse_mcp_rpc_response(resp)
        with contextlib.suppress(httpx.HTTPError):
            http.post(
                self.mcp_url,
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                headers=self._headers(),
            )
        self._initialized = True

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute an MCP `tools/call` over Streamable HTTP."""
        owns_client = self._client is None
        http = self._client or httpx.Client(timeout=self.timeout_seconds)
        try:
            self._ensure_initialized(http)
            rpc_payload = {
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            }
            resp = self._post_with_retry(http, rpc_payload)
            return _parse_mcp_rpc_response(resp)
        finally:
            if owns_client:
                http.close()


class SalesQLRestClient:
    """SalesQL HTTP REST client (paid Basic+ plans) with retry + backoff."""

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
                        return EnrichmentResult(found=False, credits_consumed=0, source="salesql")

                    resp.raise_for_status()
                    payload = resp.json()
                    email, li_url = _extract_email_from_payload(payload)
                    return EnrichmentResult(
                        found=bool(email),
                        email=email,
                        founder_linkedin_url=li_url,
                        credits_consumed=1 if email else 0,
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


def _pick_matching_person(lead: Lead, search_payload: dict[str, Any]) -> dict[str, Any] | None:
    """Select a confident founder match from `search_people` results."""
    candidates = (
        search_payload.get("people")
        or search_payload.get("results")
        or search_payload.get("items")
        or []
    )
    if not isinstance(candidates, list) or not candidates:
        return None

    target_name = normalize_founder_name(lead.founder_name)
    target_domain = normalize_domain(lead.domain)
    target_company = lead.company.strip().lower()

    for person in candidates:
        if not isinstance(person, dict):
            continue
        full_name = str(
            person.get("full_name")
            or f"{person.get('first_name', '')} {person.get('last_name', '')}"
        )
        cand_name = normalize_founder_name(full_name)
        if target_name and cand_name != target_name:
            continue

        org = person.get("organization") if isinstance(person.get("organization"), dict) else {}
        cand_domain = normalize_domain(
            str(
                person.get("organization_domain")
                or org.get("website_domain")
                or org.get("domain")
                or ""
            )
        )
        cand_company = str(
            person.get("company") or person.get("organization_name") or org.get("name") or ""
        ).lower()
        domain_ok = (
            not target_domain
            or target_domain.endswith(".unknown")
            or (cand_domain == target_domain)
        )
        company_ok = target_company and target_company in cand_company
        if domain_ok or company_ok:
            return person
    return None


class SalesQLMCPClient:
    """Free-tier compatible SalesQL MCP client.

    Uses 0-credit `get_account_status` and `search_people` (to resolve LinkedIn URL /
    person_id when LinkedIn URL is missing), then calls `enrich_person` (1 credit on match,
    0 credits on miss).
    """

    def __init__(
        self,
        mcp_caller: Callable[[str, dict[str, Any]], dict[str, Any]],
        *,
        enrich_tool: str = "enrich_person",
        search_tool: str = "search_people",
        status_tool: str = "get_account_status",
        request_delay_seconds: float = 0.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._caller = mcp_caller
        self._enrich_tool = enrich_tool
        self._search_tool = search_tool
        self._status_tool = status_tool
        self._request_delay = request_delay_seconds
        self._sleep = sleep_fn

    def get_account_status(self) -> SalesQLAccountStatus:
        """Query live Free/Paid quota and rate limits (costs 0 credits)."""
        payload = self._caller(self._status_tool, {})
        raw_credits = payload.get("credits")
        credits_block = raw_credits if isinstance(raw_credits, dict) else {}
        limits_block = (
            payload.get("rate_limits") if isinstance(payload.get("rate_limits"), dict) else {}
        )
        enrich_limits = (
            limits_block.get("persons/enrich")
            if isinstance(limits_block.get("persons/enrich"), dict)
            else {}
        )
        direct_credits = raw_credits if not isinstance(raw_credits, dict) else None
        return SalesQLAccountStatus(
            plan=str(payload.get("plan") or payload.get("tier") or "free").lower(),
            credits_remaining=_parse_int_or_none(
                payload.get("credits_remaining")
                if payload.get("credits_remaining") is not None
                else (
                    payload.get("remaining_credits")
                    if payload.get("remaining_credits") is not None
                    else (
                        direct_credits
                        if direct_credits is not None
                        else credits_block.get("remaining")
                    )
                )
            ),
            daily_limit=_parse_int_or_none(
                payload.get("daily_limit")
                or enrich_limits.get("daily")
                or limits_block.get("daily_limit")
            ),
            daily_remaining=_parse_int_or_none(
                payload.get("daily_remaining") or limits_block.get("daily_remaining")
            ),
            per_minute_limit=_parse_int_or_none(
                payload.get("per_minute_limit")
                or enrich_limits.get("minute")
                or limits_block.get("per_minute_limit")
            ),
        )

    def lookup_email(self, lead: Lead) -> EnrichmentResult:
        linkedin_url = lead.founder_linkedin_url

        if not linkedin_url:
            search_params: dict[str, Any] = {
                "full_names": [lead.founder_name],
                "has_emails": True,
            }
            search_payload = self._caller(self._search_tool, {"params": search_params})
            matched = _pick_matching_person(lead, search_payload)
            if matched is None:
                return EnrichmentResult(
                    found=False,
                    email=None,
                    credits_consumed=0,
                    source="salesql_mcp",
                )
            raw_li = matched.get("linkedin_url") or matched.get("person_url")
            linkedin_url = normalize_linkedin_url(str(raw_li)) if raw_li else None
            if self._request_delay > 0:
                self._sleep(self._request_delay)

        enrich_params: dict[str, Any] = {}
        if linkedin_url:
            enrich_params["linkedin_url"] = linkedin_url
        else:
            first_name, last_name = _split_name(lead.founder_name)
            enrich_params = {
                "first_name": first_name,
                "full_name": lead.founder_name,
                "organization_name": lead.company,
            }
            if last_name:
                enrich_params["last_name"] = last_name
            if lead.domain and not lead.domain.endswith(".unknown"):
                enrich_params["organization_domain"] = lead.domain

        payload = self._caller(self._enrich_tool, {"params": enrich_params})
        email, parsed_li = _extract_email_from_payload(payload)
        return EnrichmentResult(
            found=bool(email),
            email=email,
            founder_linkedin_url=parsed_li or linkedin_url,
            credits_consumed=1 if email else 0,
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
            return EnrichmentResult(
                found=bool(email),
                email=email,
                credits_consumed=1 if email else 0,
                source="salesql_mock",
            )
        if lead.domain in self.not_found_domains or lead.domain.endswith(".unknown"):
            return EnrichmentResult(
                found=False,
                email=None,
                credits_consumed=0,
                source="salesql_mock",
            )

        first_name, _ = _split_name(lead.founder_name)
        local = "".join(ch for ch in first_name.lower() if ch.isalnum()) or "founder"
        return EnrichmentResult(
            found=True,
            email=f"{local}@{lead.domain}",
            credits_consumed=1,
            source="salesql_mock",
        )


def build_enrichment_client(settings: Settings) -> EnrichmentClientProtocol:
    """Instantiate configured enrichment client (defaulting to Mock in dry-run)."""
    provider = settings.salesql_provider.strip().lower()
    if settings.dry_run or provider == "mock":
        return MockSalesQLClient()
    if provider == "mcp":
        token_provider: Callable[[bool], str] | None = None
        if not settings.salesql_api_key:
            store = SalesQLOAuthTokenStore(settings.salesql_token_path)

            def _oauth_token(force_refresh: bool) -> str:
                return store.get_access_token(force_refresh=force_refresh)

            token_provider = _oauth_token

        transport = SalesQLStreamableMCPTransport(
            settings.salesql_api_key,
            token_provider=token_provider,
            mcp_url=settings.salesql_mcp_url,
        )
        return SalesQLMCPClient(
            transport.call_tool,
            request_delay_seconds=settings.salesql_request_delay_seconds,
        )
    if provider == "rest":
        return SalesQLRestClient(
            settings.salesql_api_key,
            base_url=settings.salesql_base_url,
        )
    raise SalesQLError(
        f"Unsupported SALESQL_PROVIDER={provider!r}. Expected 'mock', 'mcp', or 'rest'."
    )
