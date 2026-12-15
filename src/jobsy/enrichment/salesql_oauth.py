"""OAuth 2.1 + PKCE + Dynamic Client Registration for SalesQL Free-tier MCP."""

from __future__ import annotations

import base64
import hashlib
import http.server
import re
import secrets
import threading
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
from pydantic import BaseModel

_WWW_RESOURCE_RE = re.compile(r'resource_metadata="([^"]+)"')


class SalesQLOAuthError(RuntimeError):
    """Raised when SalesQL OAuth discovery, login, or token refresh fails."""


class SalesQLOAuthToken(BaseModel):
    """Persisted OAuth 2.1 token payload stored outside the repository."""

    access_token: str
    refresh_token: str | None = None
    token_type: str = "Bearer"
    expires_at: float | None = None
    client_id: str
    client_secret: str | None = None
    token_endpoint: str
    scope: str = ""

    def is_expired(self, *, skew_seconds: int = 60, now: float | None = None) -> bool:
        if self.expires_at is None:
            return False
        current = time.time() if now is None else now
        return current >= (self.expires_at - skew_seconds)


@dataclass
class OAuthServerMetadata:
    """Discovered RFC 9728 / RFC 8414 OAuth endpoints for an MCP server."""

    resource_url: str
    authorization_server: str
    authorization_endpoint: str
    token_endpoint: str
    registration_endpoint: str | None = None
    scopes_supported: list[str] | None = None


def generate_pkce_pair() -> tuple[str, str]:
    """Generate RFC 7636 (code_verifier, S256 code_challenge)."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return verifier, challenge


def _origin_of(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}"


def discover_oauth_metadata(
    mcp_url: str,
    *,
    client: httpx.Client | None = None,
) -> OAuthServerMetadata:
    """Discover OAuth 2.1 authorization/token/registration endpoints for `mcp_url`."""
    owns_client = client is None
    http = client or httpx.Client(timeout=15.0, follow_redirects=True)
    try:
        resource_meta_url: str | None = None
        probe = http.post(
            mcp_url,
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            headers={"Accept": "application/json, text/event-stream"},
        )
        if probe.status_code == 401:
            www_auth = probe.headers.get("www-authenticate", "")
            match = _WWW_RESOURCE_RE.search(www_auth)
            if match:
                resource_meta_url = match.group(1)

        origin = _origin_of(mcp_url)
        candidates = [
            *([] if not resource_meta_url else [resource_meta_url]),
            f"{origin}/.well-known/oauth-protected-resource",
            f"{origin}/.well-known/oauth-protected-resource{urlparse(mcp_url).path}",
        ]

        resource_meta: dict[str, Any] | None = None
        for cand in candidates:
            resp = http.get(cand)
            if resp.status_code == 200:
                resource_meta = resp.json()
                break

        if resource_meta and resource_meta.get("authorization_servers"):
            auth_server = str(resource_meta["authorization_servers"][0]).rstrip("/")
            scopes = resource_meta.get("scopes_supported")
        else:
            auth_server = origin
            scopes = None

        auth_meta: dict[str, Any] | None = None
        for suffix in (
            "/.well-known/oauth-authorization-server",
            "/.well-known/openid-configuration",
        ):
            resp = http.get(f"{auth_server}{suffix}")
            if resp.status_code == 200:
                auth_meta = resp.json()
                break

        if (
            not auth_meta
            or not auth_meta.get("authorization_endpoint")
            or not auth_meta.get("token_endpoint")
        ):
            raise SalesQLOAuthError(
                f"Could not discover OAuth 2.1 authorization metadata for {mcp_url}."
            )

        return OAuthServerMetadata(
            resource_url=mcp_url,
            authorization_server=auth_server,
            authorization_endpoint=str(auth_meta["authorization_endpoint"]),
            token_endpoint=str(auth_meta["token_endpoint"]),
            registration_endpoint=(
                str(auth_meta["registration_endpoint"])
                if auth_meta.get("registration_endpoint")
                else None
            ),
            scopes_supported=[str(s) for s in scopes] if isinstance(scopes, list) else None,
        )
    finally:
        if owns_client:
            http.close()


def register_dynamic_client(
    registration_endpoint: str,
    redirect_uri: str,
    *,
    client: httpx.Client | None = None,
) -> tuple[str, str | None]:
    """Perform RFC 7591 Dynamic Client Registration for a public PKCE CLI client."""
    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    try:
        resp = http.post(
            registration_endpoint,
            json={
                "client_name": "Jobsy Outreach CLI",
                "redirect_uris": [redirect_uri],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        client_id = str(payload.get("client_id") or "").strip()
        if not client_id:
            raise SalesQLOAuthError("Dynamic client registration did not return a client_id.")
        secret = str(payload["client_secret"]) if payload.get("client_secret") else None
        return client_id, secret
    finally:
        if owns_client:
            http.close()


def _exchange_token_request(
    token_endpoint: str,
    form_data: dict[str, str],
    *,
    client_id: str,
    client_secret: str | None = None,
    client: httpx.Client | None = None,
) -> SalesQLOAuthToken:
    owns_client = client is None
    http = client or httpx.Client(timeout=15.0)
    try:
        payload = {**form_data, "client_id": client_id}
        if client_secret:
            payload["client_secret"] = client_secret
        resp = http.post(
            token_endpoint,
            data=payload,
            headers={"Accept": "application/json"},
        )
        if resp.status_code >= 400:
            raise SalesQLOAuthError(
                f"OAuth token exchange failed ({resp.status_code}): {resp.text}"
            )
        raw = resp.json()
        access_token = str(raw.get("access_token") or "").strip()
        if not access_token:
            raise SalesQLOAuthError("OAuth token response missing access_token.")
        expires_in = raw.get("expires_in")
        expires_at = (
            time.time() + float(expires_in) if isinstance(expires_in, (int, float)) else None
        )
        return SalesQLOAuthToken(
            access_token=access_token,
            refresh_token=raw.get("refresh_token") or form_data.get("refresh_token"),
            token_type=str(raw.get("token_type") or "Bearer"),
            expires_at=expires_at,
            client_id=client_id,
            client_secret=client_secret,
            token_endpoint=token_endpoint,
            scope=str(raw.get("scope") or ""),
        )
    finally:
        if owns_client:
            http.close()


class SalesQLOAuthTokenStore:
    """Loads, caches, and auto-refreshes SalesQL OAuth 2.1 tokens on disk."""

    def __init__(
        self,
        token_path: Path,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self.token_path = token_path
        self._client = client

    def load(self) -> SalesQLOAuthToken | None:
        if not self.token_path.exists():
            return None
        return SalesQLOAuthToken.model_validate_json(self.token_path.read_text(encoding="utf-8"))

    def save(self, token: SalesQLOAuthToken) -> None:
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        self.token_path.write_text(token.model_dump_json(indent=2), encoding="utf-8")

    def get_access_token(self, *, force_refresh: bool = False) -> str:
        """Return a valid Bearer access token, refreshing automatically when needed."""
        token = self.load()
        if token is None:
            raise SalesQLOAuthError(
                f"SalesQL OAuth token not found at {self.token_path}. "
                "Run `uv run jobsy salesql-login` to sign in with your free SalesQL account."
            )

        if not force_refresh and not token.is_expired():
            return token.access_token

        if not token.refresh_token:
            raise SalesQLOAuthError(
                "SalesQL OAuth access token expired and no refresh_token is stored. "
                "Run `uv run jobsy salesql-login` again."
            )

        refreshed = _exchange_token_request(
            token.token_endpoint,
            {
                "grant_type": "refresh_token",
                "refresh_token": token.refresh_token,
            },
            client_id=token.client_id,
            client_secret=token.client_secret,
            client=self._client,
        )
        self.save(refreshed)
        return refreshed.access_token


def run_salesql_oauth_login(
    *,
    mcp_url: str,
    token_path: Path,
    open_browser: Callable[[str], bool] = webbrowser.open,
    timeout_seconds: int = 180,
    client: httpx.Client | None = None,
) -> SalesQLOAuthToken:
    """Run one-time OAuth 2.1 + PKCE browser login and save tokens to `token_path`."""
    meta = discover_oauth_metadata(mcp_url, client=client)

    result_box: dict[str, str] = {}
    done_event = threading.Event()
    expected_state = secrets.token_urlsafe(24)

    class _CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/callback":
                self.send_response(404)
                self.end_headers()
                return
            qs = parse_qs(parsed.query)
            if "error" in qs:
                result_box["error"] = qs["error"][0]
            elif "code" in qs:
                result_box["code"] = qs["code"][0]
                result_box["state"] = qs.get("state", [""])[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(
                b"<html><body><h3>SalesQL login complete. "
                b"You can close this tab.</h3></body></html>"
            )
            done_event.set()

        def log_message(self, _format: str, *_args: object) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _CallbackHandler)
    port = server.server_port
    redirect_uri = f"http://127.0.0.1:{port}/callback"

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        if not meta.registration_endpoint:
            raise SalesQLOAuthError(
                "SalesQL auth server did not expose a Dynamic Client Registration endpoint."
            )
        client_id, client_secret = register_dynamic_client(
            meta.registration_endpoint,
            redirect_uri,
            client=client,
        )
        verifier, challenge = generate_pkce_pair()
        params: dict[str, str] = {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": expected_state,
            "resource": mcp_url,
        }
        if meta.scopes_supported:
            params["scope"] = " ".join(meta.scopes_supported)

        auth_url = f"{meta.authorization_endpoint}?{urlencode(params)}"
        open_browser(auth_url)

        if not done_event.wait(timeout=timeout_seconds):
            raise SalesQLOAuthError("Timed out waiting for SalesQL browser login callback.")
        if "error" in result_box:
            raise SalesQLOAuthError(f"SalesQL OAuth denied: {result_box['error']}")
        if result_box.get("state") != expected_state:
            raise SalesQLOAuthError("OAuth state mismatch during SalesQL callback.")

        code = result_box.get("code", "")
        token = _exchange_token_request(
            meta.token_endpoint,
            {
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": redirect_uri,
                "code_verifier": verifier,
                "resource": mcp_url,
            },
            client_id=client_id,
            client_secret=client_secret,
            client=client,
        )
        SalesQLOAuthTokenStore(token_path, client=client).save(token)
        return token
    finally:
        server.shutdown()
        server.server_close()
