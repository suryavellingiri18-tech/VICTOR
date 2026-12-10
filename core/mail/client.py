"""Strictly Read-Only Gmail REST Sync Client for VICTOR (Stage 7B-2).

Security invariants:
- Locked exclusively to ``https://www.googleapis.com/auth/gmail.readonly``.
- Rejects any credential/token configuration claiming broader scopes (send, compose, modify, trash, delete).
- Exposes NO send, draft, modify, label-write, trash, or delete methods.
- Never writes OAuth secrets, token values, or raw email contents to audit logs or event buses.
- Degrades cleanly to offline cache mode when OAuth credentials/tokens are absent or unreachable.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import html
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request

from core.mail.store import MAX_BODY_CHARS, MailStore

GMAIL_READONLY_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
ALLOWED_GMAIL_SCOPES: frozenset[str] = frozenset({GMAIL_READONLY_SCOPE})
ALLOWED_TOKEN_URIS: frozenset[str] = frozenset(
    {
        "https://oauth2.googleapis.com/token",
        "https://accounts.google.com/o/oauth2/token",
    }
)

DEFAULT_MAIL_CONFIG_DIR = Path.home() / ".victor" / "mail"
DEFAULT_MAIL_CREDENTIALS_PATH = DEFAULT_MAIL_CONFIG_DIR / "credentials.json"
DEFAULT_MAIL_TOKEN_PATH = DEFAULT_MAIL_CONFIG_DIR / "token.json"

_GMAIL_API_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"
_DEFAULT_TOKEN_URI = "https://oauth2.googleapis.com/token"
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def resolve_mail_config_paths(
    *,
    credentials_path: str | Path | None = None,
    token_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve protected local paths for OAuth credentials and token JSON."""
    env_creds = os.environ.get("VICTOR_MAIL_CREDENTIALS_PATH", "").strip()
    env_token = os.environ.get("VICTOR_MAIL_TOKEN_PATH", "").strip()
    c_path = Path(credentials_path) if credentials_path else (Path(env_creds) if env_creds else DEFAULT_MAIL_CREDENTIALS_PATH)
    t_path = Path(token_path) if token_path else (Path(env_token) if env_token else DEFAULT_MAIL_TOKEN_PATH)
    return c_path.expanduser(), t_path.expanduser()


def _parse_scopes(raw: Any) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, str):
        return tuple(s for s in raw.split() if s)
    if isinstance(raw, (list, tuple, set)):
        return tuple(str(s).strip() for s in raw if str(s).strip())
    return ()


def validate_readonly_scopes(scopes: Sequence[str] | str | None) -> tuple[str, ...]:
    """Enforce that only gmail.readonly is ever requested or accepted."""
    parsed = _parse_scopes(scopes)
    if not parsed:
        return (GMAIL_READONLY_SCOPE,)
    disallowed = [s for s in parsed if s not in ALLOWED_GMAIL_SCOPES]
    if disallowed:
        raise PermissionError(
            f"ReadOnlyGmailClient forbids non-readonly scope(s): {', '.join(disallowed)}"
        )
    return tuple(parsed)


def require_explicit_readonly_scopes(scopes: Sequence[str] | str | None) -> tuple[str, ...]:
    """Require an explicit non-empty scope claim containing ONLY gmail.readonly."""
    parsed = _parse_scopes(scopes)
    if not parsed:
        raise PermissionError("OAuth token missing required explicit 'scope' claim.")
    validated = validate_readonly_scopes(parsed)
    if set(validated) != ALLOWED_GMAIL_SCOPES:
        raise PermissionError("OAuth token must authorize https://www.googleapis.com/auth/gmail.readonly only.")
    return validated


def validate_token_uri(raw_uri: Any) -> str:
    """Pin Google OAuth token refresh endpoint strictly to official Google URLs."""
    text = str(raw_uri or "").strip()
    if not text:
        return _DEFAULT_TOKEN_URI
    parsed = urllib.parse.urlsplit(text)
    normalized = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{parsed.path}"
    if (
        parsed.scheme.lower() != "https"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or normalized not in ALLOWED_TOKEN_URIS
    ):
        raise PermissionError(f"Untrusted OAuth token_uri rejected: {text}")
    return normalized


def _decode_b64url(data: str) -> str:
    if not data:
        return ""
    padded = data + "=" * (-len(data) % 4)
    try:
        raw_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
    except Exception:
        return ""
    return raw_bytes.decode("utf-8", errors="replace")


def _extract_body_from_payload(payload: dict[str, Any] | None) -> str:
    if not isinstance(payload, dict):
        return ""
    mime = str(payload.get("mimeType") or "").lower()
    body_obj = payload.get("body")
    body_data = str(body_obj.get("data") or "") if isinstance(body_obj, dict) else ""

    if mime == "text/plain" and body_data:
        return _decode_b64url(body_data).strip()

    parts = payload.get("parts")
    if isinstance(parts, list):
        for sub in parts:
            text = _extract_body_from_payload(sub if isinstance(sub, dict) else None)
            if text and str((sub or {}).get("mimeType") or "").lower() == "text/plain":
                return text
        for sub in parts:
            text = _extract_body_from_payload(sub if isinstance(sub, dict) else None)
            if text:
                return text

    if body_data:
        decoded = _decode_b64url(body_data)
        if mime == "text/html":
            decoded = html.unescape(_HTML_TAG_RE.sub(" ", decoded))
        return " ".join(decoded.split()).strip()
    return ""


def _parse_gmail_message(raw_msg: dict[str, Any]) -> dict[str, Any]:
    payload = raw_msg.get("payload") if isinstance(raw_msg.get("payload"), dict) else {}
    raw_headers = payload.get("headers") if isinstance(payload.get("headers"), list) else []
    headers: dict[str, str] = {}
    for hdr in raw_headers:
        if isinstance(hdr, dict) and hdr.get("name"):
            headers[str(hdr["name"]).strip().lower()] = str(hdr.get("value") or "").strip()

    raw_date = headers.get("date", "")
    received_at = raw_date
    if raw_date:
        try:
            dt = parsedate_to_datetime(raw_date)
            if dt is not None:
                received_at = dt.isoformat()
        except Exception:
            received_at = raw_date
    elif raw_msg.get("internalDate"):
        received_at = str(raw_msg["internalDate"])

    body_text = _extract_body_from_payload(payload)[:MAX_BODY_CHARS]
    return {
        "msg_id": str(raw_msg.get("id") or "").strip(),
        "thread_id": str(raw_msg.get("threadId") or "").strip(),
        "sender": headers.get("from", ""),
        "subject": headers.get("subject", ""),
        "received_at": received_at,
        "snippet": str(raw_msg.get("snippet") or "").strip(),
        "body_text": body_text,
        "labels": [str(x) for x in (raw_msg.get("labelIds") or []) if str(x).strip()],
    }


class ReadOnlyGmailClient:
    """Pure-stdlib read-only Gmail REST client strictly locked to gmail.readonly."""

    SCOPES: tuple[str, ...] = (GMAIL_READONLY_SCOPE,)

    def __init__(
        self,
        store: MailStore | None = None,
        *,
        credentials_path: str | Path | None = None,
        token_path: str | Path | None = None,
        scopes: Sequence[str] | str | None = None,
        timeout_s: float = 5.0,
        urlopen_fn: Callable[..., Any] | None = None,
        now_fn: Callable[[], float] | None = None,
    ) -> None:
        self.scopes = validate_readonly_scopes(scopes)
        self.store = store
        self.credentials_path, self.token_path = resolve_mail_config_paths(
            credentials_path=credentials_path,
            token_path=token_path,
        )
        self.timeout_s = max(0.5, float(timeout_s))
        self._urlopen = urlopen_fn or urllib.request.urlopen
        self._now_fn = now_fn or time.time
        self._cached_access_token: str | None = None
        self._cached_expires_at: float | None = None

    def __repr__(self) -> str:
        return f"ReadOnlyGmailClient(configured={self.is_configured()}, scope={self.scopes[0]!r})"

    def _load_json_dict(self, path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    def is_configured(self) -> bool:
        """Return True only when a readable local OAuth token JSON with explicit readonly scope and trusted token_uri exists."""
        tok = self._load_json_dict(self.token_path)
        if tok is None:
            return False
        raw_scopes = tok.get("scopes") if "scopes" in tok else tok.get("scope")
        try:
            require_explicit_readonly_scopes(raw_scopes)
            creds = self._load_json_dict(self.credentials_path) or {}
            installed = creds.get("installed") or creds.get("web") or {}
            raw_uri = tok.get("token_uri") or installed.get("token_uri")
            if raw_uri:
                validate_token_uri(raw_uri)
        except PermissionError:
            return False
        return bool(str(tok.get("token") or tok.get("access_token") or tok.get("refresh_token") or "").strip())

    @staticmethod
    def _parse_token_expiry(tok: dict[str, Any]) -> float | None:
        raw_exp = tok.get("expires_at")
        if raw_exp is not None and not isinstance(raw_exp, bool):
            try:
                return float(raw_exp)
            except (TypeError, ValueError):
                if isinstance(raw_exp, str):
                    try:
                        iso = raw_exp.strip().replace("Z", "+00:00")
                        dt = datetime.fromisoformat(iso)
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        return dt.timestamp()
                    except ValueError:
                        pass

        raw_expiry = tok.get("expiry")
        if isinstance(raw_expiry, str) and raw_expiry.strip():
            try:
                iso = raw_expiry.strip().replace("Z", "+00:00")
                dt = datetime.fromisoformat(iso)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.timestamp()
            except ValueError:
                pass

        raw_in = tok.get("expires_in")
        raw_issued = tok.get("obtained_at") or tok.get("created_at") or tok.get("issued_at")
        if raw_in is not None and raw_issued is not None:
            try:
                return float(raw_issued) + float(raw_in)
            except (TypeError, ValueError):
                pass
        return None

    def _get_access_token(self, *, force_refresh: bool = False) -> tuple[str | None, str | None]:
        tok = self._load_json_dict(self.token_path)
        if tok is None:
            return None, "OAuth token not configured."

        raw_scopes = tok.get("scopes") if "scopes" in tok else tok.get("scope")
        require_explicit_readonly_scopes(raw_scopes)

        now_ts = float(self._now_fn())
        refresh_token = str(tok.get("refresh_token") or "").strip()

        if (
            not force_refresh
            and self._cached_access_token
            and (self._cached_expires_at is None or now_ts < (self._cached_expires_at - 60.0))
        ):
            return self._cached_access_token, None

        access_token = str(tok.get("token") or tok.get("access_token") or "").strip()
        exp_ts = self._parse_token_expiry(tok)
        expiring_soon = exp_ts is not None and now_ts >= (exp_ts - 60.0)
        already_expired = exp_ts is not None and now_ts >= exp_ts

        if access_token and not force_refresh and not expiring_soon:
            self._cached_access_token = access_token
            self._cached_expires_at = exp_ts
            return access_token, None

        if (force_refresh or expiring_soon) and refresh_token:
            new_tok, err = self._refresh_access_token(tok, refresh_token)
            if new_tok:
                return new_tok, None
            if access_token and not already_expired and not force_refresh:
                return access_token, None
            return None, err

        if access_token and not already_expired and not force_refresh:
            return access_token, None

        if already_expired:
            return None, "OAuth access token expired and no refresh_token is available."

        if not refresh_token:
            return None, "OAuth access token missing."

        return self._refresh_access_token(tok, refresh_token)

    def _refresh_access_token(self, tok: dict[str, Any], refresh_token: str) -> tuple[str | None, str | None]:
        creds = self._load_json_dict(self.credentials_path) or {}
        installed = creds.get("installed") or creds.get("web") or {}
        client_id = str(tok.get("client_id") or installed.get("client_id") or "").strip()
        client_secret = str(tok.get("client_secret") or installed.get("client_secret") or "").strip()
        token_uri = validate_token_uri(tok.get("token_uri") or installed.get("token_uri") or _DEFAULT_TOKEN_URI)
        if not client_id or not client_secret:
            return None, "OAuth refresh credentials incomplete."

        body = urllib.parse.urlencode(
            {
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
                "scope": GMAIL_READONLY_SCOPE,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            token_uri,
            data=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with self._urlopen(req, timeout=self.timeout_s) as resp:
                refreshed = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as exc:
            return None, f"OAuth refresh unavailable: {exc}"

        new_token = str(refreshed.get("access_token") or "").strip()
        if not new_token:
            return None, "OAuth refresh response lacked access_token."
        if refreshed.get("scope"):
            validate_readonly_scopes(refreshed.get("scope"))

        now_ts = float(self._now_fn())
        new_exp_ts: float | None = None
        if refreshed.get("expires_in") is not None:
            try:
                new_exp_ts = now_ts + max(0.0, float(refreshed["expires_in"]))
            except (TypeError, ValueError):
                new_exp_ts = None

        self._cached_access_token = new_token
        self._cached_expires_at = new_exp_ts

        # Persist refreshed access token cleanly back to token_path when possible
        if self.token_path.is_file():
            try:
                updated = dict(tok)
                if "token" in updated:
                    updated["token"] = new_token
                else:
                    updated["access_token"] = new_token
                if refreshed.get("refresh_token"):
                    updated["refresh_token"] = str(refreshed["refresh_token"]).strip()
                if new_exp_ts is not None:
                    updated["expires_at"] = new_exp_ts
                    updated["expiry"] = datetime.fromtimestamp(new_exp_ts, tz=timezone.utc).isoformat()
                self.token_path.write_text(json.dumps(updated), encoding="utf-8")
            except OSError:
                pass

        return new_token, None

    def _api_get_json(self, path_and_query: str, access_token: str) -> dict[str, Any]:
        url = f"{_GMAIL_API_BASE}/{path_and_query.lstrip('/')}"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/json",
            },
            method="GET",
        )
        with self._urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}

    def _api_get_with_retry(self, path_and_query: str) -> tuple[dict[str, Any] | None, str | None]:
        token, err = self._get_access_token()
        if not token:
            return None, err
        try:
            return self._api_get_json(path_and_query, token), None
        except urllib.error.HTTPError as http_err:
            if getattr(http_err, "code", None) == 401:
                self._cached_access_token = None
                self._cached_expires_at = None
                fresh_tok, ref_err = self._get_access_token(force_refresh=True)
                if fresh_tok:
                    try:
                        return self._api_get_json(path_and_query, fresh_tok), None
                    except Exception as retry_exc:
                        return None, str(retry_exc)
                if ref_err:
                    return None, ref_err
            return None, str(http_err)
        except Exception as exc:
            return None, str(exc)

    def fetch_message_ids(self, *, max_results: int = 20, query: str = "") -> tuple[list[str], str | None]:
        """List recent Gmail message IDs in read-only mode."""
        params = {"maxResults": str(max(1, min(50, int(max_results))))}
        if query.strip():
            params["q"] = query.strip()
        qs = urllib.parse.urlencode(params)
        payload, err = self._api_get_with_retry(f"messages?{qs}")
        if err is not None or payload is None:
            return [], f"Gmail list unavailable: {err or 'unknown error'}"
        ids = [
            str(m.get("id")).strip()
            for m in (payload.get("messages") or [])
            if isinstance(m, dict) and str(m.get("id") or "").strip()
        ]
        return ids, None

    def fetch_message(self, msg_id: str) -> tuple[dict[str, Any] | None, str | None]:
        """Fetch a single full read-only Gmail message by ID."""
        clean_id = (msg_id or "").strip()
        if not clean_id:
            return None, "Empty msg_id."
        safe_id = urllib.parse.quote(clean_id, safe="")
        raw_msg, err = self._api_get_with_retry(f"messages/{safe_id}?format=full")
        if err is not None or raw_msg is None:
            return None, f"Gmail read unavailable: {err or 'unknown error'}"
        parsed = _parse_gmail_message(raw_msg)
        return (parsed if parsed.get("msg_id") else None), None

    def sync_recent(self, *, max_results: int = 20, query: str = "") -> dict[str, Any]:
        """Sync recent read-only emails into MailStore; degrades cleanly to offline cache mode."""
        try:
            configured = self.is_configured()
        except PermissionError as exc:
            return {
                "ok": False,
                "configured": False,
                "offline": True,
                "synced": 0,
                "error": str(exc),
            }

        if not configured:
            return {
                "ok": False,
                "configured": False,
                "offline": True,
                "synced": 0,
                "error": "Mail OAuth credentials not configured; using local cache only.",
            }

        try:
            ids, err = self.fetch_message_ids(max_results=max_results, query=query)
        except PermissionError as exc:
            return {
                "ok": False,
                "configured": True,
                "offline": True,
                "synced": 0,
                "error": str(exc),
            }

        if err is not None:
            return {
                "ok": False,
                "configured": True,
                "offline": True,
                "synced": 0,
                "error": err,
            }

        fetched: list[dict[str, Any]] = []
        for mid in ids:
            parsed, msg_err = self.fetch_message(mid)
            if msg_err is None and parsed is not None:
                fetched.append(parsed)

        counts = {"inserted": 0, "updated": 0, "total": len(fetched)}
        if self.store is not None and fetched:
            counts = self.store.upsert_messages(fetched)

        return {
            "ok": True,
            "configured": True,
            "offline": False,
            "synced": len(fetched),
            **counts,
        }
