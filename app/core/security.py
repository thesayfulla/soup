"""Job identifiers and bearer tokens.

Tokens are 256-bit random values from ``secrets``. Only their SHA-256 digest is
stored; verification uses a constant-time comparison. Every authentication
failure (missing header, malformed header, wrong token, another job's token,
unknown job) is reported identically by the API layer (HTTP 404).
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

_DUMMY_DIGEST = hashlib.sha256(b"soup-backend-dummy").hexdigest()


def new_job_id() -> str:
    return "job-" + secrets.token_hex(12)


def new_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_token(token: str | None, stored_digest: str | None) -> bool:
    """Constant-time check; also burns the same work when the job does not exist."""
    candidate = hash_token(token) if token else _DUMMY_DIGEST
    reference = stored_digest if stored_digest is not None else _DUMMY_DIGEST
    ok = hmac.compare_digest(candidate, reference)
    return ok and token is not None and stored_digest is not None


def parse_bearer(header_value: str | None) -> str | None:
    """Return the token of an ``Authorization: Bearer <token>`` header, else None."""
    if not header_value:
        return None
    parts = header_value.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None
