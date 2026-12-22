"""Reusable validation, formatting, and security helpers for FaizalAI."""

from __future__ import annotations

import hashlib
import html
import re
from datetime import datetime, timezone
from pathlib import Path

_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")
_BEARER_PATTERN = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_QUERY_KEY_PATTERN = re.compile(r"([?&](?:key|api_key)=)[^&\s]+", re.IGNORECASE)


def validate_user_message(
    raw_text: str | None,
    max_length: int = 4000,
) -> tuple[bool, str, str]:
    """Validate and normalize a user chat message.

    Returns:
        A tuple of (is_valid, cleaned_text, error_message).
    """
    if raw_text is None:
        return False, "", "Please enter a message before sending."

    cleaned = raw_text.strip()
    if not cleaned:
        return False, "", "Please enter a message before sending."

    if len(cleaned) > max_length:
        return (
            False,
            "",
            f"Your message is too long ({len(cleaned):,} characters). "
            f"Please keep it under {max_length:,} characters.",
        )

    return True, cleaned, ""


def compute_message_hash(text: str) -> str:
    """Return a short deterministic SHA-256 fingerprint for deduplication."""
    normalized = " ".join(text.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Remove potential API keys, bearer tokens, or secret query params from text."""
    if not text:
        return ""
    scrubbed = _API_KEY_PATTERN.sub("[REDACTED_API_KEY]", text)
    scrubbed = _BEARER_PATTERN.sub(r"\1[REDACTED_TOKEN]", scrubbed)
    scrubbed = _QUERY_KEY_PATTERN.sub(r"\1[REDACTED]", scrubbed)
    for secret in extra_secrets:
        if secret and len(secret) >= 8 and secret in scrubbed:
            scrubbed = scrubbed.replace(secret, "[REDACTED_API_KEY]")
    return scrubbed


def escape_html(text: str) -> str:
    """Escape untrusted text for safe insertion inside HTML templates."""
    return html.escape(text, quote=True)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def format_timestamp(iso_timestamp: str | None) -> str:
    """Format an ISO-8601 timestamp into a concise local-friendly HH:MM string."""
    if not iso_timestamp:
        return ""
    try:
        dt = datetime.fromisoformat(iso_timestamp)
        if dt.tzinfo is not None:
            dt = dt.astimezone()
        return dt.strftime("%I:%M %p").lstrip("0")
    except ValueError:
        return ""


def truncate_text(text: str, max_chars: int = 40) -> str:
    """Truncate text cleanly for sidebar titles without breaking mid-word abruptly."""
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(1, max_chars - 1)].rstrip() + "…"


def load_logo_bytes(logo_path: Path) -> bytes | None:
    """Read logo image bytes if the asset exists, returning None otherwise."""
    try:
        if logo_path.is_file():
            return logo_path.read_bytes()
    except OSError:
        return None
    return None
