"""Google Gemini API integration service using the official google-genai SDK."""

from __future__ import annotations

import logging
import socket
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types
from google.genai.errors import APIError

from config import SYSTEM_INSTRUCTION, Settings, get_settings, setup_logging
from utils import redact_secrets

logger = logging.getLogger("faizalai.gemini")


class GeminiServiceError(Exception):
    """Sanitized, user-friendly error raised by GeminiService operations."""

    def __init__(
        self,
        error_type: str,
        user_message: str,
        recovery_hint: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(user_message)
        self.error_type = error_type
        self.user_message = user_message
        self.recovery_hint = recovery_hint
        self.status_code = status_code


@dataclass(frozen=True)
class ConnectivityResult:
    """Result of a lightweight Gemini API connectivity check."""

    ok: bool
    message: str
    error_type: str | None = None
    available_models: tuple[str, ...] = ()
    model_found: bool = False


def build_gemini_contents(messages: Sequence[dict[str, Any]]) -> list[types.Content]:
    """Convert structured chat messages into official Gemini Content objects."""
    contents: list[types.Content] = []
    for message in messages:
        if message.get("is_error"):
            continue
        text = str(message.get("content", "")).strip()
        if not text:
            continue
        role = message.get("role")
        gemini_role = "user" if role == "user" else "model"
        contents.append(
            types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=text)],
            )
        )
    return contents


def classify_gemini_error(exc: Exception, api_key: str = "") -> GeminiServiceError:
    """Map raw SDK or network exceptions into safe, user-friendly errors."""
    if isinstance(exc, GeminiServiceError):
        return exc

    status_code = getattr(exc, "code", None)
    if not isinstance(status_code, int):
        status_code = None

    raw_detail = redact_secrets(str(exc), extra_secrets=(api_key,) if api_key else ())
    lower = raw_detail.lower()

    # Check authentication / invalid API key errors first.
    if (
        status_code in (401, 403)
        or "api_key_invalid" in lower
        or "api key not valid" in lower
        or "invalid api key" in lower
        or "permission denied" in lower
        or "unauthenticated" in lower
    ):
        return GeminiServiceError(
            error_type="invalid_key",
            user_message="Your Gemini API key appears to be invalid or unauthorized.",
            recovery_hint=(
                "Double-check GEMINI_API_KEY in your local .env file and verify the key "
                "is active in Google AI Studio."
            ),
            status_code=status_code,
        )

    # Distinguish hard quota exhaustion from transient rate limiting.
    if (
        status_code == 429
        or "resource_exhausted" in lower
        or "quota" in lower
        or "rate limit" in lower
        or "too many requests" in lower
    ):
        is_quota = "quota" in lower and ("exceeded" in lower or "billing" in lower or "daily" in lower)
        if is_quota:
            return GeminiServiceError(
                error_type="quota_exceeded",
                user_message="Your Gemini API usage quota has been reached.",
                recovery_hint=(
                    "Check your quota and billing settings in Google AI Studio, "
                    "or try again after your quota resets."
                ),
                status_code=429,
            )
        return GeminiServiceError(
            error_type="rate_limited",
            user_message="Too many requests were sent in a short time.",
            recovery_hint="Please wait a few seconds and send your message again.",
            status_code=429,
        )

    # Temporary server-side errors (check before generic "model ... unavailable" substring match).
    if status_code in (500, 502, 503, 504) or "service unavailable" in lower or "high demand" in lower or "overloaded" in lower:
        return GeminiServiceError(
            error_type="service_unavailable",
            user_message="Google Gemini is temporarily busy or experiencing high demand.",
            recovery_hint=(
                "Please wait a moment and retry, or switch to another model "
                "under Connectors."
            ),
            status_code=status_code,
        )

    # Model availability or deprecated/misspelled model name errors.
    if (
        status_code == 404
        or ("model" in lower and ("not found" in lower or "not supported" in lower or "unavailable" in lower))
        or "does not exist" in lower
    ):
        return GeminiServiceError(
            error_type="model_unavailable",
            user_message="The selected Gemini model is currently unavailable for this API key.",
            recovery_hint=(
                "Choose another model from the sidebar selector or update GEMINI_MODEL "
                "in your .env file."
            ),
            status_code=status_code,
        )

    # Timeout errors (surface clearly so slow/hung models never look like generic outages).
    if (
        isinstance(exc, TimeoutError)
        or "timed out" in lower
        or "timeout" in lower
        or "deadline exceeded" in lower
    ):
        return GeminiServiceError(
            error_type="timeout_error",
            user_message="The Gemini API took too long to respond.",
            recovery_hint=(
                "Please try again or switch to a faster model like "
                "gemini-3.5-flash-lite under Connectors."
            ),
            status_code=status_code,
        )

    # Network, DNS, connection, and SSL failures.
    if (
        isinstance(exc, (ConnectionError, socket.gaierror, OSError))
        or any(
            token in lower
            for token in (
                "connection",
                "network",
                "dns",
                "getaddrinfo",
                "unreachable",
                "ssl",
            )
        )
    ):
        return GeminiServiceError(
            error_type="network_error",
            user_message="Unable to reach the Google Gemini service right now.",
            recovery_hint=(
                "Check your internet connection, firewall, or proxy settings, "
                "then try sending your message again."
            ),
            status_code=status_code,
        )

    return GeminiServiceError(
        error_type="unexpected_error",
        user_message="Something went wrong while generating a response.",
        recovery_hint=(
            "Please try again. If the issue persists, check the terminal logs "
            "or verify your API connection in the sidebar."
        ),
        status_code=status_code,
    )


def _extract_chunk_text(chunk: Any) -> str:
    """Safely extract text from a Gemini response or stream chunk."""
    text = getattr(chunk, "text", None)
    if isinstance(text, str) and text:
        return text

    candidates = getattr(chunk, "candidates", None) or []
    parts_out: list[str] = []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            part_text = getattr(part, "text", None)
            if isinstance(part_text, str) and part_text:
                parts_out.append(part_text)
    return "".join(parts_out)


class GeminiService:
    """Encapsulates all Google Gemini API interactions safely."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        setup_logging(self.settings)
        self._client = client

    @property
    def is_configured(self) -> bool:
        """Return True if a usable GEMINI_API_KEY is available."""
        return self._client is not None or self.settings.has_api_key

    def _get_client(self) -> Any:
        """Return or lazily create the official google-genai Client."""
        if self._client is not None:
            return self._client
        if not self.settings.has_api_key:
            raise GeminiServiceError(
                error_type="missing_key",
                user_message="GEMINI_API_KEY is not configured yet.",
                recovery_hint=(
                    "Add your real Google Gemini API key to the local .env file "
                    "(GEMINI_API_KEY=...) and restart the app."
                ),
            )
        self._client = genai.Client(
            api_key=self.settings.api_key,
            http_options=types.HttpOptions(timeout=self.settings.request_timeout_ms),
        )
        return self._client

    def _build_config(self) -> types.GenerateContentConfig:
        """Construct the GenerateContentConfig for customer support responses."""
        return types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=self.settings.temperature,
            max_output_tokens=self.settings.max_output_tokens,
        )

    def generate_response(
        self,
        messages: Sequence[dict[str, Any]],
        model_name: str | None = None,
    ) -> str:
        """Generate a complete non-streaming response from Gemini."""
        client = self._get_client()
        contents = build_gemini_contents(messages)
        if not contents:
            raise GeminiServiceError(
                error_type="empty_input",
                user_message="Please enter a message before sending.",
                recovery_hint="Type your customer support question and press Enter.",
            )

        active_model = (model_name or self.settings.model_name).strip()
        config = self._build_config()

        logger.info("Sending non-streaming request to Gemini model '%s' (%d messages)", active_model, len(contents))
        try:
            response = client.models.generate_content(
                model=active_model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            safe_err = redact_secrets(str(exc), (self.settings.api_key,))
            logger.error("Gemini non-streaming request failed: %s", safe_err)
            raise classify_gemini_error(exc, self.settings.api_key) from exc

        text = _extract_chunk_text(response).strip()
        if not text:
            logger.warning("Gemini returned an empty non-streaming response.")
            raise GeminiServiceError(
                error_type="empty_response",
                user_message="FaizalAI received an empty response from Gemini.",
                recovery_hint="Try rephrasing your question or sending it again.",
            )
        return text

    def stream_response(
        self,
        messages: Sequence[dict[str, Any]],
        model_name: str | None = None,
    ) -> Generator[str, None, None]:
        """Stream response chunks progressively, falling back to non-streaming if needed."""
        client = self._get_client()
        contents = build_gemini_contents(messages)
        if not contents:
            raise GeminiServiceError(
                error_type="empty_input",
                user_message="Please enter a message before sending.",
                recovery_hint="Type your customer support question and press Enter.",
            )

        active_model = (model_name or self.settings.model_name).strip()
        config = self._build_config()
        emitted_any = False

        logger.info("Starting streaming request to Gemini model '%s' (%d messages)", active_model, len(contents))
        try:
            stream = client.models.generate_content_stream(
                model=active_model,
                contents=contents,
                config=config,
            )
            for chunk in stream:
                chunk_text = _extract_chunk_text(chunk)
                if chunk_text:
                    emitted_any = True
                    yield chunk_text
        except AttributeError as exc:
            # Older or incompatible streaming interface: fall back safely.
            logger.warning("Streaming unavailable (%s); falling back to non-streaming.", exc)
            yield self.generate_response(messages, model_name=active_model)
            return
        except (APIError, Exception) as exc:
            safe_err = redact_secrets(str(exc), (self.settings.api_key,))
            classified = classify_gemini_error(exc, self.settings.api_key)
            logger.error("Gemini streaming request failed (%s): %s", classified.error_type, safe_err)

            # Only attempt non-streaming fallback when no text was streamed yet
            # and the error is not a fatal auth/quota/key problem.
            if not emitted_any and classified.error_type == "unexpected_error":
                logger.info("Retrying once with non-streaming fallback.")
                yield self.generate_response(messages, model_name=active_model)
                return
            raise classified from exc

        if not emitted_any:
            logger.warning("Streaming produced no text chunks; trying non-streaming fallback.")
            yield self.generate_response(messages, model_name=active_model)

    def check_connectivity(self, model_name: str | None = None) -> ConnectivityResult:
        """Verify API key validity and model listing without consuming chat tokens."""
        if not self.is_configured:
            return ConnectivityResult(
                ok=False,
                error_type="missing_key",
                message="GEMINI_API_KEY is not set. Add it to your local .env file and restart.",
            )

        active_model = (model_name or self.settings.model_name).strip()
        try:
            client = self._get_client()
            models_iter = client.models.list()
            found_names: list[str] = []
            for model in models_iter:
                name = getattr(model, "name", "") or ""
                short_name = name.removeprefix("models/")
                if short_name:
                    found_names.append(short_name)
                if len(found_names) >= 200:
                    break
        except Exception as exc:
            classified = classify_gemini_error(exc, self.settings.api_key)
            logger.warning("Connectivity check failed (%s).", classified.error_type)
            return ConnectivityResult(
                ok=False,
                error_type=classified.error_type,
                message=f"{classified.user_message} {classified.recovery_hint}",
            )

        model_found = active_model in found_names
        if model_found:
            msg = f"Connected to Gemini API. Model '{active_model}' is available."
        else:
            msg = (
                f"Connected to Gemini API, though '{active_model}' was not found in the "
                "listed models. Select another model if generation fails."
            )
        logger.info("Connectivity check succeeded (model_found=%s).", model_found)
        return ConnectivityResult(
            ok=True,
            message=msg,
            available_models=tuple(found_names),
            model_found=model_found,
        )
