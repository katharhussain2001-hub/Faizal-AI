"""Automated unit tests for FaizalAI core logic.

These tests verify conversation management, validation, secret protection,
and mocked Gemini service error/streaming behavior without making live API calls.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

# Ensure project root is importable when pytest runs from any directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chat_manager import ChatManager
from config import DEFAULT_MODEL, SecretRedactingFilter, Settings, is_valid_api_key_format
from gemini_service import (
    GeminiService,
    GeminiServiceError,
    build_gemini_contents,
    classify_gemini_error,
)
from navigation import DEFAULT_PAGE, NAV_ITEMS, normalize_page
from utils import (
    escape_html,
    format_timestamp,
    redact_secrets,
    truncate_text,
    validate_user_message,
)


class TestChatManager:
    """Tests for session conversation isolation, history, and context trimming."""

    def test_initial_state_is_empty(self) -> None:
        manager = ChatManager()
        assert not manager.has_messages()
        assert manager.message_count == 0
        assert manager.user_turn_count == 0
        assert manager.title == "New conversation"
        assert manager.get_context_messages() == []

    def test_add_user_and_assistant_messages(self) -> None:
        manager = ChatManager()
        user_msg = manager.add_message("user", "  How do I reset my password?  ")
        assistant_msg = manager.add_message("assistant", "Click Forgot Password on the sign-in page.")

        assert user_msg["role"] == "user"
        assert user_msg["content"] == "How do I reset my password?"
        assert assistant_msg["role"] == "assistant"
        assert manager.message_count == 2
        assert manager.user_turn_count == 1
        assert manager.title == "How do I reset my password?"

    def test_rejects_invalid_role_and_empty_content(self) -> None:
        manager = ChatManager()
        with pytest.raises(ValueError, match="Unsupported role"):
            manager.add_message("system", "hello")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="empty"):
            manager.add_message("user", "   ")

    def test_context_trimming_starts_with_user_turn(self) -> None:
        manager = ChatManager(max_context_messages=4)
        for i in range(5):
            manager.add_message("user", f"Question {i}")
            manager.add_message("assistant", f"Answer {i}")

        context = manager.get_context_messages()
        assert len(context) <= 4
        assert context[0]["role"] == "user"
        assert context[-1]["content"] == "Answer 4"

    def test_context_trimming_handles_odd_window_leading_assistant(self) -> None:
        manager = ChatManager(max_context_messages=3)
        manager.add_message("user", "Q1")
        manager.add_message("assistant", "A1")
        manager.add_message("user", "Q2")
        manager.add_message("assistant", "A2")

        context = manager.get_context_messages()
        assert context[0]["role"] == "user"
        assert [m["content"] for m in context] == ["Q2", "A2"]

    def test_error_messages_are_excluded_from_model_context(self) -> None:
        manager = ChatManager()
        manager.add_message("user", "Hello")
        manager.add_message("assistant", "Temporary error banner", is_error=True)
        manager.add_message("user", "Can you help me?")

        context = manager.get_context_messages()
        assert len(context) == 2
        assert all(not msg["is_error"] for msg in context)

    def test_new_conversation_isolates_and_archives_history(self) -> None:
        manager = ChatManager()
        first_id = manager.conversation_id
        manager.add_message("user", "First chat question")
        manager.add_message("assistant", "First chat reply")

        second_id = manager.new_conversation()
        assert second_id != first_id
        assert not manager.has_messages()
        assert len(manager.archived_conversations) == 1
        assert manager.archived_conversations[0].conversation_id == first_id

        # Switching back restores the exact earlier thread cleanly.
        assert manager.switch_conversation(first_id)
        assert manager.conversation_id == first_id
        assert manager.message_count == 2
        assert manager.get_messages()[0]["content"] == "First chat question"

    def test_clear_conversation_with_confirmation_flow(self) -> None:
        manager = ChatManager()
        manager.add_message("user", "Test message")
        manager.request_clear_confirmation()
        assert manager.awaiting_clear_confirmation is True

        manager.cancel_clear_confirmation()
        assert manager.awaiting_clear_confirmation is False
        assert manager.message_count == 1

        manager.request_clear_confirmation()
        manager.clear_conversation()
        assert manager.message_count == 0
        assert manager.awaiting_clear_confirmation is False
        assert manager.title == "New conversation"

    def test_duplicate_submission_detection(self) -> None:
        manager = ChatManager()
        manager.mark_submitted("Track my order", now=100.0)
        assert manager.is_duplicate_submission("track my   order", window_seconds=2.0, now=101.0)
        assert not manager.is_duplicate_submission("track my order", window_seconds=2.0, now=103.0)
        assert not manager.is_duplicate_submission("Different question", window_seconds=2.0, now=100.5)

    def test_sidebar_conversations_lists_active_and_archived(self) -> None:
        manager = ChatManager()
        assert manager.get_sidebar_conversations() == []

        first_id = manager.conversation_id
        manager.add_message("user", "First thread")
        second_id = manager.new_conversation()
        manager.add_message("user", "Second thread")

        sidebar_items = manager.get_sidebar_conversations()
        assert len(sidebar_items) == 2
        assert sidebar_items[0]["conversation_id"] == second_id
        assert sidebar_items[0]["is_active"] is True
        assert sidebar_items[1]["conversation_id"] == first_id
        assert sidebar_items[1]["is_active"] is False


class TestUtilsAndConfig:
    """Tests for validation, formatting, and secret protection."""

    def test_validate_user_message(self) -> None:
        ok, text, err = validate_user_message("   ")
        assert not ok and text == "" and err

        ok, text, err = validate_user_message(None)
        assert not ok and text == "" and err

        ok, text, err = validate_user_message("  Hello support  ")
        assert ok and text == "Hello support" and err == ""

        ok, text, err = validate_user_message("a" * 50, max_length=20)
        assert not ok and "too long" in err

    def test_secret_redaction_and_logging_filter(self) -> None:
        fake_key = "AIzaSyFakeKeyValueForTesting1234567890"
        sample = f"Request failed with key {fake_key} and ?key=secret123"
        redacted = redact_secrets(sample, extra_secrets=(fake_key,))
        assert fake_key not in redacted
        assert "secret123" not in redacted
        assert "[REDACTED_API_KEY]" in redacted

        flt = SecretRedactingFilter(secrets=(fake_key,))
        record = logging.LogRecord("faizalai", logging.ERROR, "", 0, f"Boom {fake_key}", (), None)
        assert flt.filter(record)
        assert fake_key not in str(record.msg)

    def test_api_key_format_check_rejects_placeholders(self) -> None:
        assert not is_valid_api_key_format("")
        assert not is_valid_api_key_format(None)
        assert not is_valid_api_key_format("your_gemini_api_key_here")
        assert is_valid_api_key_format("AIzaSyValidLookingTestKey12345")

    def test_settings_repr_does_not_expose_api_key(self) -> None:
        fake_key = "AIzaSySuperSecretKeyValue987654321"
        settings = Settings(api_key=fake_key)
        assert fake_key not in repr(settings)
        assert settings.request_timeout_ms == 30000
        assert DEFAULT_MODEL == "gemini-3.5-flash-lite"

    def test_html_escape_and_helpers(self) -> None:
        assert escape_html("<script>alert(1)</script>") == "&lt;script&gt;alert(1)&lt;/script&gt;"
        assert format_timestamp("invalid") == ""
        assert format_timestamp("2026-12-22T12:30:00+00:00") != ""
        assert truncate_text("Short title", 30) == "Short title"
        assert truncate_text("A" * 50, 20).endswith("…")


class TestGeminiServiceMocked:
    """Mocked unit tests for GeminiService (no live network calls)."""

    def test_missing_api_key_raises_friendly_error(self) -> None:
        service = GeminiService(settings=Settings(api_key=""))
        with pytest.raises(GeminiServiceError) as exc_info:
            service.generate_response([{"role": "user", "content": "Hello"}])
        assert exc_info.value.error_type == "missing_key"

    def test_build_gemini_contents_maps_roles_and_skips_errors(self) -> None:
        contents = build_gemini_contents(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Error", "is_error": True},
                {"role": "assistant", "content": "Hello! How can I help?"},
            ]
        )
        assert len(contents) == 2
        assert contents[0].role == "user"
        assert contents[1].role == "model"

    def test_classify_errors(self) -> None:
        fake_key = "AIzaSyDoNotLeakThisSecretKey123456"
        assert classify_gemini_error(Exception(f"API_KEY_INVALID {fake_key}"), fake_key).error_type == "invalid_key"
        assert classify_gemini_error(Exception("RESOURCE_EXHAUSTED: quota exceeded daily")).error_type == "quota_exceeded"
        assert classify_gemini_error(Exception("429 Too many requests")).error_type == "rate_limited"
        assert classify_gemini_error(Exception("404 model not found")).error_type == "model_unavailable"
        assert (
            classify_gemini_error(
                Exception(
                    "503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is currently experiencing high demand.', 'status': 'UNAVAILABLE'}}"
                )
            ).error_type
            == "service_unavailable"
        )
        assert classify_gemini_error(TimeoutError("The read operation timed out")).error_type == "timeout_error"
        assert classify_gemini_error(ConnectionError("network unreachable")).error_type == "network_error"

    def test_stream_response_yields_chunks(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content_stream.return_value = [
            SimpleNamespace(text="Hello, "),
            SimpleNamespace(text="how can I help?"),
        ]
        service = GeminiService(settings=Settings(api_key="AIzaSyTestKey1234567890"), client=mock_client)
        chunks = list(service.stream_response([{"role": "user", "content": "Hi"}]))
        assert "".join(chunks) == "Hello, how can I help?"

    def test_stream_fallback_to_non_streaming_on_empty_stream(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content_stream.return_value = []
        mock_client.models.generate_content.return_value = SimpleNamespace(text="Fallback reply.")
        service = GeminiService(settings=Settings(api_key="AIzaSyTestKey1234567890"), client=mock_client)
        chunks = list(service.stream_response([{"role": "user", "content": "Hi"}]))
        assert chunks == ["Fallback reply."]
        mock_client.models.generate_content.assert_called_once()

    def test_check_connectivity_handles_missing_key(self) -> None:
        service = GeminiService(settings=Settings(api_key=""))
        result = service.check_connectivity()
        assert result.ok is False
        assert result.error_type == "missing_key"

    def test_check_connectivity_lists_models_mocked(self) -> None:
        mock_client = MagicMock()
        mock_client.models.list.return_value = [
            SimpleNamespace(name="models/gemini-3.5-flash-lite"),
            SimpleNamespace(name="models/gemini-3.1-flash-lite"),
        ]
        service = GeminiService(
            settings=Settings(api_key="AIzaSyTestKey1234567890", model_name="gemini-3.5-flash-lite"),
            client=mock_client,
        )
        result = service.check_connectivity()
        assert result.ok is True
        assert result.model_found is True


class TestNavigation:
    """Tests for sidebar order, route normalization, and honest status metadata."""

    def test_nav_items_exact_order(self) -> None:
        assert [item.label for item in NAV_ITEMS] == [
            "New Chat",
            "Plugins",
            "Creators",
            "Connectors",
            "Skills",
        ]

    def test_normalize_page(self) -> None:
        assert normalize_page(None) == DEFAULT_PAGE
        assert normalize_page("") == DEFAULT_PAGE
        assert normalize_page("invalid-route") == DEFAULT_PAGE
        assert normalize_page("  PLUGINS ") == "plugins"
        assert normalize_page("creators") == "creators"
        assert normalize_page("connectors") == "connectors"
        assert normalize_page("skills") == "skills"
        assert normalize_page("chat") == "chat"

    def test_unimplemented_sections_are_marked_honestly(self) -> None:
        status_by_id = {item.id: item.status for item in NAV_ITEMS}
        assert status_by_id["chat"] == "implemented"
        assert status_by_id["plugins"] == "not_implemented"
        assert status_by_id["creators"] == "not_implemented"
        assert status_by_id["connectors"] == "partial"
        assert status_by_id["skills"] == "partial"
