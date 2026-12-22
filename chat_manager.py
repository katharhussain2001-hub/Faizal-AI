"""Session-scoped conversation state management for FaizalAI.

Note: Conversations are stored strictly in memory for the current browser session.
No external database or persistent storage is used.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from utils import compute_message_hash, truncate_text, utc_now_iso

Role = Literal["user", "assistant"]
VALID_ROLES: frozenset[str] = frozenset({"user", "assistant"})


@dataclass
class ChatMessage:
    """Structured representation of a single chat message."""

    id: str
    role: Role
    content: str
    timestamp: str
    is_error: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize message to a plain dictionary suitable for session state."""
        return {
            "id": self.id,
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
            "is_error": self.is_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChatMessage:
        """Reconstruct a ChatMessage from a session-state dictionary."""
        role = data.get("role")
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid message role: {role!r}")
        content = str(data.get("content", ""))
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex),
            role=role,
            content=content,
            timestamp=str(data.get("timestamp") or utc_now_iso()),
            is_error=bool(data.get("is_error", False)),
        )


@dataclass
class Conversation:
    """A single isolated conversation thread within the user session."""

    conversation_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    title: str = "New conversation"
    created_at: str = field(default_factory=utc_now_iso)
    messages: list[ChatMessage] = field(default_factory=list)


class ChatManager:
    """Manages active and archived in-session conversations cleanly."""

    def __init__(self, max_context_messages: int = 20) -> None:
        self.max_context_messages = max(2, max_context_messages)
        self._active: Conversation = Conversation()
        self._archived: list[Conversation] = []
        self._last_submission_hash: str | None = None
        self._last_submission_time: float = 0.0
        self.awaiting_clear_confirmation: bool = False

    @property
    def conversation_id(self) -> str:
        """Return the active conversation's unique identifier."""
        return self._active.conversation_id

    @property
    def title(self) -> str:
        """Return the active conversation title."""
        return self._active.title

    @property
    def created_at(self) -> str:
        """Return when the active conversation started."""
        return self._active.created_at

    @property
    def message_count(self) -> int:
        """Return total messages in the active conversation."""
        return len(self._active.messages)

    @property
    def user_turn_count(self) -> int:
        """Return the number of user turns in the active conversation."""
        return sum(1 for msg in self._active.messages if msg.role == "user")

    @property
    def archived_conversations(self) -> list[Conversation]:
        """Return previously started non-empty conversations (newest first)."""
        return list(self._archived)

    def get_sidebar_conversations(self) -> list[dict[str, Any]]:
        """Return all non-empty conversations (active first, then archived) for navigation."""
        items: list[dict[str, Any]] = []
        if self._active.messages:
            items.append(
                {
                    "conversation_id": self._active.conversation_id,
                    "title": self._active.title,
                    "is_active": True,
                    "message_count": len(self._active.messages),
                }
            )
        for conv in self._archived:
            if conv.messages:
                items.append(
                    {
                        "conversation_id": conv.conversation_id,
                        "title": conv.title,
                        "is_active": False,
                        "message_count": len(conv.messages),
                    }
                )
        return items

    def has_messages(self) -> bool:
        """Return True if the active conversation contains any messages."""
        return bool(self._active.messages)

    def get_messages(self) -> list[dict[str, Any]]:
        """Return serialized copies of all messages in the active conversation."""
        return [msg.to_dict() for msg in self._active.messages]

    def add_message(self, role: Role, content: str, is_error: bool = False) -> dict[str, Any]:
        """Validate and append a structured message to the active conversation."""
        if role not in VALID_ROLES:
            raise ValueError(f"Unsupported role {role!r}. Expected 'user' or 'assistant'.")

        if content is None:
            raise ValueError("Message content cannot be None.")

        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Message content cannot be empty.")

        message = ChatMessage(
            id=uuid.uuid4().hex,
            role=role,
            content=cleaned,
            timestamp=utc_now_iso(),
            is_error=is_error,
        )
        self._active.messages.append(message)

        # Auto-title the conversation using the first user prompt.
        if role == "user" and self._active.title == "New conversation":
            self._active.title = truncate_text(cleaned, max_chars=38)

        # Any new message cancels a pending clear prompt.
        self.awaiting_clear_confirmation = False
        return message.to_dict()

    def get_context_messages(self, max_messages: int | None = None) -> list[dict[str, Any]]:
        """Return a trimmed, error-free window of recent messages for the AI model.

        Guarantees:
        - Excludes error banners so the model never treats errors as prior answers.
        - Keeps at most `limit` recent messages.
        - Ensures the returned context begins with a 'user' turn when non-empty.
        """
        limit = max(2, max_messages if max_messages is not None else self.max_context_messages)
        clean_messages = [msg for msg in self._active.messages if not msg.is_error]

        if not clean_messages:
            return []

        window = clean_messages[-limit:]

        # Trim leading assistant messages so the model always sees a user turn first.
        while window and window[0].role != "user":
            window.pop(0)

        return [msg.to_dict() for msg in window]

    def is_duplicate_submission(
        self,
        text: str,
        window_seconds: float = 2.0,
        now: float | None = None,
    ) -> bool:
        """Detect rapid accidental duplicate submissions of the same text."""
        if not text or not text.strip():
            return False
        current_time = time.monotonic() if now is None else now
        msg_hash = compute_message_hash(text)
        return (
            self._last_submission_hash == msg_hash
            and (current_time - self._last_submission_time) < window_seconds
        )

    def mark_submitted(self, text: str, now: float | None = None) -> None:
        """Record the last submitted user message to suppress rapid duplicates."""
        self._last_submission_hash = compute_message_hash(text)
        self._last_submission_time = time.monotonic() if now is None else now

    def reset_deduplication(self) -> None:
        """Clear duplicate submission tracking."""
        self._last_submission_hash = None
        self._last_submission_time = 0.0

    def request_clear_confirmation(self) -> None:
        """Enter confirmation state before clearing the active conversation."""
        if self._active.messages:
            self.awaiting_clear_confirmation = True

    def cancel_clear_confirmation(self) -> None:
        """Cancel a pending clear-conversation confirmation."""
        self.awaiting_clear_confirmation = False

    def clear_conversation(self) -> None:
        """Remove all messages from the active conversation without affecting archives."""
        self._active.messages.clear()
        self._active.title = "New conversation"
        self.awaiting_clear_confirmation = False
        self.reset_deduplication()

    def new_conversation(self, archive_current: bool = True) -> str:
        """Start a fresh isolated conversation, optionally archiving the current one."""
        if archive_current and self._active.messages:
            # Keep the archive bounded for manageable session memory.
            self._archived.insert(0, self._active)
            self._archived = self._archived[:15]

        self._active = Conversation()
        self.awaiting_clear_confirmation = False
        self.reset_deduplication()
        return self._active.conversation_id

    def switch_conversation(self, conversation_id: str) -> bool:
        """Switch to an archived conversation in the current session by ID."""
        if conversation_id == self._active.conversation_id:
            return True

        target_index = next(
            (idx for idx, conv in enumerate(self._archived) if conv.conversation_id == conversation_id),
            None,
        )
        if target_index is None:
            return False

        target = self._archived.pop(target_index)
        if self._active.messages:
            self._archived.insert(0, self._active)
            self._archived = self._archived[:15]

        self._active = target
        self.awaiting_clear_confirmation = False
        self.reset_deduplication()
        return True
