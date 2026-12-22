"""Navigation definitions and honest feature-availability metadata for FaizalAI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PageId = Literal["chat", "plugins", "creators", "connectors", "skills"]


@dataclass(frozen=True)
class NavItem:
    """Metadata for a primary left-sidebar navigation item."""

    id: PageId
    label: str
    status: Literal["implemented", "partial", "not_implemented"]


# Ordered strictly to match the requested sidebar layout.
NAV_ITEMS: tuple[NavItem, ...] = (
    NavItem(id="chat", label="New Chat", status="implemented"),
    NavItem(id="plugins", label="Plugins", status="not_implemented"),
    NavItem(id="creators", label="Creators", status="not_implemented"),
    NavItem(id="connectors", label="Connectors", status="partial"),
    NavItem(id="skills", label="Skills", status="partial"),
)

VALID_PAGES: frozenset[str] = frozenset(item.id for item in NAV_ITEMS)
DEFAULT_PAGE: PageId = "chat"


def normalize_page(raw_value: str | None) -> PageId:
    """Validate a query-param or session page value, defaulting safely to 'chat'."""
    if not raw_value:
        return DEFAULT_PAGE
    cleaned = raw_value.strip().lower()
    if cleaned in VALID_PAGES:
        return cleaned  # type: ignore[return-value]
    return DEFAULT_PAGE
