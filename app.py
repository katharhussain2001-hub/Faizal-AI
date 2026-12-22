"""FaizalAI — Minimal Claude-inspired AI assistant built with Streamlit and Google Gemini."""

from __future__ import annotations

import base64
import logging
from typing import Any

import streamlit as st

from chat_manager import ChatManager
from config import (
    APP_NAME,
    HOMEPAGE_HEADING,
    LOGO_PATH,
    SUPPORTED_MODELS,
    SYSTEM_INSTRUCTION,
    Settings,
    get_settings,
    setup_logging,
)
from gemini_service import GeminiService, GeminiServiceError
from navigation import NAV_ITEMS, PageId, normalize_page
from utils import escape_html, load_logo_bytes, validate_user_message

# Monochrome Material icon names supported natively by Streamlit buttons.
NAV_ICONS: dict[PageId, str] = {
    "chat": ":material/edit_square:",
    "plugins": ":material/extension:",
    "creators": ":material/group:",
    "connectors": ":material/cable:",
    "skills": ":material/auto_awesome:",
}

# ---------------------------------------------------------------------------
# Claude-inspired minimal light-neutral design system (preserving FaizalAI logo)
# ---------------------------------------------------------------------------
BASE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500&display=swap');

:root {
    --bg-canvas: #FAF9F5;
    --bg-sidebar: #F3F2EE;
    --bg-surface: #FFFFFF;
    --bg-hover: #EAE8E1;
    --bg-active: #E4E2DA;
    --bg-user-msg: #F0EEE6;
    --border-hairline: rgba(31, 30, 29, 0.11);
    --border-strong: rgba(31, 30, 29, 0.22);
    --text-primary: #1F1E1D;
    --text-secondary: #5C5A55;
    --text-muted: #8A8780;
    --btn-dark: #1F1E1D;
    --btn-dark-hover: #383633;
    --status-ok-bg: #ECFDF5;
    --status-ok-text: #065F46;
    --status-ok-border: #A7F3D0;
    --status-warn-bg: #FFFBEB;
    --status-warn-text: #92400E;
    --status-warn-border: #FDE68A;
    --status-neutral-bg: #F3F2EE;
    --status-neutral-text: #5C5A55;
    --status-neutral-border: rgba(31, 30, 29, 0.14);
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: var(--text-primary);
}

.stApp {
    background: var(--bg-canvas) !important;
    color: var(--text-primary) !important;
    overflow-x: hidden;
}

/* Hide default Streamlit menu/footer/Deploy chrome while keeping sidebar toggle */
#MainMenu, footer, .stAppDeployButton {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 3rem !important;
}

/* Sidebar collapse/expand button in crisp monochrome */
button[data-testid="stSidebarCollapseButton"],
button[data-testid="stExpandSidebarButton"],
div[data-testid="collapsedControl"] button {
    color: var(--text-secondary) !important;
    background: transparent !important;
    border: none !important;
}
button[data-testid="stSidebarCollapseButton"]:hover,
button[data-testid="stExpandSidebarButton"]:hover,
div[data-testid="collapsedControl"] button:hover {
    color: var(--text-primary) !important;
    background: var(--bg-hover) !important;
}

/* Clean, minimal left sidebar */
section[data-testid="stSidebar"] {
    background: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-hairline) !important;
}
section[data-testid="stSidebar"] > div {
    padding-top: 0.75rem !important;
    padding-left: 0.65rem !important;
    padding-right: 0.65rem !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    color: var(--text-primary) !important;
}

/* Sidebar navigation buttons */
section[data-testid="stSidebar"] .stButton > button {
    background: transparent !important;
    color: var(--text-primary) !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    padding: 0.48rem 0.7rem !important;
    min-height: 2.35rem !important;
    justify-content: flex-start !important;
    text-align: left !important;
    font-size: 0.9rem !important;
    font-weight: 450 !important;
    box-shadow: none !important;
    transition: background 0.14s ease, color 0.14s ease !important;
}
section[data-testid="stSidebar"] .stButton > button p {
    color: var(--text-primary) !important;
    text-align: left !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: var(--bg-hover) !important;
    border-color: transparent !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: var(--bg-active) !important;
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    border: 1px solid rgba(31, 30, 29, 0.08) !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background: #DDDAD1 !important;
}

/* Sidebar icon tint */
section[data-testid="stSidebar"] .stButton > button span[data-testid="stIconMaterial"] {
    color: var(--text-secondary) !important;
    font-size: 1.05rem !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] span[data-testid="stIconMaterial"] {
    color: var(--text-primary) !important;
}

.faizal-sidebar-divider {
    height: 1px;
    background: var(--border-hairline);
    margin: 0.85rem 0.35rem 0.75rem 0.35rem;
}
.faizal-sidebar-heading {
    font-size: 0.73rem;
    font-weight: 600;
    color: var(--text-muted);
    letter-spacing: 0.03em;
    padding: 0 0.7rem 0.35rem 0.7rem;
}
.faizal-sidebar-empty {
    font-size: 0.82rem;
    color: var(--text-muted);
    padding: 0.25rem 0.7rem;
}

/* Central content column */
section[data-testid="stMain"] .block-container {
    max-width: 780px;
    padding-top: 2.2rem;
    padding-bottom: 6.5rem;
    padding-left: 1.5rem;
    padding-right: 1.5rem;
}

/* Minimal homepage hero — logo + heading only */
.faizal-home-hero {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    gap: 1.05rem;
    margin-bottom: 0.35rem;
}
.faizal-home-logo {
    width: 56px;
    height: 56px;
    border-radius: 14px;
    object-fit: cover;
    box-shadow: 0 2px 12px rgba(31, 30, 29, 0.08);
}
.faizal-home-heading {
    margin: 0;
    font-family: 'Newsreader', Georgia, 'Times New Roman', serif;
    font-size: clamp(1.9rem, 3.2vw, 2.55rem);
    font-weight: 400;
    letter-spacing: -0.02em;
    line-height: 1.2;
    color: var(--text-primary);
}

/* Chat messages */
div[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 0.85rem 0.25rem !important;
    margin-bottom: 0.35rem !important;
    gap: 0.85rem !important;
}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: var(--bg-user-msg) !important;
    border-radius: 16px !important;
    padding: 0.85rem 1.15rem !important;
    margin-top: 0.45rem !important;
    margin-bottom: 0.65rem !important;
    width: fit-content !important;
    max-width: 88% !important;
    margin-left: auto !important;
}
div[data-testid="stChatMessage"] p,
div[data-testid="stChatMessage"] li,
div[data-testid="stChatMessage"] span,
div[data-testid="stChatMessage"] h1,
div[data-testid="stChatMessage"] h2,
div[data-testid="stChatMessage"] h3 {
    color: var(--text-primary) !important;
    font-size: 0.96rem;
    line-height: 1.65;
}
div[data-testid="stChatMessage"] code {
    background: rgba(31, 30, 29, 0.06) !important;
    color: var(--text-primary) !important;
    border-radius: 5px;
    padding: 0.1rem 0.35rem;
    font-size: 0.88rem;
}
div[data-testid="stChatMessage"] pre {
    background: #F3F2EE !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 10px !important;
}
/* Hide bulky user avatar badge for a sleek Claude-like bubble */
div[data-testid="stChatMessageAvatarUser"] {
    display: none !important;
}
div[data-testid="stChatMessageAvatarAssistant"],
div[data-testid="stChatMessage"] img[data-testid="stChatMessageAvatarCustom"] {
    width: 28px !important;
    height: 28px !important;
    border-radius: 8px !important;
}

/* Minimal inline error text */
.faizal-inline-error {
    background: #FEF2F2;
    border: 1px solid #FECACA;
    color: #991B1B;
    border-radius: 12px;
    padding: 0.78rem 1rem;
    font-size: 0.9rem;
    line-height: 1.5;
}
.faizal-inline-error-hint {
    margin-top: 0.3rem;
    font-size: 0.84rem;
    color: #B91C1C;
}

/* Minimal thinking indicator */
.faizal-thinking {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    color: var(--text-muted);
    font-size: 0.9rem;
}
.faizal-thinking-dots {
    display: inline-flex;
    gap: 0.22rem;
}
.faizal-thinking-dots span {
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: var(--text-muted);
    animation: faizalBlink 1.15s infinite ease-in-out;
}
.faizal-thinking-dots span:nth-child(2) { animation-delay: 0.16s; }
.faizal-thinking-dots span:nth-child(3) { animation-delay: 0.32s; }
@keyframes faizalBlink {
    0%, 80%, 100% { opacity: 0.25; }
    40% { opacity: 0.9; }
}

/* Rounded minimal search/chat input bar */
div[data-testid="stBottom"],
div[data-testid="stBottom"] > div {
    background: transparent !important;
}
div[data-testid="stBottomBlockContainer"] {
    background: linear-gradient(180deg, rgba(250, 249, 245, 0) 0%, rgba(250, 249, 245, 0.96) 35%, #FAF9F5 100%) !important;
    padding-top: 0.75rem !important;
    padding-bottom: 1.25rem !important;
}
div[data-testid="stChatInput"] {
    max-width: 720px !important;
    margin: 0 auto !important;
    border-radius: 26px !important;
    border: 1px solid var(--border-strong) !important;
    background: var(--bg-surface) !important;
    box-shadow: 0 4px 20px rgba(31, 30, 29, 0.06) !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
}
div[data-testid="stChatInput"] > div,
div[data-testid="stChatInput"] > div > div {
    background: var(--bg-surface) !important;
    background-color: var(--bg-surface) !important;
}
div[data-testid="stChatInput"]:focus-within {
    border-color: rgba(31, 30, 29, 0.42) !important;
    box-shadow: 0 6px 26px rgba(31, 30, 29, 0.09) !important;
}
div[data-testid="stChatInput"] textarea {
    color: var(--text-primary) !important;
    background: transparent !important;
    font-size: 0.97rem !important;
    line-height: 1.5 !important;
    padding-left: 0.6rem !important;
}
div[data-testid="stChatInput"] textarea::placeholder {
    color: var(--text-muted) !important;
}
/* Simple monochrome dark send arrow button inside the rounded input bar */
div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"] {
    border-radius: 999px !important;
    width: 34px !important;
    height: 34px !important;
    min-width: 34px !important;
    background: var(--btn-dark) !important;
    color: #FFFFFF !important;
    border: none !important;
    transition: background 0.14s ease !important;
}
div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"]:hover {
    background: var(--btn-dark-hover) !important;
}
div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"]:disabled {
    background: rgba(31, 30, 29, 0.14) !important;
    color: rgba(31, 30, 29, 0.4) !important;
}
/* Hide character counter inside the rounded search bar to keep homepage strictly minimal */
div[data-testid="stChatInput"] [data-testid="InputInstructions"] {
    display: none !important;
}

/* Dedicated section pages (Plugins, Creators, Connectors, Skills) */
.faizal-page-title {
    margin: 0 0 0.35rem 0;
    font-family: 'Newsreader', Georgia, 'Times New Roman', serif;
    font-size: 2rem;
    font-weight: 400;
    letter-spacing: -0.02em;
    color: var(--text-primary);
}
.faizal-page-subtitle {
    margin: 0 0 1.65rem 0;
    font-size: 0.95rem;
    color: var(--text-secondary);
    line-height: 1.55;
}
.faizal-panel {
    background: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 1rem;
}
.faizal-panel-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin-bottom: 0.45rem;
}
.faizal-panel-title {
    font-size: 1rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 0;
}
.faizal-panel-desc {
    margin: 0;
    font-size: 0.9rem;
    color: var(--text-secondary);
    line-height: 1.58;
}
.faizal-badge {
    display: inline-flex;
    align-items: center;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 500;
    white-space: nowrap;
}
.faizal-badge-ok {
    background: var(--status-ok-bg);
    color: var(--status-ok-text);
    border: 1px solid var(--status-ok-border);
}
.faizal-badge-warn {
    background: var(--status-warn-bg);
    color: var(--status-warn-text);
    border: 1px solid var(--status-warn-border);
}
.faizal-badge-neutral {
    background: var(--status-neutral-bg);
    color: var(--status-neutral-text);
    border: 1px solid var(--status-neutral-border);
}

/* Main area buttons (used only inside Connectors page) */
section[data-testid="stMain"] .stButton > button {
    background: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 1rem !important;
}
section[data-testid="stMain"] .stButton > button:hover {
    background: var(--bg-hover) !important;
}

/* Light-theme selectbox styling on Connectors page */
section[data-testid="stMain"] div[data-baseweb="select"] > div {
    background: var(--bg-surface) !important;
    border-color: var(--border-strong) !important;
    color: var(--text-primary) !important;
    border-radius: 10px !important;
}

/* Responsive adjustments */
@media (max-width: 768px) {
    section[data-testid="stMain"] .block-container {
        padding-top: 1.25rem;
        padding-left: 1rem;
        padding-right: 1rem;
        padding-bottom: 5.5rem;
    }
    .faizal-home-logo {
        width: 48px;
        height: 48px;
    }
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        max-width: 94% !important;
    }
    div[data-testid="stChatInput"] {
        border-radius: 22px !important;
    }
}
</style>
"""

# Applied ONLY on the empty minimal homepage to center the logo, heading, and search bar.
HOMEPAGE_CENTER_CSS = """
<style>
section[data-testid="stMain"] {
    justify-content: center !important;
}
section[data-testid="stMain"] > div[data-testid="stMainBlockContainer"],
section[data-testid="stMain"] .block-container {
    flex: 0 0 auto !important;
    padding-top: 0 !important;
    padding-bottom: 1.15rem !important;
    margin-top: -6vh !important;
}
div[data-testid="stBottom"] {
    position: relative !important;
    bottom: auto !important;
    flex: 0 0 auto !important;
    width: 100% !important;
}
div[data-testid="stBottomBlockContainer"] {
    background: transparent !important;
    padding-top: 0 !important;
    padding-bottom: 0 !important;
}
@media (max-width: 768px) {
    section[data-testid="stMain"] > div[data-testid="stMainBlockContainer"],
    section[data-testid="stMain"] .block-container {
        margin-top: -4vh !important;
    }
}
</style>
"""


@st.cache_resource(show_spinner=False)
def _get_cached_logo_bytes(logo_path_str: str) -> bytes | None:
    """Cache logo bytes across reruns to avoid repeated disk reads."""
    from pathlib import Path

    return load_logo_bytes(Path(logo_path_str))


@st.cache_resource(show_spinner=False)
def _get_cached_gemini_service(
    model_name: str,
    max_output_tokens: int,
    temperature: float,
    request_timeout_seconds: float,
    has_key: bool,
) -> GeminiService:
    """Cache GeminiService and its HTTP client across reruns for lower latency."""
    del has_key  # Included only in cache key to refresh if env configuration flips.
    settings = get_settings(reload_env=False)
    setup_logging(settings)
    effective_settings = Settings(
        api_key=settings.api_key,
        model_name=model_name,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        max_context_messages=settings.max_context_messages,
        max_user_input_length=settings.max_user_input_length,
        request_timeout_seconds=request_timeout_seconds,
        log_level=settings.log_level,
    )
    return GeminiService(settings=effective_settings)


def _logo_data_uri(logo_bytes: bytes | None) -> str | None:
    """Encode PNG bytes as a base64 data URI for the minimal homepage logo."""
    if not logo_bytes:
        return None
    return f"data:image/png;base64,{base64.b64encode(logo_bytes).decode('ascii')}"


def _read_initial_page() -> PageId:
    """Resolve the active page from URL query params so browser refresh preserves it."""
    raw = st.query_params.get("page")
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    return normalize_page(raw)


def _navigate_to(page: PageId) -> None:
    """Switch active section and sync URL query param without clearing chat history."""
    st.session_state.active_page = page
    st.query_params["page"] = page


def _init_session_state(settings: Settings) -> ChatManager:
    """Initialize session state once per browser session."""
    if "chat_manager" not in st.session_state:
        st.session_state.chat_manager = ChatManager(
            max_context_messages=settings.max_context_messages
        )
    if "active_page" not in st.session_state:
        st.session_state.active_page = _read_initial_page()
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = settings.model_name
    if "connectivity_status" not in st.session_state:
        st.session_state.connectivity_status = None
    if "is_generating" not in st.session_state:
        st.session_state.is_generating = False
    if "input_feedback" not in st.session_state:
        st.session_state.input_feedback = None
    return st.session_state.chat_manager


def _get_model_options(settings: Settings) -> list[str]:
    """Return verified Gemini models plus any custom GEMINI_MODEL from .env."""
    options = list(SUPPORTED_MODELS)
    if settings.model_name and settings.model_name not in options:
        options.insert(0, settings.model_name)
    return options


def _render_sidebar(manager: ChatManager, active_page: PageId) -> None:
    """Render the minimal collapsible sidebar in the exact requested order."""
    with st.sidebar:
        for item in NAV_ITEMS:
            is_selected = active_page == item.id and (
                item.id != "chat" or not manager.has_messages()
            )
            button_type = "primary" if is_selected else "secondary"
            if st.button(
                item.label,
                icon=NAV_ICONS[item.id],
                type=button_type,
                width="stretch",
                key=f"nav_{item.id}",
            ):
                if item.id == "chat":
                    # New Chat clears only the active view while keeping previous chats in history.
                    manager.new_conversation(archive_current=True)
                    st.session_state.input_feedback = None
                _navigate_to(item.id)
                st.rerun()

        st.markdown('<div class="faizal-sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="faizal-sidebar-heading">Chat History</div>', unsafe_allow_html=True)

        conversations = manager.get_sidebar_conversations()
        if not conversations:
            st.markdown('<div class="faizal-sidebar-empty">No conversations yet</div>', unsafe_allow_html=True)
        else:
            for conv in conversations:
                is_current = active_page == "chat" and bool(conv["is_active"])
                if st.button(
                    conv["title"],
                    type="primary" if is_current else "secondary",
                    width="stretch",
                    key=f"history_{conv['conversation_id']}",
                ):
                    manager.switch_conversation(conv["conversation_id"])
                    st.session_state.input_feedback = None
                    _navigate_to("chat")
                    st.rerun()


def _render_minimal_homepage(logo_uri: str | None) -> None:
    """Render ONLY the FaizalAI logo and 'Ask anything from Faizal' heading."""
    logo_html = (
        f'<img src="{logo_uri}" alt="{escape_html(APP_NAME)}" class="faizal-home-logo" />'
        if logo_uri
        else ""
    )
    st.markdown(HOMEPAGE_CENTER_CSS, unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="faizal-home-hero">
            {logo_html}
            <h1 class="faizal-home-heading">{escape_html(HOMEPAGE_HEADING)}</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_message_bubble(message: dict[str, Any], assistant_avatar: bytes | str | None) -> None:
    """Render a clean user or assistant message."""
    role = message["role"]
    avatar = None if role == "user" else assistant_avatar
    with st.chat_message(role, avatar=avatar):
        if message.get("is_error"):
            st.markdown(
                f'<div class="faizal-inline-error">{escape_html(message["content"])}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(message["content"])


def _handle_chat_submission(
    raw_prompt: str,
    manager: ChatManager,
    service: GeminiService,
    settings: Settings,
    active_model: str,
    assistant_avatar: bytes | str | None,
) -> bool:
    """Validate input, append the user message, and stream Gemini's reply.

    Returns True only when a rerun is needed (transitioning from homepage to
    active chat so the new conversation title appears in Chat History).
    """
    if st.session_state.is_generating:
        return False

    was_empty = not manager.has_messages()
    is_valid, cleaned_prompt, error_message = validate_user_message(
        raw_prompt,
        max_length=settings.max_user_input_length,
    )
    if not is_valid:
        st.session_state.input_feedback = error_message
        return True

    if manager.is_duplicate_submission(cleaned_prompt, window_seconds=2.0):
        return False

    st.session_state.input_feedback = None
    manager.mark_submitted(cleaned_prompt)
    user_message = manager.add_message("user", cleaned_prompt)

    _render_message_bubble(user_message, assistant_avatar)

    if not service.is_configured:
        err_text = (
            "GEMINI_API_KEY is not configured yet. Add your API key to the local .env file "
            "and restart the app."
        )
        err_msg = manager.add_message("assistant", err_text, is_error=True)
        _render_message_bubble(err_msg, assistant_avatar)
        return was_empty

    st.session_state.is_generating = True
    try:
        context_messages = manager.get_context_messages(settings.max_context_messages)
        with st.chat_message("assistant", avatar=assistant_avatar):
            placeholder = st.empty()
            placeholder.markdown(
                """
                <div class="faizal-thinking">
                    <span>Thinking</span>
                    <span class="faizal-thinking-dots"><span></span><span></span><span></span></span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            chunks: list[str] = []
            try:
                for chunk in service.stream_response(context_messages, model_name=active_model):
                    chunks.append(chunk)
                    placeholder.markdown("".join(chunks))

                final_text = "".join(chunks).strip()
                if not final_text:
                    raise GeminiServiceError(
                        error_type="empty_response",
                        user_message="No response text was returned by Gemini.",
                        recovery_hint="Please try rephrasing or sending your question again.",
                    )

                placeholder.markdown(final_text)
                manager.add_message("assistant", final_text)

            except GeminiServiceError as exc:
                friendly = f"{exc.user_message}\n\n{exc.recovery_hint}"
                placeholder.markdown(
                    f'<div class="faizal-inline-error">'
                    f"<strong>Unable to respond:</strong> {escape_html(exc.user_message)}"
                    f'<div class="faizal-inline-error-hint">{escape_html(exc.recovery_hint)}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                manager.add_message("assistant", friendly, is_error=True)

            except Exception:
                logging.getLogger("faizalai").exception("Unexpected error during chat generation.")
                fallback = (
                    "An unexpected error occurred while generating a response. "
                    "Please try again or check your connection under Connectors."
                )
                placeholder.markdown(
                    f'<div class="faizal-inline-error">{escape_html(fallback)}</div>',
                    unsafe_allow_html=True,
                )
                manager.add_message("assistant", fallback, is_error=True)
    finally:
        st.session_state.is_generating = False

    # Rerun only on the first turn so the new thread appears immediately in Chat History
    # and the centered homepage input switches cleanly to the bottom-anchored layout.
    return was_empty


def _render_plugins_page() -> None:
    """Dedicated Plugins page — honestly states missing backend functionality."""
    st.markdown('<h1 class="faizal-page-title">Plugins</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="faizal-page-subtitle">Extend FaizalAI with tools and extensions.</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="faizal-panel">
            <div class="faizal-panel-header">
                <div class="faizal-panel-title">Plugin Registry &amp; Management</div>
                <span class="faizal-badge faizal-badge-neutral">Not implemented yet</span>
            </div>
            <p class="faizal-panel-desc">
                No plugins are currently installed or available in this project.
                Adding real plugin support requires a backend plugin registry, manifest validation,
                permission controls, and a safe execution sandbox.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_creators_page() -> None:
    """Dedicated Creators page — honestly states missing backend functionality."""
    st.markdown('<h1 class="faizal-page-title">Creators</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="faizal-page-subtitle">Discover and manage AI assistant creators.</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="faizal-panel">
            <div class="faizal-panel-header">
                <div class="faizal-panel-title">Creator Directory</div>
                <span class="faizal-badge faizal-badge-neutral">Not implemented yet</span>
            </div>
            <p class="faizal-panel-desc">
                No creator accounts or profiles exist in this project yet.
                This section requires a backend database, creator profile schema,
                authentication, and publishing workflow before creators can be listed or managed.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_connectors_page(service: GeminiService, settings: Settings) -> None:
    """Dedicated Connectors page showing the real Gemini integration + missing connectors."""
    st.markdown('<h1 class="faizal-page-title">Connectors</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="faizal-page-subtitle">Manage connected AI providers and external integrations.</p>',
        unsafe_allow_html=True,
    )

    if settings.has_api_key:
        badge_html = '<span class="faizal-badge faizal-badge-ok">Configured</span>'
        desc = (
            "Reads GEMINI_API_KEY from your local .env file and connects directly to Google's "
            "official Gemini API via the google-genai SDK. Your key is never displayed or logged."
        )
    else:
        badge_html = '<span class="faizal-badge faizal-badge-warn">Not configured</span>'
        desc = (
            "GEMINI_API_KEY is missing or still a placeholder in your local .env file. "
            "Add your key to .env and restart the app to enable live responses."
        )

    st.markdown(
        f"""
        <div class="faizal-panel">
            <div class="faizal-panel-header">
                <div class="faizal-panel-title">Google Gemini API</div>
                {badge_html}
            </div>
            <p class="faizal-panel-desc">{desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_options = _get_model_options(settings)
    current_model = st.session_state.selected_model
    if current_model not in model_options:
        current_model = model_options[0]

    selected_model = st.selectbox(
        "Active Gemini model",
        options=model_options,
        index=model_options.index(current_model),
        key="connector_model_selector",
    )
    st.session_state.selected_model = selected_model

    if st.button("Verify Connection", key="btn_verify_gemini"):
        with st.spinner("Checking Gemini API connectivity…"):
            result = service.check_connectivity(model_name=selected_model)
        st.session_state.connectivity_status = result

    status = st.session_state.connectivity_status
    if status is not None:
        if status.ok and status.model_found:
            st.success(status.message)
        elif status.ok:
            st.warning(status.message)
        else:
            st.error(status.message)

    st.markdown(
        """
        <div class="faizal-panel" style="margin-top: 1.1rem;">
            <div class="faizal-panel-header">
                <div class="faizal-panel-title">Third-Party Integrations</div>
                <span class="faizal-badge faizal-badge-neutral">Not implemented yet</span>
            </div>
            <p class="faizal-panel-desc">
                External app connectors (such as messaging platforms, drives, CRMs, or databases)
                are not implemented yet. Connecting external services requires OAuth handling,
                encrypted token storage, and service-specific backend adapters.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_skills_page() -> None:
    """Dedicated Skills page showing the real built-in prompt and honest missing backend."""
    st.markdown('<h1 class="faizal-page-title">Skills</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="faizal-page-subtitle">Explore reusable instructions and assistant capabilities.</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="faizal-panel">
            <div class="faizal-panel-header">
                <div class="faizal-panel-title">Built-in Assistant Prompt</div>
                <span class="faizal-badge faizal-badge-ok">Active</span>
            </div>
            <p class="faizal-panel-desc">
                FaizalAI currently uses a single static system instruction defined in
                <code>config.py</code> covering clarity, honesty, and safety guidelines.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("View active system instruction"):
        st.text(SYSTEM_INSTRUCTION.strip())

    st.markdown(
        """
        <div class="faizal-panel" style="margin-top: 0.9rem;">
            <div class="faizal-panel-header">
                <div class="faizal-panel-title">Custom Skills Library &amp; Categories</div>
                <span class="faizal-badge faizal-badge-neutral">Not implemented yet</span>
            </div>
            <p class="faizal-panel-desc">
                Creating, categorizing, toggling, and persisting custom AI skills is not implemented yet.
                This requires a skill schema, storage backend, and prompt-composition engine.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Entry point for the redesigned FaizalAI application."""
    settings = get_settings()
    setup_logging(settings)

    logo_bytes = _get_cached_logo_bytes(str(LOGO_PATH))
    logo_uri = _logo_data_uri(logo_bytes)
    assistant_avatar: bytes | str | None = logo_bytes if logo_bytes else None

    st.set_page_config(
        page_title=APP_NAME,
        page_icon=str(LOGO_PATH) if LOGO_PATH.is_file() else "💬",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    st.markdown(BASE_CSS, unsafe_allow_html=True)

    manager = _init_session_state(settings)
    service = _get_cached_gemini_service(
        model_name=settings.model_name,
        max_output_tokens=settings.max_output_tokens,
        temperature=settings.temperature,
        request_timeout_seconds=settings.request_timeout_seconds,
        has_key=settings.has_api_key,
    )

    active_page: PageId = normalize_page(st.session_state.active_page)
    st.session_state.active_page = active_page
    if st.query_params.get("page") != active_page:
        st.query_params["page"] = active_page

    _render_sidebar(manager, active_page)

    active_model = st.session_state.selected_model

    if active_page == "plugins":
        _render_plugins_page()
        return
    if active_page == "creators":
        _render_creators_page()
        return
    if active_page == "connectors":
        _render_connectors_page(service, settings)
        return
    if active_page == "skills":
        _render_skills_page()
        return

    # Active page is 'chat'
    if st.session_state.input_feedback:
        st.warning(st.session_state.input_feedback)

    if not manager.has_messages():
        _render_minimal_homepage(logo_uri)
    else:
        for message in manager.get_messages():
            _render_message_bubble(message, assistant_avatar)

    prompt = st.chat_input(
        "Search",
        max_chars=settings.max_user_input_length,
        key="faizal_search_input",
    )
    if prompt is not None:
        should_rerun = _handle_chat_submission(
            raw_prompt=prompt,
            manager=manager,
            service=service,
            settings=settings,
            active_model=active_model,
            assistant_avatar=assistant_avatar,
        )
        if should_rerun:
            st.rerun()


if __name__ == "__main__":
    main()
