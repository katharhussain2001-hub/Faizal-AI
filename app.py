"""FaizalAI — Premium AI Customer Support Chatbot built with Streamlit and Google Gemini."""

from __future__ import annotations

import base64
import logging
from typing import Any

import streamlit as st

from chat_manager import ChatManager
from config import (
    APP_NAME,
    APP_TAGLINE,
    LOGO_PATH,
    SUPPORTED_MODELS,
    Settings,
    get_settings,
    setup_logging,
)
from gemini_service import GeminiService, GeminiServiceError
from utils import escape_html, format_timestamp, load_logo_bytes, validate_user_message

# ---------------------------------------------------------------------------
# Sample prompts shown on the empty-chat welcome screen
# ---------------------------------------------------------------------------
SAMPLE_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "title": "Return & Refund Guide",
        "subtitle": "Ask what details are usually needed to request a return.",
        "prompt": "What information should I prepare before contacting support about a return or refund?",
    },
    {
        "title": "Account & Password Help",
        "subtitle": "Step-by-step help regaining access to an account safely.",
        "prompt": "I am locked out of my account and cannot reset my password. Can you guide me step by step?",
    },
    {
        "title": "Track a Missing Order",
        "subtitle": "Learn what to check when a shipment seems delayed.",
        "prompt": "My package says delivered, but I have not received it. What steps should I take?",
    },
    {
        "title": "Draft a Support Email",
        "subtitle": "Write a clear message to a company billing team.",
        "prompt": "Help me write a polite, clear email to billing support asking about a duplicate charge.",
    },
)

# ---------------------------------------------------------------------------
# Theme & CSS — Deep navy SaaS aesthetic with subtle blue/violet accents
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg-deep: #060B18;
    --bg-surface: #0D1528;
    --bg-card: #111C34;
    --bg-user: linear-gradient(135deg, rgba(59, 130, 246, 0.20), rgba(139, 92, 246, 0.18));
    --border-subtle: rgba(148, 163, 184, 0.16);
    --border-accent: rgba(96, 165, 250, 0.42);
    --text-primary: #F1F5F9;
    --text-secondary: #94A3B8;
    --text-muted: #64748B;
    --accent-blue: #3B82F6;
    --accent-violet: #8B5CF6;
    --success-bg: rgba(16, 185, 129, 0.12);
    --success-text: #6EE7B7;
    --success-border: rgba(16, 185, 129, 0.30);
    --warn-bg: rgba(245, 158, 11, 0.12);
    --warn-text: #FCD34D;
    --warn-border: rgba(245, 158, 11, 0.32);
    --error-bg: rgba(239, 68, 68, 0.12);
    --error-text: #FCA5A5;
    --error-border: rgba(239, 68, 68, 0.32);
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

/* Main application canvas */
.stApp {
    background:
        radial-gradient(circle at 15% 0%, rgba(59, 130, 246, 0.08), transparent 40%),
        radial-gradient(circle at 85% 5%, rgba(139, 92, 246, 0.08), transparent 42%),
        var(--bg-deep);
    color: var(--text-primary);
    overflow-x: hidden;
}

/* Keep the central chat column comfortable on 1920x1080 and mobile */
.main .block-container {
    max-width: 880px;
    padding-top: 1.5rem;
    padding-bottom: 6.5rem;
    padding-left: 1.5rem;
    padding-right: 1.5rem;
}

/* Hide default Streamlit chrome while keeping sidebar toggle accessible */
#MainMenu, footer, .stAppDeployButton {
    display: none !important;
}
header[data-testid="stHeader"] {
    background: rgba(6, 11, 24, 0.78);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: #091022;
    border-right: 1px solid var(--border-subtle);
}
section[data-testid="stSidebar"] > div {
    padding-top: 1.25rem;
}

/* Header brand bar */
.faizal-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 0.9rem 1.2rem;
    margin-bottom: 1.25rem;
    border-radius: 16px;
    background: rgba(13, 21, 40, 0.88);
    border: 1px solid var(--border-subtle);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.24);
    flex-wrap: wrap;
}
.faizal-brand {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    min-width: 0;
}
.faizal-brand-logo {
    width: 42px;
    height: 42px;
    border-radius: 11px;
    object-fit: cover;
    border: 1px solid rgba(139, 92, 246, 0.35);
    flex-shrink: 0;
}
.faizal-brand-title {
    margin: 0;
    font-size: 1.22rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    line-height: 1.2;
}
.faizal-brand-subtitle {
    margin: 0.1rem 0 0 0;
    font-size: 0.82rem;
    color: var(--text-secondary);
    line-height: 1.2;
}
.faizal-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.36rem 0.78rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 500;
    white-space: nowrap;
}
.faizal-status-ok {
    background: var(--success-bg);
    color: var(--success-text);
    border: 1px solid var(--success-border);
}
.faizal-status-warn {
    background: var(--warn-bg);
    color: var(--warn-text);
    border: 1px solid var(--warn-border);
}
.faizal-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
    background: currentColor;
}

/* API key notice banner */
.faizal-notice {
    border-radius: 14px;
    padding: 0.95rem 1.15rem;
    margin-bottom: 1.25rem;
    border: 1px solid var(--warn-border);
    background: var(--warn-bg);
    color: #FEF3C7;
    font-size: 0.88rem;
    line-height: 1.5;
}
.faizal-notice strong {
    color: #FDE68A;
}
.faizal-notice code {
    background: rgba(15, 23, 42, 0.55);
    padding: 0.12rem 0.38rem;
    border-radius: 5px;
    font-size: 0.82rem;
    color: #E2E8F0;
}

/* Welcome hero */
.faizal-welcome {
    text-align: center;
    padding: 2.2rem 1rem 1.4rem 1rem;
}
.faizal-welcome-logo {
    width: 74px;
    height: 74px;
    border-radius: 18px;
    object-fit: cover;
    margin-bottom: 1rem;
    border: 1px solid rgba(139, 92, 246, 0.35);
    box-shadow: 0 12px 30px rgba(59, 130, 246, 0.18);
}
.faizal-welcome h2 {
    margin: 0 0 0.55rem 0;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--text-primary);
}
.faizal-welcome p {
    margin: 0 auto;
    max-width: 560px;
    font-size: 0.96rem;
    line-height: 1.6;
    color: var(--text-secondary);
}
.faizal-suggestions-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin: 1rem 0 0.65rem 0;
}

/* Buttons (sidebar + prompt cards) */
.stButton > button {
    border-radius: 12px;
    border: 1px solid var(--border-subtle);
    background: var(--bg-card);
    color: var(--text-primary);
    font-size: 0.88rem;
    font-weight: 500;
    padding: 0.68rem 0.95rem;
    min-height: 2.7rem;
    height: auto;
    white-space: normal !important;
    word-break: break-word;
    overflow: hidden;
    transition: border-color 0.15s ease, background 0.15s ease;
    text-align: left;
    justify-content: flex-start;
    line-height: 1.42;
}
.stButton > button > div,
.stButton > button p {
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    text-align: left;
    width: 100%;
    margin: 0;
}
.stButton > button p + p {
    margin-top: 0.25rem;
    font-size: 0.8rem;
    color: var(--text-secondary);
    font-weight: 400;
}
.stButton > button:hover {
    border-color: var(--border-accent);
    background: #162442;
    color: #FFFFFF;
}
.stButton > button:disabled,
.stButton > button[disabled] {
    background: rgba(15, 23, 42, 0.65) !important;
    border-color: rgba(148, 163, 184, 0.14) !important;
    color: #94A3B8 !important;
    opacity: 0.72 !important;
    cursor: not-allowed;
}
.stButton > button:focus-visible {
    outline: 2px solid var(--accent-blue);
    outline-offset: 2px;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563EB, #7C3AED);
    border: 1px solid rgba(147, 197, 253, 0.3);
    color: #FFFFFF;
    text-align: center;
    justify-content: center;
}
.stButton > button[kind="primary"] p {
    text-align: center;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #3B82F6, #8B5CF6);
    border-color: rgba(191, 219, 254, 0.55);
}

/* Chat message containers */
div[data-testid="stChatMessage"] {
    border-radius: 16px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.75rem;
    border: 1px solid var(--border-subtle);
    background: var(--bg-surface);
    max-width: 100%;
    overflow-wrap: anywhere;
}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: var(--bg-user);
    border-color: rgba(96, 165, 250, 0.28);
}
div[data-testid="stChatMessage"] p,
div[data-testid="stChatMessage"] li {
    color: var(--text-primary);
    font-size: 0.95rem;
    line-height: 1.62;
}
div[data-testid="stChatMessage"] code {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 6px;
    padding: 0.1rem 0.35rem;
    font-size: 0.86rem;
}

.faizal-msg-meta {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    margin-bottom: 0.3rem;
    font-size: 0.76rem;
    color: var(--text-muted);
}
.faizal-msg-author {
    font-weight: 600;
    color: var(--text-secondary);
}

/* Friendly error message card */
.faizal-error-card {
    border-radius: 12px;
    padding: 0.85rem 1rem;
    background: var(--error-bg);
    border: 1px solid var(--error-border);
    color: #FEE2E2;
    font-size: 0.9rem;
    line-height: 1.5;
}
.faizal-error-card strong {
    color: var(--error-text);
}
.faizal-error-hint {
    margin-top: 0.35rem;
    font-size: 0.84rem;
    color: #FECACA;
}

/* Subtle typing indicator while waiting for the first streamed token */
.faizal-typing {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    color: var(--text-secondary);
    font-size: 0.88rem;
    padding: 0.15rem 0;
}
.faizal-typing-dots {
    display: inline-flex;
    gap: 0.24rem;
}
.faizal-typing-dots span {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent-blue);
    opacity: 0.35;
    animation: faizalPulse 1.2s infinite ease-in-out;
}
.faizal-typing-dots span:nth-child(2) { animation-delay: 0.18s; background: #6366F1; }
.faizal-typing-dots span:nth-child(3) { animation-delay: 0.36s; background: var(--accent-violet); }
@keyframes faizalPulse {
    0%, 80%, 100% { opacity: 0.28; transform: translateY(0); }
    40% { opacity: 1; transform: translateY(-2px); }
}

/* Bottom chat input area — override Streamlit's default dark-gray/red surfaces */
div[data-testid="stBottom"],
div[data-testid="stBottom"] > div {
    background: transparent !important;
}
div[data-testid="stBottomBlockContainer"] {
    background: linear-gradient(180deg, rgba(6, 11, 24, 0) 0%, rgba(6, 11, 24, 0.94) 32%, #060B18 100%) !important;
    padding-top: 0.85rem;
    padding-bottom: 1rem;
}
div[data-testid="stChatInput"],
div[data-testid="stChatInput"] > div,
div[data-testid="stChatInput"] > div > div {
    background: #0D1528 !important;
    background-color: #0D1528 !important;
}
div[data-testid="stChatInput"] {
    max-width: 850px;
    margin: 0 auto;
    border-radius: 16px;
    border: 1px solid rgba(148, 163, 184, 0.28) !important;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.38);
    overflow: hidden;
}
div[data-testid="stChatInput"]:focus-within {
    border-color: var(--accent-blue) !important;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.22);
}
div[data-testid="stChatInput"] textarea {
    color: var(--text-primary) !important;
    background: transparent !important;
    font-size: 0.95rem;
}
div[data-testid="stChatInput"] textarea::placeholder {
    color: var(--text-muted) !important;
}
div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"] {
    border-radius: 10px;
    background: linear-gradient(135deg, #2563EB, #7C3AED) !important;
    color: #FFFFFF !important;
    border: none !important;
}
div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"]:hover {
    background: linear-gradient(135deg, #3B82F6, #8B5CF6) !important;
}
div[data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"]:disabled {
    background: rgba(51, 65, 85, 0.65) !important;
    color: #94A3B8 !important;
}

/* Sidebar helper text */
.faizal-sidebar-brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    margin-bottom: 1rem;
}
.faizal-sidebar-brand img {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    border: 1px solid rgba(139, 92, 246, 0.35);
}
.faizal-sidebar-section {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin: 1.15rem 0 0.45rem 0;
}
.faizal-sidebar-meta {
    font-size: 0.8rem;
    color: var(--text-secondary);
    line-height: 1.5;
    padding: 0.65rem 0.75rem;
    border-radius: 10px;
    background: rgba(17, 28, 52, 0.72);
    border: 1px solid var(--border-subtle);
}
.faizal-confirm-box {
    border-radius: 11px;
    padding: 0.7rem 0.8rem;
    margin-top: 0.5rem;
    background: rgba(239, 68, 68, 0.10);
    border: 1px solid rgba(239, 68, 68, 0.30);
    color: #FECACA;
    font-size: 0.82rem;
}

/* Responsive adjustments for tablets and phones */
@media (max-width: 768px) {
    .main .block-container {
        padding-top: 1rem;
        padding-left: 0.85rem;
        padding-right: 0.85rem;
        padding-bottom: 6rem;
    }
    .faizal-header {
        padding: 0.75rem 0.9rem;
    }
    .faizal-brand-title {
        font-size: 1.08rem;
    }
    .faizal-welcome {
        padding: 1rem 0.25rem 0.7rem 0.25rem;
    }
    .faizal-welcome-logo {
        width: 58px;
        height: 58px;
        margin-bottom: 0.65rem;
    }
    .faizal-welcome h2 {
        font-size: 1.32rem;
    }
    div[data-testid="stChatMessage"] {
        padding: 0.82rem 0.88rem;
    }
}
</style>
"""


def _logo_data_uri(logo_bytes: bytes | None) -> str | None:
    """Convert raw PNG bytes into a base64 data URI for inline HTML brand marks."""
    if not logo_bytes:
        return None
    encoded = base64.b64encode(logo_bytes).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _init_session_state(settings: Settings) -> ChatManager:
    """Initialize Streamlit session state once per browser session."""
    if "chat_manager" not in st.session_state:
        st.session_state.chat_manager = ChatManager(
            max_context_messages=settings.max_context_messages
        )
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = settings.model_name
    if "queued_prompt" not in st.session_state:
        st.session_state.queued_prompt = None
    if "connectivity_status" not in st.session_state:
        st.session_state.connectivity_status = None
    if "is_generating" not in st.session_state:
        st.session_state.is_generating = False
    if "input_feedback" not in st.session_state:
        st.session_state.input_feedback = None
    return st.session_state.chat_manager


def _get_model_options(settings: Settings) -> list[str]:
    """Build model dropdown options preserving any custom .env GEMINI_MODEL."""
    options = list(SUPPORTED_MODELS)
    if settings.model_name and settings.model_name not in options:
        options.insert(0, settings.model_name)
    return options


def _render_header(logo_uri: str | None, settings: Settings, active_model: str) -> None:
    """Render the top application header with brand mark and safe status badge."""
    logo_html = (
        f'<img src="{logo_uri}" alt="{escape_html(APP_NAME)} logo" class="faizal-brand-logo" />'
        if logo_uri
        else ""
    )
    if settings.has_api_key:
        status_cls = "faizal-status-ok"
        status_label = f"Ready · {escape_html(active_model)}"
    else:
        status_cls = "faizal-status-warn"
        status_label = "API key needed"

    st.markdown(
        f"""
        <div class="faizal-header">
            <div class="faizal-brand">
                {logo_html}
                <div>
                    <div class="faizal-brand-title">{escape_html(APP_NAME)}</div>
                    <div class="faizal-brand-subtitle">{escape_html(APP_TAGLINE)}</div>
                </div>
            </div>
            <div class="faizal-status-pill {status_cls}">
                <span class="faizal-dot"></span>
                <span>{status_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_missing_key_notice() -> None:
    """Display clear setup guidance when GEMINI_API_KEY is not configured."""
    st.markdown(
        """
        <div class="faizal-notice">
            <strong>Setup required:</strong> <code>GEMINI_API_KEY</code> is not configured yet.
            Open the local <code>.env</code> file inside the <code>faizalai/</code> folder, paste
            your Google Gemini API key from Google AI Studio, save the file, and restart the app.
            FaizalAI will never simulate fake AI replies.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(
    manager: ChatManager,
    service: GeminiService,
    settings: Settings,
    logo_uri: str | None,
) -> str:
    """Render navigation, conversation controls, model selector, and diagnostics."""
    with st.sidebar:
        logo_html = (
            f'<img src="{logo_uri}" alt="{escape_html(APP_NAME)}" />' if logo_uri else ""
        )
        st.markdown(
            f"""
            <div class="faizal-sidebar-brand">
                {logo_html}
                <div>
                    <div style="font-weight:700;font-size:1.05rem;color:#F1F5F9;">{escape_html(APP_NAME)}</div>
                    <div style="font-size:0.75rem;color:#94A3B8;">Support Workspace</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Primary conversation actions
        if st.button("＋ New Conversation", type="primary", width="stretch", key="btn_new_chat"):
            manager.new_conversation(archive_current=True)
            st.session_state.input_feedback = None
            st.session_state.queued_prompt = None
            st.rerun()

        if st.button(
            "Clear Current Chat",
            width="stretch",
            disabled=not manager.has_messages(),
            key="btn_request_clear",
        ):
            manager.request_clear_confirmation()
            st.rerun()

        if manager.awaiting_clear_confirmation:
            st.markdown(
                '<div class="faizal-confirm-box">Clear all messages in this conversation? '
                "This cannot be undone.</div>",
                unsafe_allow_html=True,
            )
            col_yes, col_no = st.columns(2)
            with col_yes:
                if st.button("Yes, clear", width="stretch", key="btn_confirm_clear"):
                    manager.clear_conversation()
                    st.session_state.input_feedback = None
                    st.rerun()
            with col_no:
                if st.button("Cancel", width="stretch", key="btn_cancel_clear"):
                    manager.cancel_clear_confirmation()
                    st.rerun()

        # In-session archived conversations
        archived = manager.archived_conversations
        if archived:
            st.markdown('<div class="faizal-sidebar-section">Session History</div>', unsafe_allow_html=True)
            for conv in archived[:8]:
                label = conv.title or "Previous conversation"
                if st.button(
                    label,
                    width="stretch",
                    key=f"switch_{conv.conversation_id}",
                ):
                    manager.switch_conversation(conv.conversation_id)
                    st.session_state.input_feedback = None
                    st.rerun()

        # Model configuration & connectivity check
        st.markdown('<div class="faizal-sidebar-section">AI Model</div>', unsafe_allow_html=True)
        model_options = _get_model_options(settings)
        current_model = st.session_state.selected_model
        if current_model not in model_options:
            current_model = model_options[0]

        selected_model = st.selectbox(
            "Gemini model",
            options=model_options,
            index=model_options.index(current_model),
            label_visibility="collapsed",
            key="model_selector",
        )
        st.session_state.selected_model = selected_model

        if st.button("Verify API Connection", width="stretch", key="btn_verify_api"):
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

        # Session statistics & honest storage notice
        st.markdown('<div class="faizal-sidebar-section">Session Info</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="faizal-sidebar-meta">
                <div><strong>Messages:</strong> {manager.message_count} ({manager.user_turn_count} sent)</div>
                <div><strong>Context window:</strong> Last {manager.max_context_messages} messages</div>
                <div style="margin-top:0.4rem;color:#64748B;">
                    Conversations live in your browser session only and are not saved to a database.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="faizal-sidebar-section">Privacy & Security</div>', unsafe_allow_html=True)
        st.caption(
            "Do not paste passwords, full card numbers, or API keys into chat. "
            "Your GEMINI_API_KEY is read from local environment variables only."
        )

    return selected_model


def _render_welcome_screen(logo_uri: str | None) -> None:
    """Render the empty-chat hero and clickable sample support prompts."""
    logo_html = (
        f'<img src="{logo_uri}" alt="{escape_html(APP_NAME)} icon" class="faizal-welcome-logo" />'
        if logo_uri
        else ""
    )
    st.markdown(
        f"""
        <div class="faizal-welcome">
            {logo_html}
            <h2>How can I help you today?</h2>
            <p>
                Welcome to {escape_html(APP_NAME)}, your AI customer support assistant powered by
                Google Gemini. Ask a question below or pick a starter prompt to get going.
            </p>
        </div>
        <div class="faizal-suggestions-label">Suggested questions</div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="medium")
    for idx, item in enumerate(SAMPLE_PROMPTS):
        target_col = col1 if idx % 2 == 0 else col2
        with target_col:
            button_label = f"**{item['title']}**\n\n{item['subtitle']}"
            if st.button(button_label, width="stretch", key=f"sample_prompt_{idx}"):
                st.session_state.queued_prompt = item["prompt"]
                st.rerun()


def _render_message_bubble(message: dict[str, Any], assistant_avatar: bytes | str | None) -> None:
    """Render a single user or assistant chat message cleanly."""
    role = message["role"]
    author = "You" if role == "user" else APP_NAME
    avatar = None if role == "user" else assistant_avatar
    ts_label = format_timestamp(message.get("timestamp"))
    meta_html = (
        f'<div class="faizal-msg-meta">'
        f'<span class="faizal-msg-author">{escape_html(author)}</span>'
        f'{f"<span>{escape_html(ts_label)}</span>" if ts_label else ""}'
        f"</div>"
    )

    with st.chat_message(role, avatar=avatar):
        st.markdown(meta_html, unsafe_allow_html=True)
        if message.get("is_error"):
            st.markdown(
                f'<div class="faizal-error-card">{escape_html(message["content"])}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(message["content"])


def _handle_user_prompt(
    raw_prompt: str,
    manager: ChatManager,
    service: GeminiService,
    settings: Settings,
    active_model: str,
    assistant_avatar: bytes | str | None,
) -> None:
    """Validate input, append user message immediately, and stream the Gemini reply."""
    if st.session_state.is_generating:
        return

    is_valid, cleaned_prompt, error_message = validate_user_message(
        raw_prompt,
        max_length=settings.max_user_input_length,
    )
    if not is_valid:
        st.session_state.input_feedback = error_message
        return

    if manager.is_duplicate_submission(cleaned_prompt, window_seconds=2.0):
        return

    st.session_state.input_feedback = None
    manager.mark_submitted(cleaned_prompt)
    user_message = manager.add_message("user", cleaned_prompt)

    # Render the user's message immediately before contacting the AI backend.
    _render_message_bubble(user_message, assistant_avatar)

    # If the API key is missing, record a clear friendly error without fabricating an AI answer.
    if not service.is_configured:
        err_text = (
            "GEMINI_API_KEY is not configured yet. Add your real API key to "
            "faizalai/.env and restart the application to receive live Gemini responses."
        )
        err_msg = manager.add_message("assistant", err_text, is_error=True)
        _render_message_bubble(err_msg, assistant_avatar)
        return

    st.session_state.is_generating = True
    try:
        context_messages = manager.get_context_messages(settings.max_context_messages)
        with st.chat_message("assistant", avatar=assistant_avatar):
            st.markdown(
                f'<div class="faizal-msg-meta">'
                f'<span class="faizal-msg-author">{escape_html(APP_NAME)}</span>'
                f"<span>Responding…</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            placeholder = st.empty()
            placeholder.markdown(
                """
                <div class="faizal-typing">
                    <span>FaizalAI is typing</span>
                    <span class="faizal-typing-dots"><span></span><span></span><span></span></span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            full_chunks: list[str] = []
            try:
                for chunk in service.stream_response(context_messages, model_name=active_model):
                    full_chunks.append(chunk)
                    placeholder.markdown("".join(full_chunks) + " ▌")

                final_text = "".join(full_chunks).strip()
                if not final_text:
                    raise GeminiServiceError(
                        error_type="empty_response",
                        user_message="FaizalAI received an empty response from Gemini.",
                        recovery_hint="Please try rephrasing your question or sending it again.",
                    )

                placeholder.markdown(final_text)
                manager.add_message("assistant", final_text)

            except GeminiServiceError as exc:
                friendly_text = f"{exc.user_message}\n\nNext step: {exc.recovery_hint}"
                placeholder.markdown(
                    f'<div class="faizal-error-card">'
                    f"<strong>Unable to respond:</strong> {escape_html(exc.user_message)}"
                    f'<div class="faizal-error-hint">{escape_html(exc.recovery_hint)}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                manager.add_message("assistant", friendly_text, is_error=True)

            except Exception:
                logging.getLogger("faizalai").exception("Unexpected error while handling chat turn.")
                fallback_msg = (
                    "An unexpected error occurred while generating a response. "
                    "Please try again or verify your API connection in the sidebar."
                )
                placeholder.markdown(
                    f'<div class="faizal-error-card">{escape_html(fallback_msg)}</div>',
                    unsafe_allow_html=True,
                )
                manager.add_message("assistant", fallback_msg, is_error=True)
    finally:
        st.session_state.is_generating = False


def main() -> None:
    """Entry point for the FaizalAI Streamlit web application."""
    settings = get_settings()
    setup_logging(settings)

    logo_bytes = load_logo_bytes(LOGO_PATH)
    logo_uri = _logo_data_uri(logo_bytes)
    assistant_avatar: bytes | str | None = logo_bytes if logo_bytes else "🤖"

    st.set_page_config(
        page_title=f"{APP_NAME} — {APP_TAGLINE}",
        page_icon=str(LOGO_PATH) if LOGO_PATH.is_file() else "💬",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    manager = _init_session_state(settings)
    service = GeminiService(settings=settings)

    active_model = _render_sidebar(manager, service, settings, logo_uri)
    _render_header(logo_uri, settings, active_model)

    if not settings.has_api_key:
        _render_missing_key_notice()

    if st.session_state.input_feedback:
        st.warning(st.session_state.input_feedback)

    # Render either the welcome screen or the active conversation history.
    if not manager.has_messages() and not st.session_state.queued_prompt:
        _render_welcome_screen(logo_uri)
    else:
        for message in manager.get_messages():
            _render_message_bubble(message, assistant_avatar)

    # Accept text from either the chat input bar (Enter or Send button) or a clicked suggestion.
    chat_prompt = st.chat_input(
        "Ask FaizalAI a customer support question…",
        max_chars=settings.max_user_input_length,
        key="faizal_chat_input",
    )

    queued_prompt = st.session_state.queued_prompt
    st.session_state.queued_prompt = None
    pending_prompt = chat_prompt if chat_prompt is not None else queued_prompt

    if pending_prompt is not None:
        _handle_user_prompt(
            raw_prompt=pending_prompt,
            manager=manager,
            service=service,
            settings=settings,
            active_model=active_model,
            assistant_avatar=assistant_avatar,
        )
        # Rerun once the turn completes so sidebar counters, clear button state,
        # and any validation feedback update immediately.
        st.rerun()


if __name__ == "__main__":
    main()
