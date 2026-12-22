# FaizalAI — AI Customer Support Chatbot

**FaizalAI** is a modern, session-aware AI customer support chatbot built with **Python**, **Streamlit**, and the official **Google Gen AI Python SDK (`google-genai`)**. It provides a sleek dark-navy SaaS interface with progressive response streaming, multi-turn conversation history, friendly error handling, and strict API key protection.

---

## Features

- **Real Google Gemini Integration** using the official `google-genai` SDK (no fake/simulated responses).
- **Progressive Streaming Responses** with a typing indicator and safe non-streaming fallback.
- **Multi-Turn Conversation Context** with a bounded context window (`MAX_CONTEXT_MESSAGES`, default `20`).
- **Session Management**: start a new isolated chat, switch between recent in-session chats, or clear the active chat with a two-step confirmation.
- **Premium Dark SaaS UI**: deep navy theme with blue/violet accents, responsive layout for desktop (`1920×1080`) and smaller tablet/mobile viewports, and clickable starter prompts.
- **Built-in Diagnostics & Safety**: sidebar API connectivity check, secret-redacting log filter, input validation, duplicate-submission prevention, and friendly error recovery messages.

> **Storage Note:** Conversation history is stored in memory inside your current browser session only. It is **not** saved to an external database.

---

## Technologies Used

- **Python 3.12** (compatible with Python 3.10+)
- **Streamlit** (`streamlit`) — web UI and session state
- **Google Gen AI SDK** (`google-genai`) — Gemini API client and streaming
- **python-dotenv** (`python-dotenv`) — local `.env` configuration
- **pytest** (`pytest`) — automated unit testing

---

## Project Folder Structure

```text
faizalai/
├── app.py                  # Streamlit UI, styling, welcome screen, and chat loop
├── chat_manager.py         # Session-scoped conversation history and context trimming
├── config.py               # Environment loading, defaults, system prompt, and logging
├── gemini_service.py       # Official Google Gemini SDK integration & error handling
├── utils.py                # Input validation, secret redaction, HTML escaping, helpers
├── requirements.txt        # Minimal Python dependencies
├── .env                    # Local secret config (gitignored — NEVER commit)
├── .env.example            # Safe template for environment variables
├── .gitignore              # Protects .env, .venv, caches, and IDE files
├── README.md               # Documentation
├── assets/
│   └── logo.png            # FaizalAI brand mark
└── tests/
    └── test_chat_manager.py # Automated unit tests (mocked — no live API key needed)
```

---

## Setup Instructions (Windows 11)

### 1. Open a terminal inside `faizalai/`

```powershell
cd "c:\Anti-gravity projects\faizalai"
```

### 2. Create and activate a virtual environment (already created if built via Antigravity)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Get a Google Gemini API key

1. Visit **Google AI Studio**: [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)
2. Sign in with your Google account.
3. Click **Create API key** and copy the generated key.

### 5. Configure your `.env` file

Open `faizalai\.env` (or copy `.env.example` to `.env`) and set your key:

```env
GEMINI_API_KEY=your_actual_api_key_here
```

Optional overrides you can add to `.env`:

```env
GEMINI_MODEL=gemini-3.8-flash
GEMINI_MAX_OUTPUT_TOKENS=2048
GEMINI_TEMPERATURE=0.4
MAX_CONTEXT_MESSAGES=20
LOG_LEVEL=INFO
```

### 6. Run the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal (typically `http://localhost:8501`).

---

## Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Security Warning: Protect Your API Key

**Never publish, commit, or share your `GEMINI_API_KEY`.**

If an API key is exposed publicly (for example, committed to GitHub, posted in a screenshot, or pasted into a forum):
- Unauthorized users can consume your quota or rack up charges on your billing account.
- Automated scanners find leaked keys within minutes.
- **If a key is ever exposed**, immediately revoke/delete it in Google AI Studio and generate a new one.

FaizalAI enforces these protections:
- Reads `GEMINI_API_KEY` only from environment variables / local `.env`.
- Excludes `.env` in `.gitignore`.
- Never displays the key in the browser UI, error messages, or logs.

---

## Uploading Safely to GitHub

1. Initialize Git inside `faizalai/`:
   ```powershell
   git init
   ```
2. Verify `.env` is **ignored** before staging:
   ```powershell
   git status
   ```
   Confirm `.env` and `.venv/` do **not** appear under untracked files.
3. Double-check with:
   ```powershell
   git check-ignore -v .env
   ```
4. Stage, commit, and push only safe files:
   ```powershell
   git add .
   git commit -m "Initial FaizalAI chatbot implementation"
   git branch -M main
   git remote add origin https://github.com/<your-username>/faizalai.git
   git push -u origin main
   ```

---

## Troubleshooting

| Problem | Cause & Fix |
| --- | --- |
| **API key needed** banner in the app | Open `faizalai\.env`, paste your real `GEMINI_API_KEY`, save, and restart Streamlit. |
| **Invalid API key** error | Confirm there are no extra quotes or spaces around the key, and check it is active in Google AI Studio. |
| **Model unavailable** error | Choose another model from the sidebar selector (e.g., `gemini-flash-latest`) or update `GEMINI_MODEL` in `.env`. |
| **Rate limit / Quota reached** | Wait a moment for rate limits to reset, or check your quota/billing in Google AI Studio. |
| **Network error** | Check internet connectivity, VPN, firewall, or proxy settings, then click **Verify API Connection** in the sidebar. |
| **Port 8501 already in use** | Run with another port: `.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502`. |
