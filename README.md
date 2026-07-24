# LangChain + Groq Chatbot (Streamlit)

A Streamlit front-end for a LangChain chatbot backed by Groq-hosted LLMs,
with automatic model fallback and per-session conversation memory.

This app is a direct port of an existing, working Jupyter Notebook
implementation — the chatbot logic (prompt, fallback chain, memory) is
unchanged. Only a Streamlit UI has been built around it.

## Project structure

```text
chatbot-app/
│
├── app.py              # Streamlit UI
├── chatbot.py           # LangChain logic: prompt, fallback LLMs, memory
├── requirements.txt
├── .env.example
├── README.md
└── assets/
```

## Features

- **Fallback models** — primary model with three fallback models, via
  `with_fallbacks()`, exactly as in the original notebook.
- **Session memory** — `RunnableWithMessageHistory` keeps track of the
  conversation per session, using the same in-memory store approach as
  the notebook.
- **Chat UI** — built with `st.chat_message` / `st.chat_input`, with a
  loading spinner while the model responds.
- **Sidebar** — shows the active model, fallback models, session ID, a
  "Clear Chat" button, and an About section.
- **Error handling** — friendly messages for missing API keys, rate
  limits, timeouts, and other unexpected errors, instead of a crash.

## Setup

1. **Clone / copy this folder**, then move into it:

   ```bash
   cd chatbot-app
   ```

2. **Create a virtual environment** (recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate  # on Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your API key**:

   ```bash
   cp .env.example .env
   ```

   Then edit `.env` and set your real Groq API key:

   ```env
   GROQ_API_KEY=your_actual_key
   ```

## Run the app

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) —
open it in your browser.

## Notes

- Conversation memory is **in-memory only** — it lives for as long as the
  Streamlit process is running, and resets if the app restarts. This
  matches the behavior of the original notebook (no persistence layer
  was implemented there either).
- The model names (`lama-3.1-8b-instant`, `openai/gpt-oss-20b`,
  `openai/gpt-oss-safeguard-20b`, `meta-llama/llama-prompt-guard-2-22m`)
  are preserved exactly as specified in the original notebook. If any of
  these are unavailable on your Groq account, update them in
  `chatbot.py` inside `build_llm_with_fallbacks()`.
