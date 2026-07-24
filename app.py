"""
app.py
------
Streamlit front-end for the LangChain + Groq chatbot defined in chatbot.py.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os
import uuid

import streamlit as st
from dotenv import load_dotenv
import os 
api_key = os.getenv('GROQ_API_KEY')
from chatbot import (
    build_chain_with_history,
    clear_session,
    get_active_model_name,
    get_session_by_id,
    FALLBACK_MODEL_NAMES,
)

load_dotenv()


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LangChain Groq Chatbot",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_chain():
    """Build the chain (with fallbacks + memory) once per app process.

    Cached so the LLM clients aren't re-instantiated on every rerun.
    """
    return build_chain_with_history()


def _missing_api_key() -> bool:
    return not os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]

if "messages" not in st.session_state:
    # Local copy of the conversation purely for rendering in the UI.
    # The actual memory used by the chain lives in chatbot.py's session store.
    st.session_state.messages = []


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🤖 LangChain Groq Chatbot")
    st.caption("A Streamlit front-end for a LangChain + Groq chatbot")

    st.divider()

    st.subheader("Model")
    st.write(f"**Active model:** `{get_active_model_name()}`")
    with st.expander("Fallback models"):
        for name in FALLBACK_MODEL_NAMES:
            st.write(f"- `{name}`")

    st.divider()

    st.subheader("Session")
    st.write(f"**Session ID:** `{st.session_state.session_id}`")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        clear_session(st.session_state.session_id)
        st.session_state.messages = []
        st.rerun()

    st.divider()

    with st.expander("ℹ️ About", expanded=False):
        st.write(
            "This app wraps an existing LangChain chatbot that uses:\n"
            "- Multiple Groq-hosted LLMs with an automatic fallback chain\n"
            "- Session-based conversation memory "
            "(`RunnableWithMessageHistory`)\n"
            "- A system + history + human message prompt template\n\n"
            "The chatbot logic itself is unchanged from the original "
            "notebook implementation."
        )


# ---------------------------------------------------------------------------
# Main chat interface
# ---------------------------------------------------------------------------
st.title("🤖 Chat Assistant")
st.caption("Ask me anything — I remember our conversation as we go.")

if _missing_api_key():
    st.error(
        "⚠️ No `GROQ_API_KEY` found. Please add it to a `.env` file "
        "(see `.env.example`) and restart the app."
    )
    st.stop()

# Render existing conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
user_input = st.chat_input("Type your message...")

if user_input:
    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                chain_with_history = get_chain()
                result = chain_with_history.invoke(
                    {"question": user_input},
                    config={
                        "configurable": {"session_id": st.session_state.session_id}
                    },
                )
                response_text = result.content

            except Exception as exc:  # noqa: BLE001 — surfaced to the user below
                error_name = type(exc).__name__
                message_lower = str(exc).lower()

                if "api_key" in message_lower or "authentication" in message_lower:
                    response_text = (
                        "🔑 There seems to be a problem with the API key. "
                        "Please check your `GROQ_API_KEY` in the `.env` file."
                    )
                elif "rate limit" in message_lower or "429" in message_lower:
                    response_text = (
                        "⏳ We've hit a rate limit on the model provider. "
                        "Please wait a moment and try again."
                    )
                elif "timeout" in message_lower or "timed out" in message_lower:
                    response_text = (
                        "⌛ The request timed out. Please try again — "
                        "the model may be temporarily slow to respond."
                    )
                else:
                    response_text = (
                        f"❌ Something went wrong ({error_name}). "
                        "Please try again in a moment."
                    )

            st.markdown(response_text)

    st.session_state.messages.append(
        {"role": "assistant", "content": response_text}
    )
