"""
chatbot.py
----------
Core chatbot logic, reused as-is from the original Jupyter Notebook.

This module encapsulates:
    - The Groq-backed LLM(s) with fallback strategy (`with_fallbacks`)
    - The prompt template (system + history placeholder + human message)
    - Session-based chat memory via `RunnableWithMessageHistory`

Nothing about the original chain construction, fallback order, or memory
wiring has been changed — only wrapped in functions/classes so it can be
imported cleanly by a Streamlit UI.
"""

from __future__ import annotations

import os
from typing import Dict

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
)
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.runnables import RunnableWithFallbacks


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ---------------------------------------------------------------------------
# Model names — identical to the notebook.
# Primary model first, remaining models are fallbacks in order.
# ---------------------------------------------------------------------------
PRIMARY_MODEL_NAME = "lama-3.1-8b-instant"
FALLBACK_MODEL_NAMES = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-safeguard-20b",
    "meta-llama/llama-prompt-guard-2-22m",
]


# ---------------------------------------------------------------------------
# In-memory session store (same dict-based approach as the notebook).
# NOTE: this resets whenever the Streamlit process restarts — this mirrors
# the notebook's behavior exactly (no persistence layer was implemented
# there either).
# ---------------------------------------------------------------------------
_store: Dict[str, BaseChatMessageHistory] = {}


def get_session_by_id(session_id: str) -> BaseChatMessageHistory:
    """Return (or create) the chat history for a given session id.

    Identical logic to the notebook's `get_session_by_id`.
    """
    if session_id not in _store:
        _store[session_id] = InMemoryChatMessageHistory()
    return _store[session_id]


def clear_session(session_id: str) -> None:
    """Clear a session's memory (used by the 'Clear Chat' sidebar button)."""
    if session_id in _store:
        _store[session_id].clear()


def build_prompt_template() -> ChatPromptTemplate:
    """Recreate the exact prompt template used in the notebook."""
    return ChatPromptTemplate.from_messages(
        [
            SystemMessagePromptTemplate.from_template("you are an AI assistant"),
            MessagesPlaceholder(variable_name="history"),
            HumanMessagePromptTemplate.from_template("{question}"),
        ]
    )


def build_llm_with_fallbacks() -> RunnableWithFallbacks:
    """Recreate the exact fallback chain used in the notebook.

    Primary: lama-3.1-8b-instant
    Fallbacks, in order: openai/gpt-oss-20b -> openai/gpt-oss-safeguard-20b
                         -> meta-llama/llama-prompt-guard-2-22m
    """
    model = ChatGroq(model=PRIMARY_MODEL_NAME, temperature=0)
    model_one = ChatGroq(model=FALLBACK_MODEL_NAMES[0], temperature=0)
    model_two = ChatGroq(model=FALLBACK_MODEL_NAMES[1], temperature=0)
    model_three = ChatGroq(model=FALLBACK_MODEL_NAMES[2], temperature=0)

    return model.with_fallbacks([model_one, model_two, model_three])


def build_chain_with_history() -> RunnableWithMessageHistory:
    """Assemble prompt | llm and wrap it with session-based memory.

    Mirrors the notebook cells:
        chain = prompt_template | llm
        chain_with_history = RunnableWithMessageHistory(
            chain, get_session_by_id,
            input_messages_key="question",
            history_messages_key="history",
        )
    """
    prompt_template = build_prompt_template()
    llm = build_llm_with_fallbacks()
    chain = prompt_template | llm

    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_session_by_id,
        input_messages_key="question",
        history_messages_key="history",
    )
    return chain_with_history


def get_active_model_name() -> str:
    """Return the name of the primary model currently configured."""
    return PRIMARY_MODEL_NAME
