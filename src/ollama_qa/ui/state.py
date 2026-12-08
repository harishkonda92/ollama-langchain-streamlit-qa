"""Streamlit session state and resource caching helpers."""

from __future__ import annotations

from typing import Any

import streamlit as st

from ollama_qa.config import AppSettings, normalize_base_url
from ollama_qa.services import ollama_service, rag_service
from ollama_qa.services.rag_service import IndexedCorpus


@st.cache_resource(show_spinner=False)
def get_cached_chat_model(
    model: str,
    temperature: float,
    base_url: str,
    auth_token: str | None,
) -> Any:
    """Cache and reuse ``ChatOllama`` instances across Streamlit reruns."""
    auth_headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else None
    return ollama_service.build_chat_model(
        model=model,
        temperature=temperature,
        base_url=base_url,
        auth_headers=auth_headers,
    )


def init_session_state(settings: AppSettings) -> None:
    """Initialize Streamlit session state keys on first run using `.env` defaults."""
    defaults: dict[str, object] = {
        "messages": [],
        "ollama_base_url": settings.ollama_base_url,
        "temperature": settings.temperature,
        "system_prompt": settings.system_prompt,
        "stream_enabled": settings.stream_enabled,
        "rag_enabled": True,
        "rag_corpus": None,
        "rag_error": None,
        "rag_managed_by_uploader": False,
        "models_cache": None,
        "models_error": None,
        "models_loaded_for_url": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_models(
    base_url: str,
    settings: AppSettings,
    *,
    force_refresh: bool = False,
) -> tuple[list[str], str | None]:
    """Fetch and cache installed Ollama models for the current base URL."""
    normalized_url = normalize_base_url(base_url)
    should_fetch = (
        force_refresh
        or st.session_state.models_cache is None
        or st.session_state.models_loaded_for_url != normalized_url
    )
    if should_fetch:
        models, error = ollama_service.fetch_installed_models(
            normalized_url,
            timeout=settings.request_timeout,
            auth_headers=settings.auth_headers(),
        )
        st.session_state.models_cache = models
        st.session_state.models_error = error
        st.session_state.models_loaded_for_url = normalized_url

    return st.session_state.models_cache or [], st.session_state.models_error


def sync_rag_uploads(
    uploaded_files: list[Any] | None,
    *,
    base_url: str,
    settings: AppSettings,
) -> None:
    """Index newly uploaded files into ``st.session_state.rag_corpus``."""
    if not uploaded_files:
        if st.session_state.get("rag_managed_by_uploader"):
            st.session_state.rag_corpus = None
            st.session_state.rag_error = None
            st.session_state.rag_managed_by_uploader = False
        return

    st.session_state.rag_managed_by_uploader = True

    payloads = [(f.name, f.getvalue()) for f in uploaded_files]
    fingerprint = rag_service.compute_uploads_fingerprint(payloads)
    existing: IndexedCorpus | None = st.session_state.rag_corpus
    if existing is not None and existing.fingerprint == fingerprint:
        return

    try:
        with st.spinner("Indexing uploaded documents..."):
            corpus = rag_service.index_uploaded_files(
                payloads,
                base_url=base_url,
                embedding_model=settings.embedding_model,
                auth_headers=settings.auth_headers(),
                chunk_size=settings.rag_chunk_size,
                chunk_overlap=settings.rag_chunk_overlap,
                top_k=settings.rag_top_k,
            )
        st.session_state.rag_corpus = corpus
        st.session_state.rag_error = None
    except Exception as exc:  # noqa: BLE001
        st.session_state.rag_corpus = None
        st.session_state.rag_error = str(exc)
