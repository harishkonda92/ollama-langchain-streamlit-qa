"""Streamlit session state, chat persistence, and resource caching helpers."""

from __future__ import annotations

from typing import Any

import streamlit as st

from ollama_qa.config import AppSettings, normalize_base_url
from ollama_qa.services import ollama_service, rag_service
from ollama_qa.services.chat_store import SQLiteChatStore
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


def get_chat_store(settings: AppSettings) -> SQLiteChatStore:
    """Return a ``SQLiteChatStore`` bound to the configured database path."""
    return SQLiteChatStore(settings.chat_db_path)


def init_session_state(settings: AppSettings) -> None:
    """Initialize Streamlit session state keys and restore the active chat from SQLite."""
    defaults: dict[str, object] = {
        "messages": [],
        "active_chat_id": None,
        "loaded_chat_id": None,
        "viewing_archived_chat_id": None,
        "ollama_base_url": settings.ollama_base_url,
        "temperature": settings.temperature,
        "system_prompt": settings.system_prompt,
        "stream_enabled": settings.stream_enabled,
        "rag_enabled": True,
        "rag_corpus": None,
        "rag_error": None,
        "rag_loaded_chat_id": None,
        "rag_last_upload_batch": "",
        "rag_uploader_version": 0,
        "models_cache": None,
        "models_error": None,
        "models_loaded_for_url": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    chat_store = get_chat_store(settings)
    active_chats = chat_store.list_chats(archived=False)
    if not active_chats:
        created = chat_store.create_chat()
        active_chats = [created]

    active_ids = {chat.id for chat in active_chats}
    if st.session_state.active_chat_id not in active_ids:
        st.session_state.active_chat_id = active_chats[0].id

    active_chat_id = str(st.session_state.active_chat_id)
    if st.session_state.loaded_chat_id != active_chat_id:
        st.session_state.messages = chat_store.load_messages(active_chat_id)
        st.session_state.loaded_chat_id = active_chat_id


def auto_name_chat(chat_id: str, settings: AppSettings) -> None:
    """Generate and save a meaningful title for ``chat_id`` if not yet auto-named."""
    chat_store = get_chat_store(settings)
    session = chat_store.get_chat(chat_id)
    if session is None or session.is_auto_named:
        return

    messages = chat_store.load_messages(chat_id)
    docs = rag_service.list_chat_documents(
        db_path=settings.rag_db_path,
        chat_id=chat_id,
        include_archived=True,
    )
    if not messages and not docs:
        return

    model = str(
        st.session_state.get("selected_model")
        or st.session_state.get("custom_model")
        or settings.default_model
        or ""
    ).strip()
    base_url = normalize_base_url(
        str(st.session_state.get("ollama_base_url") or settings.ollama_base_url)
    )

    generated = ollama_service.generate_chat_title(
        messages,
        doc_names=[doc.filename for doc in docs],
        model=model,
        base_url=base_url,
        auth_headers=settings.auth_headers(),
    )
    if generated:
        chat_store.rename_chat(
            chat_id,
            generated,
            mark_auto_named=True,
            preserve_updated_at=True,
        )


def switch_active_chat(chat_id: str) -> None:
    """Switch session pointers to ``chat_id`` and force message/RAG reload."""
    st.session_state.active_chat_id = chat_id
    st.session_state.loaded_chat_id = None
    st.session_state.viewing_archived_chat_id = None
    st.session_state.rag_corpus = None
    st.session_state.rag_error = None
    st.session_state.rag_loaded_chat_id = None
    st.session_state.rag_last_upload_batch = ""
    st.session_state.rag_uploader_version = int(
        st.session_state.get("rag_uploader_version", 0)
    ) + 1


def select_chat(chat_id: str, settings: AppSettings) -> None:
    """Auto-name the previous active chat if needed, then switch to ``chat_id``."""
    previous_id = str(st.session_state.get("active_chat_id") or "")
    if previous_id and previous_id != chat_id:
        auto_name_chat(previous_id, settings)
    switch_active_chat(chat_id)


def create_new_chat(settings: AppSettings) -> str:
    """Auto-name and preserve the previous chat, then create a new active chat."""
    previous_id = str(st.session_state.get("active_chat_id") or "")
    if previous_id:
        auto_name_chat(previous_id, settings)

    new_chat = get_chat_store(settings).create_chat()
    switch_active_chat(new_chat.id)
    st.session_state.messages = []
    st.session_state.loaded_chat_id = new_chat.id
    return new_chat.id


def archive_chat(chat_id: str, settings: AppSettings) -> None:
    """Archive ``chat_id`` and all of its RAG documents."""
    auto_name_chat(chat_id, settings)
    chat_store = get_chat_store(settings)
    chat_store.archive_chat(chat_id)
    rag_service.archive_chat_corpus(db_path=settings.rag_db_path, chat_id=chat_id)

    if str(st.session_state.get("active_chat_id")) == chat_id:
        remaining = chat_store.list_chats(archived=False)
        next_chat = remaining[0] if remaining else chat_store.create_chat()
        switch_active_chat(next_chat.id)


def archive_active_chat(settings: AppSettings) -> str:
    """Archive the currently active chat and return the next active chat ID."""
    chat_id = str(st.session_state.active_chat_id)
    archive_chat(chat_id, settings)
    return str(st.session_state.active_chat_id)


def restore_archived_chat(chat_id: str, settings: AppSettings) -> None:
    """Restore an archived chat and its archived RAG documents back to active."""
    previous_id = str(st.session_state.get("active_chat_id") or "")
    if previous_id and previous_id != chat_id:
        auto_name_chat(previous_id, settings)
    get_chat_store(settings).unarchive_chat(chat_id)
    rag_service.unarchive_chat_corpus(db_path=settings.rag_db_path, chat_id=chat_id)
    switch_active_chat(chat_id)


def delete_archived_chat(chat_id: str, settings: AppSettings) -> None:
    """Permanently delete an archived chat and its persisted RAG documents."""
    get_chat_store(settings).delete_chat(chat_id)
    rag_service.clear_persisted_corpus(
        db_path=settings.rag_db_path,
        persist_directory=settings.rag_chroma_dir,
        chat_id=chat_id,
    )
    if st.session_state.get("viewing_archived_chat_id") == chat_id:
        st.session_state.viewing_archived_chat_id = None


def clear_active_chat_messages(settings: AppSettings) -> None:
    """Clear persisted messages in the currently active chat."""
    chat_id = str(st.session_state.active_chat_id)
    get_chat_store(settings).clear_messages(chat_id)
    st.session_state.messages = []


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
    chat_id: str,
    base_url: str,
    settings: AppSettings,
) -> None:
    """Load persisted RAG docs for ``chat_id`` and ingest any newly uploaded files."""
    if st.session_state.rag_loaded_chat_id != chat_id:
        st.session_state.rag_loaded_chat_id = chat_id
        st.session_state.rag_corpus = None
        try:
            persisted = rag_service.load_persisted_corpus(
                db_path=settings.rag_db_path,
                persist_directory=settings.rag_chroma_dir,
                base_url=base_url,
                chat_id=chat_id,
                embedding_model=settings.embedding_model,
                auth_headers=settings.auth_headers(),
                top_k=settings.rag_top_k,
            )
            if persisted is not None:
                st.session_state.rag_corpus = persisted
                st.session_state.rag_error = None
        except Exception as exc:  # noqa: BLE001
            st.session_state.rag_error = str(exc)

    if not uploaded_files:
        st.session_state.rag_last_upload_batch = ""
        return

    payloads = [(f.name, f.getvalue()) for f in uploaded_files]
    batch_fingerprint = rag_service.compute_uploads_fingerprint(payloads)
    if batch_fingerprint == st.session_state.rag_last_upload_batch:
        return

    try:
        with st.spinner("Indexing & saving uploaded documents..."):
            corpus, _ = rag_service.ingest_and_persist_files(
                payloads,
                db_path=settings.rag_db_path,
                persist_directory=settings.rag_chroma_dir,
                base_url=base_url,
                chat_id=chat_id,
                embedding_model=settings.embedding_model,
                auth_headers=settings.auth_headers(),
                chunk_size=settings.rag_chunk_size,
                chunk_overlap=settings.rag_chunk_overlap,
                top_k=settings.rag_top_k,
            )
        st.session_state.rag_corpus = corpus
        st.session_state.rag_last_upload_batch = batch_fingerprint
        st.session_state.rag_error = None
    except Exception as exc:  # noqa: BLE001
        st.session_state.rag_error = str(exc)


def clear_rag_knowledge_base(settings: AppSettings, *, chat_id: str) -> None:
    """Delete persisted RAG documents for ``chat_id`` and reset session state."""
    rag_service.clear_persisted_corpus(
        db_path=settings.rag_db_path,
        persist_directory=settings.rag_chroma_dir,
        chat_id=chat_id,
    )
    st.session_state.rag_corpus = None
    st.session_state.rag_error = None
    st.session_state.rag_last_upload_batch = ""
    st.session_state.rag_loaded_chat_id = chat_id
    st.session_state.rag_uploader_version = int(
        st.session_state.get("rag_uploader_version", 0)
    ) + 1
