"""Sidebar configuration, chat management, archiving, and RAG upload controls."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from ollama_qa.config import AppSettings, normalize_base_url
from ollama_qa.services import rag_service
from ollama_qa.services.rag_service import IndexedCorpus
from ollama_qa.ui.state import (
    archive_active_chat,
    clear_active_chat_messages,
    clear_rag_knowledge_base,
    create_new_chat,
    delete_archived_chat,
    get_chat_store,
    load_models,
    restore_archived_chat,
    switch_active_chat,
    sync_rag_uploads,
)


@dataclass(frozen=True)
class SidebarSelection:
    """Active user configuration read from the Streamlit sidebar."""

    chat_id: str
    chat_title: str
    model: str
    temperature: float
    base_url: str
    system_prompt: str
    stream_enabled: bool
    use_rag: bool


def _render_chat_section(settings: AppSettings) -> tuple[str, str]:
    """Render active chat switcher, New/Archive buttons, and Archived Chats browser."""
    chat_store = get_chat_store(settings)
    active_chats = chat_store.list_chats(archived=False)
    active_by_id = {chat.id: chat for chat in active_chats}
    current_id = str(st.session_state.active_chat_id)

    st.header("Conversations")
    if active_chats:
        if st.session_state.pop("sync_chat_selector", False) or (
            "active_chat_selector" in st.session_state
            and st.session_state.active_chat_selector not in active_by_id
        ):
            st.session_state.active_chat_selector = current_id

        selected_id = st.selectbox(
            "Active Chat",
            options=[chat.id for chat in active_chats],
            index=[chat.id for chat in active_chats].index(current_id)
            if current_id in active_by_id
            else 0,
            format_func=lambda cid: (
                f"{active_by_id[cid].title} ({active_by_id[cid].message_count})"
            ),
            key="active_chat_selector",
        )
        if selected_id != current_id:
            switch_active_chat(selected_id)
            st.rerun()

    col_new, col_archive = st.columns(2)
    with col_new:
        if st.button("New Chat", use_container_width=True):
            create_new_chat(settings)
            st.rerun()
    with col_archive:
        if st.button("Archive Chat", use_container_width=True):
            archive_active_chat(settings)
            st.rerun()

    archived_chats = chat_store.list_chats(archived=True)
    with st.expander(f"Archived Chats ({len(archived_chats)})", expanded=False):
        if not archived_chats:
            st.caption("No archived chats yet.")
        else:
            archived_by_id = {chat.id: chat for chat in archived_chats}
            if (
                "archived_chat_selector" in st.session_state
                and st.session_state.archived_chat_selector not in archived_by_id
            ):
                del st.session_state["archived_chat_selector"]
            selected_archived_id = st.selectbox(
                "Archived conversation",
                options=[chat.id for chat in archived_chats],
                format_func=lambda cid: (
                    f"{archived_by_id[cid].title} "
                    f"({archived_by_id[cid].message_count} msgs)"
                ),
                key="archived_chat_selector",
            )
            archived_docs = rag_service.list_chat_documents(
                db_path=settings.rag_db_path,
                chat_id=selected_archived_id,
                include_archived=True,
            )
            if archived_docs:
                doc_names = ", ".join(f"`{doc.filename}`" for doc in archived_docs)
                st.caption(f"Archived RAG docs: {doc_names}")
            else:
                st.caption("Archived RAG docs: none")

            c_view, c_restore, c_del = st.columns(3)
            with c_view:
                if st.button("View", key="view_archived_btn", use_container_width=True):
                    st.session_state.viewing_archived_chat_id = selected_archived_id
                    st.rerun()
            with c_restore:
                if st.button("Restore", key="restore_archived_btn", use_container_width=True):
                    restore_archived_chat(selected_archived_id, settings)
                    st.rerun()
            with c_del:
                if st.button("Delete", key="delete_archived_btn", use_container_width=True):
                    delete_archived_chat(selected_archived_id, settings)
                    st.rerun()

    active_chat = active_by_id.get(current_id)
    return current_id, (active_chat.title if active_chat else "New Chat")


def render_sidebar(settings: AppSettings) -> SidebarSelection:
    """Render sidebar controls and return active configuration."""
    with st.sidebar:
        active_chat_id, active_chat_title = _render_chat_section(settings)

        st.divider()
        st.header("Model & Settings")

        base_url = st.text_input(
            "Ollama Base URL",
            key="ollama_base_url",
            help="URL where your local Ollama server is listening (default loaded from .env).",
        )

        if settings.has_ollama_api_key or settings.langsmith_configured:
            env_badges: list[str] = []
            if settings.has_ollama_api_key:
                env_badges.append("Ollama API key loaded from `.env`")
            if settings.langsmith_configured and settings.langsmith_tracing:
                env_badges.append("LangSmith tracing active")
            if env_badges:
                st.caption(" • ".join(env_badges))

        refresh_clicked = st.button("Refresh models", use_container_width=True)
        models, error = load_models(base_url, settings, force_refresh=refresh_clicked)

        if error:
            st.error(error)
            st.caption("Start Ollama (`ollama serve`) and click Refresh models.")
        elif models:
            count = len(models)
            noun = "model" if count == 1 else "models"
            st.success(f"Connected ({count} {noun} found)")
        else:
            st.warning("Connected, but no local models are installed.")
            st.caption("Pull one with `ollama pull qwen2.5:7b` and click Refresh models.")

        if models:
            if "selected_model" not in st.session_state:
                if settings.default_model and settings.default_model in models:
                    st.session_state.selected_model = settings.default_model
            elif st.session_state.selected_model not in models:
                del st.session_state["selected_model"]

            selected_model = st.selectbox(
                "Model",
                options=models,
                key="selected_model",
                help="Select a locally installed Ollama model.",
            )
        else:
            selected_model = st.text_input(
                "Model name",
                placeholder="e.g. qwen2.5:7b",
                key="custom_model",
                help="Enter an Ollama model tag manually.",
            )

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            step=0.05,
            key="temperature",
            help="0.0 is focused and deterministic; higher values produce more creative answers.",
        )

        stream_enabled = st.toggle(
            "Stream responses",
            key="stream_enabled",
            help="Toggle between live token streaming and a single complete response.",
        )

        with st.expander("System Prompt", expanded=False):
            system_prompt = st.text_area(
                "Assistant instructions",
                key="system_prompt",
                height=110,
            )

        st.divider()
        st.subheader("Knowledge Base (RAG)")
        uploader_key = f"rag_uploader_{st.session_state.rag_uploader_version}"
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt", "md", "csv", "json"],
            accept_multiple_files=True,
            key=uploader_key,
            help="Uploaded files are persisted per chat and archived with the chat.",
        )
        normalized_url = normalize_base_url(base_url)
        sync_rag_uploads(
            uploaded_files,
            chat_id=active_chat_id,
            base_url=normalized_url,
            settings=settings,
        )

        rag_error: str | None = st.session_state.rag_error
        rag_corpus: IndexedCorpus | None = st.session_state.rag_corpus
        if rag_error:
            st.error(f"Document indexing failed: {rag_error}")
        elif rag_corpus is not None:
            st.success(
                f"Indexed {len(rag_corpus.file_names)} file(s) • "
                f"{rag_corpus.chunk_count} chunks"
            )
            st.caption("Files: " + ", ".join(f"`{name}`" for name in rag_corpus.file_names))
            st.caption(f"Retriever: {rag_corpus.backend_label}")

        rag_enabled = st.toggle(
            "Use uploaded docs in Q&A",
            key="rag_enabled",
            disabled=rag_corpus is None,
        )

        if rag_corpus is not None:
            if st.button("Clear Knowledge Base", use_container_width=True):
                clear_rag_knowledge_base(settings, chat_id=active_chat_id)
                st.rerun()

        st.divider()
        if st.button("Clear conversation", use_container_width=True):
            clear_active_chat_messages(settings)
            st.rerun()

    return SidebarSelection(
        chat_id=active_chat_id,
        chat_title=active_chat_title,
        model=(selected_model or "").strip(),
        temperature=float(temperature),
        base_url=normalized_url,
        system_prompt=system_prompt,
        stream_enabled=bool(stream_enabled),
        use_rag=bool(rag_enabled and rag_corpus is not None),
    )
