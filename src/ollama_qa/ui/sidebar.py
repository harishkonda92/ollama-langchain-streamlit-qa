"""Sidebar configuration, model selection, and RAG upload controls."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from ollama_qa.config import AppSettings, normalize_base_url
from ollama_qa.services.rag_service import IndexedCorpus
from ollama_qa.ui.state import clear_rag_knowledge_base, load_models, sync_rag_uploads


@dataclass(frozen=True)
class SidebarSelection:
    """Active user configuration read from the Streamlit sidebar."""

    model: str
    temperature: float
    base_url: str
    system_prompt: str
    stream_enabled: bool
    use_rag: bool


def render_sidebar(settings: AppSettings) -> SidebarSelection:
    """Render sidebar controls and return active configuration."""
    with st.sidebar:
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
            help="Uploaded files are persisted locally across browser refreshes.",
        )
        normalized_url = normalize_base_url(base_url)
        sync_rag_uploads(uploaded_files, base_url=normalized_url, settings=settings)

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
                clear_rag_knowledge_base(settings)
                st.rerun()

        st.divider()
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    return SidebarSelection(
        model=(selected_model or "").strip(),
        temperature=float(temperature),
        base_url=normalized_url,
        system_prompt=system_prompt,
        stream_enabled=bool(stream_enabled),
        use_rag=bool(rag_enabled and rag_corpus is not None),
    )
