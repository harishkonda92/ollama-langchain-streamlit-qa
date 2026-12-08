"""Main Streamlit chat interface for the Ollama Q&A assistant."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import streamlit as st

from ollama_qa import config
from ollama_qa.services import ollama_service, rag_service
from ollama_qa.ui.sidebar import SidebarSelection, render_sidebar
from ollama_qa.ui.state import get_cached_chat_model, get_chat_store, init_session_state


def format_stats_caption(stats: dict[str, Any]) -> str:
    """Format response latency, word count, throughput, and chunk statistics."""
    elapsed = float(stats.get("elapsed_s", 0.0))
    words = int(stats.get("words", 0))
    mode = stats.get("mode", "streamed")
    chunks = stats.get("chunks")
    rate = (words / elapsed) if elapsed > 0 else 0.0

    parts = [f"{elapsed:.2f}s", f"{words} words"]
    if rate > 0:
        parts.append(f"~{rate:.1f} words/s")
    if isinstance(chunks, int) and chunks > 0:
        parts.append(f"{chunks} chunks")
    parts.append(f"mode: {mode}")
    return " • ".join(parts)


def render_message_extras(message: dict[str, Any]) -> None:
    """Render timing/token stats and RAG source citations for an assistant turn."""
    stats = message.get("stats")
    if isinstance(stats, dict):
        st.caption(format_stats_caption(stats))

    sources = message.get("sources")
    if isinstance(sources, list) and sources:
        with st.expander(f"Sources used ({len(sources)})", expanded=False):
            for idx, src in enumerate(sources, start=1):
                label = src.get("label", "Document")
                snippet = src.get("snippet", "")
                st.markdown(f"**[{idx}] {label}**")
                if snippet:
                    st.caption(snippet)


def _retrieve_rag_context(
    question: str,
    *,
    use_rag: bool,
) -> tuple[str, list[dict[str, str]]]:
    """Retrieve matching document passages and source metadata when RAG is enabled."""
    if not use_rag or st.session_state.rag_corpus is None:
        return "", []

    retrieved_docs = st.session_state.rag_corpus.retriever.invoke(question)
    if not retrieved_docs:
        return "", []

    context_text = rag_service.format_context(retrieved_docs)
    sources_payload: list[dict[str, str]] = []
    for doc in retrieved_docs:
        src_name = str(doc.metadata.get("source", "Document"))
        page = doc.metadata.get("page")
        label = f"{src_name} (page {page})" if page is not None else src_name
        snippet = doc.page_content.strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = f"{snippet[:217]}..."
        sources_payload.append({"label": label, "snippet": snippet})
    return context_text, sources_payload


def _generate_assistant_reply(
    question: str,
    *,
    selection: SidebarSelection,
    prior_history: list[dict[str, Any]],
    context_text: str,
    settings: config.AppSettings,
) -> tuple[str, dict[str, Any]]:
    """Run streamed or standard completion and return answer text and stats."""
    cached_llm = get_cached_chat_model(
        selection.model,
        selection.temperature,
        selection.base_url,
        settings.ollama_api_key,
    )
    start_time = time.perf_counter()

    if selection.stream_enabled:
        chunk_count = 0

        def _counted_stream() -> Iterator[str]:
            nonlocal chunk_count
            for chunk in ollama_service.stream_answer(
                question,
                model=selection.model,
                temperature=selection.temperature,
                base_url=selection.base_url,
                history=prior_history,
                system_prompt=selection.system_prompt,
                context=context_text,
                auth_headers=settings.auth_headers(),
                llm=cached_llm,
            ):
                chunk_count += 1
                yield chunk

        streamed = st.write_stream(_counted_stream())
        answer_text = (
            "".join(str(part) for part in streamed)
            if isinstance(streamed, list)
            else str(streamed)
        )
        stats_payload: dict[str, Any] = {
            "elapsed_s": time.perf_counter() - start_time,
            "words": len(answer_text.split()),
            "chunks": chunk_count,
            "mode": "streamed",
        }
        return answer_text, stats_payload

    with st.spinner("Generating response..."):
        answer_text = ollama_service.invoke_answer(
            question,
            model=selection.model,
            temperature=selection.temperature,
            base_url=selection.base_url,
            history=prior_history,
            system_prompt=selection.system_prompt,
            context=context_text,
            auth_headers=settings.auth_headers(),
            llm=cached_llm,
        )
    st.markdown(answer_text)
    stats_payload = {
        "elapsed_s": time.perf_counter() - start_time,
        "words": len(answer_text.split()),
        "mode": "standard",
    }
    return answer_text, stats_payload


def _render_archived_view(archived_chat_id: str, settings: config.AppSettings) -> None:
    """Render an archived conversation and its archived RAG documents in read-only mode."""
    chat_store = get_chat_store(settings)
    session = chat_store.get_chat(archived_chat_id)
    if session is None:
        st.session_state.viewing_archived_chat_id = None
        st.rerun()
        return

    archived_docs = rag_service.list_chat_documents(
        db_path=settings.rag_db_path,
        chat_id=archived_chat_id,
        include_archived=True,
    )
    docs_summary = (
        ", ".join(f"`{doc.filename}` ({doc.chunk_count} chunks)" for doc in archived_docs)
        if archived_docs
        else "None"
    )
    st.info(
        f"Viewing archived chat: **{session.title}** (read-only)\n\n"
        f"Archived RAG documents: {docs_summary}"
    )
    if st.button("Return to Active Chat"):
        st.session_state.viewing_archived_chat_id = None
        st.rerun()

    archived_messages = chat_store.load_messages(archived_chat_id)
    for message in archived_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_message_extras(message)

    st.chat_input("Restore this archived chat from the sidebar to continue...", disabled=True)


def run_app() -> None:
    """Run the Streamlit Ollama Q&A assistant application."""
    st.set_page_config(
        page_title="Local Ollama Q&A Assistant",
        page_icon="🦙",
        layout="centered",
    )
    settings = config.load_settings()
    init_session_state(settings)

    selection = render_sidebar(settings)

    st.title("Local Ollama Q&A Assistant")

    viewing_archived_id = st.session_state.get("viewing_archived_chat_id")
    if viewing_archived_id:
        _render_archived_view(str(viewing_archived_id), settings)
        return

    model_label = selection.model or "none selected"
    mode_label = "Streaming" if selection.stream_enabled else "Standard"
    rag_label = " • RAG: On" if selection.use_rag else ""
    st.caption(
        f"Chat: **{selection.chat_title}** • Model: `{model_label}` • "
        f"Temperature: `{selection.temperature:.2f}` • {mode_label}{rag_label}"
    )

    active_corpus = st.session_state.get("rag_corpus")
    if active_corpus is not None:
        chat_docs = rag_service.list_chat_documents(
            db_path=settings.rag_db_path,
            chat_id=selection.chat_id,
            include_archived=False,
        )
        with st.expander(
            f"Knowledge Base for this chat ({len(active_corpus.file_names)} file(s), "
            f"{active_corpus.chunk_count} chunks)",
            expanded=False,
        ):
            st.caption(f"Retriever: {active_corpus.backend_label}")
            for doc in chat_docs:
                st.markdown(f"- `{doc.filename}` ({doc.chunk_count} chunks)")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_message_extras(message)

    if not st.session_state.messages:
        st.info(
            "Ask a question below to chat with your local Ollama model, "
            "or upload documents in the sidebar for grounded Q&A."
        )

    question = st.chat_input(
        "Ask a question...",
        disabled=not bool(selection.model),
    )

    if question:
        prior_history = list(st.session_state.messages)
        user_record: dict[str, Any] = {"role": "user", "content": question}
        st.session_state.messages.append(user_record)

        chat_store = get_chat_store(settings)
        chat_store.append_message(selection.chat_id, role="user", content=question)

        with st.chat_message("user"):
            st.markdown(question)

        context_text, sources_payload = _retrieve_rag_context(
            question,
            use_rag=selection.use_rag,
        )

        with st.chat_message("assistant"):
            answer_text = ""
            stats_payload: dict[str, Any] = {}
            try:
                answer_text, stats_payload = _generate_assistant_reply(
                    question,
                    selection=selection,
                    prior_history=prior_history,
                    context_text=context_text,
                    settings=settings,
                )
                render_message_extras(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "stats": stats_payload,
                        "sources": sources_payload,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                st.error(
                    f"Unable to get a response from `{selection.model}` "
                    f"at {selection.base_url}: {exc}"
                )
                answer_text = ""

        if answer_text:
            assistant_record: dict[str, Any] = {
                "role": "assistant",
                "content": answer_text,
                "stats": stats_payload,
                "sources": sources_payload,
            }
            st.session_state.messages.append(assistant_record)
            chat_store.append_message(
                selection.chat_id,
                role="assistant",
                content=answer_text,
                stats=stats_payload,
                sources=sources_payload,
            )
