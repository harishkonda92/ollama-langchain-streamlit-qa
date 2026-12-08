"""Unit tests for ollama_qa.services.rag_service."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from ollama_qa.services import rag_service


def test_extract_documents_from_text_and_unsupported() -> None:
    docs = rag_service.extract_documents_from_bytes(
        "notes.md", b"# Architecture\nStreamlit reruns top to bottom."
    )
    assert len(docs) == 1
    assert docs[0].metadata == {"source": "notes.md"}
    assert "Streamlit reruns" in docs[0].page_content

    with pytest.raises(ValueError, match="Unsupported file type"):
        rag_service.extract_documents_from_bytes("archive.zip", b"123")

    with pytest.raises(ValueError, match="is empty"):
        rag_service.extract_documents_from_bytes("empty.txt", b"   \n")


def test_split_documents_and_bm25_retrieval() -> None:
    raw_docs = [
        Document(
            page_content="Ollama runs large language models locally on macOS and Linux.",
            metadata={"source": "ollama.txt"},
        ),
        Document(
            page_content="Streamlit provides st.write_stream for live token streaming.",
            metadata={"source": "streamlit.md"},
        ),
        Document(
            page_content="LangChain LCEL composes prompts, chat models, and output parsers.",
            metadata={"source": "langchain.md"},
        ),
    ]
    chunks = rag_service.split_documents(raw_docs, chunk_size=200, chunk_overlap=20)
    assert len(chunks) == 3
    assert [c.metadata["chunk_index"] for c in chunks] == [1, 2, 3]

    retriever = rag_service.LocalBM25Retriever(documents=chunks, k=2)
    results = retriever.invoke("How does st.write_stream work in Streamlit?")
    assert len(results) == 2
    assert results[0].metadata["source"] == "streamlit.md"


def test_index_uploaded_files_uses_bm25_by_default_and_formats_context() -> None:
    corpus = rag_service.index_uploaded_files(
        [
            ("guide.txt", b"Use st.cache_resource for caching ChatOllama models."),
            ("faq.md", b"Temperature controls randomness from 0.0 to 2.0."),
        ],
        base_url="http://localhost:11434",
        chunk_size=120,
        chunk_overlap=20,
        top_k=2,
    )
    assert corpus.file_names == ("guide.txt", "faq.md")
    assert corpus.chunk_count >= 2
    assert corpus.backend_label == "Local BM25"

    hits = corpus.retriever.invoke("What does st.cache_resource cache?")
    formatted = rag_service.format_context(hits)
    assert "[1] (guide.txt)" in formatted
    assert "ChatOllama" in formatted


def test_build_retriever_falls_back_when_ollama_embeddings_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_from_documents(*args, **kwargs):
        raise RuntimeError("501 embeddings not enabled")

    monkeypatch.setattr(
        rag_service.InMemoryVectorStore, "from_documents", failing_from_documents
    )
    docs = [Document(page_content="Local fallback test", metadata={"source": "a.txt"})]
    retriever, label = rag_service.build_retriever(
        docs,
        base_url="http://localhost:11434",
        embedding_model="nomic-embed-text",
        k=1,
    )
    assert isinstance(retriever, rag_service.LocalBM25Retriever)
    assert "Local BM25" in label
    assert "unavailable" in label
