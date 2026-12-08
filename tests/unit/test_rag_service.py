"""Unit tests for ollama_qa.services.rag_service."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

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


def test_ingest_reload_and_clear_sqlite_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "rag_store.sqlite3"
    chroma_dir = tmp_path / "chroma_db"

    corpus1, added1 = rag_service.ingest_and_persist_files(
        [("doc1.md", b"Chroma persists vectors locally on disk.")],
        db_path=db_path,
        persist_directory=chroma_dir,
        base_url="http://localhost:11434",
    )
    assert corpus1 is not None
    assert added1 == 1
    assert corpus1.file_names == ("doc1.md",)
    assert "SQLite persisted" in corpus1.backend_label

    # Re-ingesting same file + adding a second file only adds the new one
    corpus2, added2 = rag_service.ingest_and_persist_files(
        [
            ("doc1.md", b"Chroma persists vectors locally on disk."),
            ("doc2.txt", b"SQLite stores document chunks across browser refreshes."),
        ],
        db_path=db_path,
        persist_directory=chroma_dir,
        base_url="http://localhost:11434",
    )
    assert corpus2 is not None
    assert added2 == 1
    assert corpus2.file_names == ("doc1.md", "doc2.txt")

    # Simulating a browser refresh via load_persisted_corpus
    reloaded = rag_service.load_persisted_corpus(
        db_path=db_path,
        persist_directory=chroma_dir,
        base_url="http://localhost:11434",
    )
    assert reloaded is not None
    assert reloaded.file_names == ("doc1.md", "doc2.txt")
    hits = reloaded.retriever.invoke("What stores chunks across refreshes?")
    assert any("SQLite" in doc.page_content for doc in hits)

    rag_service.clear_persisted_corpus(db_path=db_path, persist_directory=chroma_dir)
    assert (
        rag_service.load_persisted_corpus(
            db_path=db_path,
            persist_directory=chroma_dir,
            base_url="http://localhost:11434",
        )
        is None
    )


def test_chroma_persistence_with_embeddings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db_path = tmp_path / "rag_store.sqlite3"
    chroma_dir = tmp_path / "chroma_db"

    monkeypatch.setattr(
        rag_service,
        "OllamaEmbeddings",
        lambda **kwargs: DeterministicFakeEmbedding(size=32),
    )

    corpus, added = rag_service.ingest_and_persist_files(
        [("vector_doc.txt", b"ChromaDB runs embedded like SQLite for vectors.")],
        db_path=db_path,
        persist_directory=chroma_dir,
        base_url="http://localhost:11434",
        embedding_model="nomic-embed-text",
    )
    assert corpus is not None
    assert added == 1
    assert corpus.backend_label == "Chroma (nomic-embed-text)"
    assert chroma_dir.exists()

    reloaded = rag_service.load_persisted_corpus(
        db_path=db_path,
        persist_directory=chroma_dir,
        base_url="http://localhost:11434",
        embedding_model="nomic-embed-text",
    )
    assert reloaded is not None
    assert reloaded.backend_label == "Chroma (nomic-embed-text)"
    hits = reloaded.retriever.invoke("What runs embedded like SQLite?")
    assert len(hits) == 1
    assert "ChromaDB" in hits[0].page_content

    rag_service.clear_persisted_corpus(db_path=db_path, persist_directory=chroma_dir)
    assert not chroma_dir.exists()


def test_rag_service_chat_archiving_and_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "rag_store.sqlite3"
    chroma_dir = tmp_path / "chroma_db"

    rag_service.ingest_and_persist_files(
        [("alpha.txt", b"Alpha chat secret info")],
        db_path=db_path,
        persist_directory=chroma_dir,
        base_url="http://localhost:11434",
        chat_id="chat-alpha",
    )
    rag_service.ingest_and_persist_files(
        [("beta.txt", b"Beta chat info")],
        db_path=db_path,
        persist_directory=chroma_dir,
        base_url="http://localhost:11434",
        chat_id="chat-beta",
    )

    assert rag_service.archive_chat_corpus(db_path=db_path, chat_id="chat-alpha") == 1
    assert (
        rag_service.load_persisted_corpus(
            db_path=db_path,
            persist_directory=chroma_dir,
            base_url="http://localhost:11434",
            chat_id="chat-alpha",
        )
        is None
    )
    archived_docs = rag_service.list_chat_documents(
        db_path=db_path, chat_id="chat-alpha", include_archived=True
    )
    assert [d.filename for d in archived_docs] == ["alpha.txt"]
    assert archived_docs[0].is_archived is True

    # Beta chat remains active
    beta_corpus = rag_service.load_persisted_corpus(
        db_path=db_path,
        persist_directory=chroma_dir,
        base_url="http://localhost:11434",
        chat_id="chat-beta",
    )
    assert beta_corpus is not None
    assert beta_corpus.file_names == ("beta.txt",)

    # Unarchive Alpha chat restores its RAG corpus
    assert rag_service.unarchive_chat_corpus(db_path=db_path, chat_id="chat-alpha") == 1
    restored_alpha = rag_service.load_persisted_corpus(
        db_path=db_path,
        persist_directory=chroma_dir,
        base_url="http://localhost:11434",
        chat_id="chat-alpha",
    )
    assert restored_alpha is not None
    assert restored_alpha.file_names == ("alpha.txt",)

    # Scoped clear deletes only Alpha
    rag_service.clear_persisted_corpus(
        db_path=db_path, persist_directory=chroma_dir, chat_id="chat-alpha"
    )
    assert (
        rag_service.load_persisted_corpus(
            db_path=db_path,
            persist_directory=chroma_dir,
            base_url="http://localhost:11434",
            chat_id="chat-alpha",
        )
        is None
    )
    assert (
        rag_service.load_persisted_corpus(
            db_path=db_path,
            persist_directory=chroma_dir,
            base_url="http://localhost:11434",
            chat_id="chat-beta",
        )
        is not None
    )
