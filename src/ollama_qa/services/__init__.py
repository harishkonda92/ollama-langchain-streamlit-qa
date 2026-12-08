"""Backend service modules for Ollama LLM orchestration and RAG."""

from ollama_qa.services.ollama_service import (
    build_chat_model,
    build_qa_chain,
    convert_chat_history,
    fetch_installed_models,
    invoke_answer,
    stream_answer,
)
from ollama_qa.services.rag_service import (
    IndexedCorpus,
    LocalBM25Retriever,
    build_retriever,
    clear_persisted_corpus,
    compute_file_fingerprint,
    compute_uploads_fingerprint,
    extract_documents_from_bytes,
    format_context,
    index_uploaded_files,
    ingest_and_persist_files,
    load_persisted_corpus,
    split_documents,
)
from ollama_qa.services.rag_store import SQLiteChunkStore, StoredDocument

__all__ = [
    "IndexedCorpus",
    "LocalBM25Retriever",
    "SQLiteChunkStore",
    "StoredDocument",
    "build_chat_model",
    "build_qa_chain",
    "build_retriever",
    "clear_persisted_corpus",
    "compute_file_fingerprint",
    "compute_uploads_fingerprint",
    "convert_chat_history",
    "extract_documents_from_bytes",
    "fetch_installed_models",
    "format_context",
    "index_uploaded_files",
    "ingest_and_persist_files",
    "invoke_answer",
    "load_persisted_corpus",
    "split_documents",
    "stream_answer",
]
