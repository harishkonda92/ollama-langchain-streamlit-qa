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
    compute_uploads_fingerprint,
    extract_documents_from_bytes,
    format_context,
    index_uploaded_files,
    split_documents,
)

__all__ = [
    "IndexedCorpus",
    "LocalBM25Retriever",
    "build_chat_model",
    "build_qa_chain",
    "build_retriever",
    "compute_uploads_fingerprint",
    "convert_chat_history",
    "extract_documents_from_bytes",
    "fetch_installed_models",
    "format_context",
    "index_uploaded_files",
    "invoke_answer",
    "split_documents",
    "stream_answer",
]
