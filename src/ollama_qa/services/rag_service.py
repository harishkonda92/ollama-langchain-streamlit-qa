"""Document loading, chunking, persistence, and LangChain retrieval helpers for RAG."""

from __future__ import annotations

import hashlib
import io
import math
import re
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import Field
from pypdf import PdfReader

from ollama_qa.services.rag_store import DEFAULT_CHAT_ID, SQLiteChunkStore, StoredDocument

SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".pdf"}
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CHROMA_COLLECTION_PREFIX = "ollama_qa_docs"


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def collection_name_for_chat(chat_id: str = DEFAULT_CHAT_ID) -> str:
    """Build a valid Chroma collection name scoped to ``chat_id``."""
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", chat_id.strip()) or DEFAULT_CHAT_ID
    name = f"{_CHROMA_COLLECTION_PREFIX}_{sanitized}"
    return name[:63]


class LocalBM25Retriever(BaseRetriever):
    """Lightweight in-memory Okapi BM25 retriever compatible with LangChain."""

    documents: list[Document] = Field(default_factory=list)
    k: int = Field(default=4, ge=1)
    k1: float = 1.5
    b: float = 0.75

    _doc_term_freqs: list[Counter[str]] = []
    _doc_lengths: list[int] = []
    _avg_doc_len: float = 0.0
    _idf: dict[str, float] = {}

    def model_post_init(self, __context: Any) -> None:
        self._doc_term_freqs = []
        self._doc_lengths = []
        doc_freq: Counter[str] = Counter()

        for doc in self.documents:
            tokens = _tokenize(doc.page_content)
            tf = Counter(tokens)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                doc_freq[term] += 1

        total_docs = len(self.documents)
        self._avg_doc_len = (
            sum(self._doc_lengths) / total_docs if total_docs > 0 else 0.0
        )
        self._idf = {
            term: math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def _score_document(self, query_terms: list[str], index: int) -> float:
        tf = self._doc_term_freqs[index]
        doc_len = self._doc_lengths[index]
        if doc_len == 0 or self._avg_doc_len == 0.0:
            return 0.0

        score = 0.0
        norm = self.k1 * (1.0 - self.b + self.b * (doc_len / self._avg_doc_len))
        for term in query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = self._idf.get(term, 0.0)
            score += idf * ((freq * (self.k1 + 1.0)) / (freq + norm))
        return score

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        if not self.documents:
            return []

        query_terms = _tokenize(query)
        if not query_terms:
            return self.documents[: self.k]

        scored = [
            (self._score_document(query_terms, idx), idx)
            for idx in range(len(self.documents))
        ]
        # Higher BM25 score first; preserve original document order on ties
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [self.documents[idx] for _, idx in scored[: self.k]]


@dataclass(frozen=True)
class IndexedCorpus:
    """Represents an indexed set of uploaded documents ready for retrieval."""

    fingerprint: str
    file_names: tuple[str, ...]
    chunk_count: int
    backend_label: str
    retriever: BaseRetriever
    chat_id: str = DEFAULT_CHAT_ID


def compute_file_fingerprint(filename: str, raw_bytes: bytes) -> str:
    """Compute a SHA-256 fingerprint for a single file's name and contents."""
    hasher = hashlib.sha256()
    hasher.update(filename.encode("utf-8"))
    hasher.update(b"\x00")
    hasher.update(raw_bytes)
    return hasher.hexdigest()


def compute_uploads_fingerprint(files: Sequence[tuple[str, bytes]]) -> str:
    """Compute a stable SHA-256 fingerprint for uploaded file names and contents."""
    hasher = hashlib.sha256()
    for name, raw in sorted(files, key=lambda item: item[0]):
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(raw)
        hasher.update(b"\x00")
    return hasher.hexdigest()


def extract_documents_from_bytes(filename: str, raw_bytes: bytes) -> list[Document]:
    """Extract LangChain ``Document`` objects from an uploaded file payload."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type '{suffix or 'unknown'}' for '{filename}'. "
            f"Supported formats: {supported}."
        )

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        docs: list[Document] = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": filename, "page": page_num},
                    )
                )
        if not docs:
            raise ValueError(f"No extractable text found in PDF '{filename}'.")
        return docs

    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError(f"Uploaded file '{filename}' is empty.")
    return [Document(page_content=text, metadata={"source": filename})]


def split_documents(
    documents: Sequence[Document],
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[Document]:
    """Split documents into overlapping chunks while preserving source metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(list(documents))
    for idx, chunk in enumerate(chunks, start=1):
        chunk.metadata = {**chunk.metadata, "chunk_index": idx}
    return chunks


def build_retriever(
    chunks: Sequence[Document],
    *,
    base_url: str,
    embedding_model: str = "",
    auth_headers: Mapping[str, str] | None = None,
    k: int = 4,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    new_chunks: Sequence[Document] | None = None,
    new_chunk_ids: Sequence[str] | None = None,
) -> tuple[BaseRetriever, str]:
    """Build a retriever using Chroma/Ollama embeddings if configured, or Local BM25."""
    cleaned_embed_model = embedding_model.strip()
    is_persistent = persist_directory is not None
    bm25_base_label = "Local BM25 (SQLite persisted)" if is_persistent else "Local BM25"
    target_collection = collection_name or collection_name_for_chat(DEFAULT_CHAT_ID)

    if cleaned_embed_model:
        client_kwargs = {"headers": dict(auth_headers)} if auth_headers else {}
        try:
            embeddings = OllamaEmbeddings(
                model=cleaned_embed_model,
                base_url=base_url,
                client_kwargs=client_kwargs,
            )
            effective_k = min(k, max(1, len(chunks)))
            if persist_directory is not None:
                persist_path = Path(persist_directory)
                persist_path.mkdir(parents=True, exist_ok=True)
                vector_store = Chroma(
                    collection_name=target_collection,
                    embedding_function=embeddings,
                    persist_directory=str(persist_path),
                )
                if new_chunks:
                    ids = list(new_chunk_ids) if new_chunk_ids else None
                    vector_store.add_documents(list(new_chunks), ids=ids)
                elif chunks and vector_store._collection.count() == 0:
                    vector_store.add_documents(list(chunks))

                return (
                    vector_store.as_retriever(search_kwargs={"k": effective_k}),
                    f"Chroma ({cleaned_embed_model})",
                )

            vector_store = InMemoryVectorStore.from_documents(
                list(chunks),
                embedding=embeddings,
            )
            return (
                vector_store.as_retriever(search_kwargs={"k": effective_k}),
                f"Ollama embeddings ({cleaned_embed_model})",
            )
        except Exception as exc:  # noqa: BLE001
            return (
                LocalBM25Retriever(documents=list(chunks), k=k),
                f"{bm25_base_label} (Ollama embeddings unavailable: {exc})",
            )

    return LocalBM25Retriever(documents=list(chunks), k=k), bm25_base_label


def index_uploaded_files(
    files: Sequence[tuple[str, bytes]],
    *,
    base_url: str,
    embedding_model: str = "",
    auth_headers: Mapping[str, str] | None = None,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    top_k: int = 4,
) -> IndexedCorpus:
    """Parse, chunk, and index uploaded files in memory into a ready-to-query corpus."""
    all_docs: list[Document] = []
    file_names: list[str] = []
    for filename, raw_bytes in files:
        file_names.append(filename)
        all_docs.extend(extract_documents_from_bytes(filename, raw_bytes))

    chunks = split_documents(
        all_docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    retriever, backend_label = build_retriever(
        chunks,
        base_url=base_url,
        embedding_model=embedding_model,
        auth_headers=auth_headers,
        k=top_k,
    )
    return IndexedCorpus(
        fingerprint=compute_uploads_fingerprint(files),
        file_names=tuple(file_names),
        chunk_count=len(chunks),
        backend_label=backend_label,
        retriever=retriever,
    )


def ingest_and_persist_files(
    files: Sequence[tuple[str, bytes]],
    *,
    db_path: str | Path,
    persist_directory: str | Path,
    base_url: str,
    chat_id: str = DEFAULT_CHAT_ID,
    embedding_model: str = "",
    auth_headers: Mapping[str, str] | None = None,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    top_k: int = 4,
) -> tuple[IndexedCorpus | None, int]:
    """Persist new uploads for ``chat_id`` to SQLite (and Chroma) and return the corpus."""
    store = SQLiteChunkStore(db_path)
    newly_added_count = 0
    new_chunks_for_chroma: list[Document] = []
    new_ids_for_chroma: list[str] = []

    for filename, raw_bytes in files:
        file_fp = compute_file_fingerprint(filename, raw_bytes)
        if store.has_fingerprint(file_fp, chat_id=chat_id):
            continue

        extracted_docs = extract_documents_from_bytes(filename, raw_bytes)
        doc_chunks = split_documents(
            extracted_docs,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        store.save_document(file_fp, filename, doc_chunks, chat_id=chat_id)
        newly_added_count += 1
        for idx, chunk in enumerate(doc_chunks, start=1):
            new_chunks_for_chroma.append(chunk)
            new_ids_for_chroma.append(f"{chat_id}:{file_fp}:{idx}")

    stored_docs = store.list_documents(chat_id=chat_id)
    if not stored_docs:
        return None, 0

    all_chunks = store.load_all_chunks(chat_id=chat_id)
    retriever, backend_label = build_retriever(
        all_chunks,
        base_url=base_url,
        embedding_model=embedding_model,
        auth_headers=auth_headers,
        k=top_k,
        persist_directory=persist_directory,
        collection_name=collection_name_for_chat(chat_id),
        new_chunks=new_chunks_for_chroma,
        new_chunk_ids=new_ids_for_chroma,
    )
    corpus = IndexedCorpus(
        fingerprint=store.corpus_fingerprint(chat_id=chat_id),
        file_names=tuple(doc.filename for doc in stored_docs),
        chunk_count=len(all_chunks),
        backend_label=backend_label,
        retriever=retriever,
        chat_id=chat_id,
    )
    return corpus, newly_added_count


def load_persisted_corpus(
    *,
    db_path: str | Path,
    persist_directory: str | Path,
    base_url: str,
    chat_id: str = DEFAULT_CHAT_ID,
    include_archived: bool = False,
    embedding_model: str = "",
    auth_headers: Mapping[str, str] | None = None,
    top_k: int = 4,
) -> IndexedCorpus | None:
    """Reload a previously persisted RAG corpus for ``chat_id`` from disk."""
    store = SQLiteChunkStore(db_path)
    stored_docs = store.list_documents(
        chat_id=chat_id, include_archived=include_archived
    )
    if not stored_docs:
        return None

    all_chunks = store.load_all_chunks(
        chat_id=chat_id, include_archived=include_archived
    )
    if not all_chunks:
        return None

    retriever, backend_label = build_retriever(
        all_chunks,
        base_url=base_url,
        embedding_model=embedding_model,
        auth_headers=auth_headers,
        k=top_k,
        persist_directory=persist_directory,
        collection_name=collection_name_for_chat(chat_id),
    )
    return IndexedCorpus(
        fingerprint=store.corpus_fingerprint(
            chat_id=chat_id, include_archived=include_archived
        ),
        file_names=tuple(doc.filename for doc in stored_docs),
        chunk_count=len(all_chunks),
        backend_label=backend_label,
        retriever=retriever,
        chat_id=chat_id,
    )


def list_chat_documents(
    *,
    db_path: str | Path,
    chat_id: str,
    include_archived: bool = False,
) -> list[StoredDocument]:
    """List persisted RAG document metadata for ``chat_id``."""
    return SQLiteChunkStore(db_path).list_documents(
        chat_id=chat_id, include_archived=include_archived
    )


def count_documents_by_chat(
    *,
    db_path: str | Path,
    include_archived: bool = False,
) -> dict[str, int]:
    """Return persisted document counts keyed by ``chat_id``."""
    return SQLiteChunkStore(db_path).count_documents_by_chat(
        include_archived=include_archived
    )


def archive_chat_corpus(*, db_path: str | Path, chat_id: str) -> int:
    """Archive all RAG documents attached to ``chat_id``."""
    return SQLiteChunkStore(db_path).archive_documents(chat_id)


def unarchive_chat_corpus(*, db_path: str | Path, chat_id: str) -> int:
    """Restore archived RAG documents attached to ``chat_id``."""
    return SQLiteChunkStore(db_path).unarchive_documents(chat_id)


def clear_persisted_corpus(
    *,
    db_path: str | Path,
    persist_directory: str | Path,
    chat_id: str | None = None,
) -> None:
    """Clear persisted RAG documents from SQLite and Chroma storage."""
    SQLiteChunkStore(db_path).clear(chat_id=chat_id)
    persist_path = Path(persist_directory)
    if not persist_path.exists():
        return

    if chat_id is None:
        shutil.rmtree(persist_path, ignore_errors=True)
        return

    try:
        client = chromadb.PersistentClient(path=str(persist_path))
        target = collection_name_for_chat(chat_id)
        existing_names = {col.name for col in client.list_collections()}
        if target in existing_names:
            client.delete_collection(name=target)
    except Exception:  # noqa: BLE001
        pass


def format_context(documents: Sequence[Document]) -> str:
    """Format retrieved documents into numbered context passages for the prompt."""
    blocks: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        location = f"{source}, page {page}" if page is not None else str(source)
        blocks.append(f"[{idx}] ({location})\n{doc.page_content}")
    return "\n\n".join(blocks)
