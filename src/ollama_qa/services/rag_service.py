"""Document loading, chunking, and LangChain retrieval helpers for RAG."""

from __future__ import annotations

import hashlib
import io
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import Field
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".pdf"}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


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
) -> tuple[BaseRetriever, str]:
    """Build a retriever using Ollama embeddings if configured, or Local BM25."""
    cleaned_embed_model = embedding_model.strip()
    if cleaned_embed_model:
        client_kwargs = {"headers": dict(auth_headers)} if auth_headers else {}
        try:
            embeddings = OllamaEmbeddings(
                model=cleaned_embed_model,
                base_url=base_url,
                client_kwargs=client_kwargs,
            )
            vector_store = InMemoryVectorStore.from_documents(
                list(chunks),
                embedding=embeddings,
            )
            return (
                vector_store.as_retriever(search_kwargs={"k": k}),
                f"Ollama embeddings ({cleaned_embed_model})",
            )
        except Exception as exc:  # noqa: BLE001
            return (
                LocalBM25Retriever(documents=list(chunks), k=k),
                f"Local BM25 (Ollama embeddings unavailable: {exc})",
            )

    return LocalBM25Retriever(documents=list(chunks), k=k), "Local BM25"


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
    """Parse, chunk, and index uploaded files into a ready-to-query corpus."""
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


def format_context(documents: Sequence[Document]) -> str:
    """Format retrieved documents into numbered context passages for the prompt."""
    blocks: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        location = f"{source}, page {page}" if page is not None else str(source)
        blocks.append(f"[{idx}] ({location})\n{doc.page_content}")
    return "\n\n".join(blocks)
