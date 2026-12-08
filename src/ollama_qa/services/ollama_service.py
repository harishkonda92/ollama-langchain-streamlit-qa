"""LangChain + Ollama backend utilities for the Streamlit Q&A assistant."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama

from ollama_qa.config import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_REQUEST_TIMEOUT,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEMPERATURE,
    normalize_base_url,
)


def fetch_installed_models(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
    auth_headers: Mapping[str, str] | None = None,
) -> tuple[list[str], str | None]:
    """Query the local Ollama `/api/tags` endpoint for installed models.

    Returns a tuple of ``(model_names, error_message)``. When Ollama is
    reachable, ``error_message`` is ``None``; otherwise ``model_names`` is empty
    and ``error_message`` describes the connection issue.
    """
    url = normalize_base_url(base_url)
    headers = dict(auth_headers) if auth_headers else None
    try:
        response = httpx.get(f"{url}/api/tags", timeout=timeout, headers=headers)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return [], f"Could not connect to Ollama at {url}: {exc}"

    raw_models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(raw_models, list):
        return [], f"Unexpected response format from Ollama at {url}."

    names: list[str] = []
    seen: set[str] = set()
    for item in raw_models:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("model")
        if isinstance(name, str) and name.strip() and name not in seen:
            seen.add(name)
            names.append(name)

    return names, None


def convert_chat_history(
    messages: Sequence[Mapping[str, Any]],
) -> list[BaseMessage]:
    """Convert Streamlit chat message dicts into LangChain message objects."""
    history: list[BaseMessage] = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content", "")
        if not isinstance(content, str) or not content:
            continue
        if role == "user":
            history.append(HumanMessage(content=content))
        elif role == "assistant":
            history.append(AIMessage(content=content))
    return history


def build_chat_model(
    model: str,
    temperature: float = DEFAULT_TEMPERATURE,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    auth_headers: Mapping[str, str] | None = None,
) -> ChatOllama:
    """Create a configured LangChain ``ChatOllama`` instance."""
    model_name = model.strip()
    if not model_name:
        raise ValueError("Model name must not be empty.")

    client_kwargs = {"headers": dict(auth_headers)} if auth_headers else {}
    return ChatOllama(
        model=model_name,
        temperature=temperature,
        base_url=normalize_base_url(base_url),
        client_kwargs=client_kwargs,
    )


def build_qa_chain(
    llm: BaseChatModel | None = None,
    *,
    model: str = "",
    temperature: float = DEFAULT_TEMPERATURE,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    auth_headers: Mapping[str, str] | None = None,
) -> Runnable[dict[str, Any], str]:
    """Build an LCEL question-answering chain supporting optional RAG context."""
    chat_model = llm or build_chat_model(
        model=model,
        temperature=temperature,
        base_url=base_url,
        auth_headers=auth_headers,
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "{system_prompt}{context_block}"),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}"),
        ]
    )
    return prompt | chat_model | StrOutputParser()


def _prepare_chain_inputs(
    question: str,
    *,
    history: Sequence[Mapping[str, Any]] = (),
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    context: str = "",
) -> dict[str, Any]:
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must not be empty.")

    effective_system_prompt = system_prompt.strip() or DEFAULT_SYSTEM_PROMPT
    cleaned_context = context.strip()
    context_block = (
        "\n\nUse the following retrieved document excerpts when relevant to answer "
        "the user's question. Cite the source passage numbers (e.g., [1]) when used, "
        "and clearly say if the documents do not contain the answer.\n\n"
        f"{cleaned_context}"
        if cleaned_context
        else ""
    )

    return {
        "system_prompt": effective_system_prompt,
        "context_block": context_block,
        "history": convert_chat_history(history),
        "question": cleaned_question,
    }


def stream_answer(
    question: str,
    *,
    model: str,
    temperature: float = DEFAULT_TEMPERATURE,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    history: Sequence[Mapping[str, Any]] = (),
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    context: str = "",
    auth_headers: Mapping[str, str] | None = None,
    llm: BaseChatModel | None = None,
) -> Iterator[str]:
    """Stream answer chunks from the LangChain + Ollama Q&A chain."""
    inputs = _prepare_chain_inputs(
        question,
        history=history,
        system_prompt=system_prompt,
        context=context,
    )
    chain = build_qa_chain(
        llm=llm,
        model=model,
        temperature=temperature,
        base_url=base_url,
        auth_headers=auth_headers,
    )

    for chunk in chain.stream(inputs):
        if chunk:
            yield chunk


def invoke_answer(
    question: str,
    *,
    model: str,
    temperature: float = DEFAULT_TEMPERATURE,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    history: Sequence[Mapping[str, Any]] = (),
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    context: str = "",
    auth_headers: Mapping[str, str] | None = None,
    llm: BaseChatModel | None = None,
) -> str:
    """Return a complete non-streamed answer from the LangChain + Ollama Q&A chain."""
    inputs = _prepare_chain_inputs(
        question,
        history=history,
        system_prompt=system_prompt,
        context=context,
    )
    chain = build_qa_chain(
        llm=llm,
        model=model,
        temperature=temperature,
        base_url=base_url,
        auth_headers=auth_headers,
    )
    return chain.invoke(inputs)


def _heuristic_chat_title(
    messages: Sequence[Mapping[str, Any]],
    doc_names: Sequence[str] = (),
    max_length: int = 55,
) -> str | None:
    """Derive a clean fallback title from conversation messages or RAG filenames."""
    user_texts = [
        str(msg.get("content", "")).strip()
        for msg in messages
        if msg.get("role") == "user" and str(msg.get("content", "")).strip()
    ]
    if user_texts:
        raw = " ".join(user_texts[0].split())
        lower = raw.lower()
        for prefix in (
            "can you please ",
            "could you please ",
            "please ",
            "can you ",
            "could you ",
            "tell me about ",
            "explain ",
            "what is ",
            "what are ",
            "how do i ",
            "how to ",
        ):
            if lower.startswith(prefix) and len(raw) > len(prefix) + 3:
                raw = raw[len(prefix) :].strip()
                break
        cleaned = raw.rstrip("?.! ")
        if cleaned:
            titled = cleaned[0].upper() + cleaned[1:]
            if len(titled) <= max_length:
                return titled
            return f"{titled[: max_length - 3].rstrip()}..."

    if doc_names:
        joined = ", ".join(doc_names[:2])
        suffix = f" +{len(doc_names) - 2}" if len(doc_names) > 2 else ""
        candidate = f"Docs: {joined}{suffix}"
        return candidate[:max_length]

    return None


def generate_chat_title(
    messages: Sequence[Mapping[str, Any]],
    *,
    doc_names: Sequence[str] = (),
    model: str = "",
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    auth_headers: Mapping[str, str] | None = None,
    llm: BaseChatModel | None = None,
    max_length: int = 55,
) -> str | None:
    """Generate a concise, meaningful 3-6 word title for a conversation."""
    if not messages and not doc_names:
        return None

    excerpt_lines: list[str] = []
    for msg in messages[:6]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = " ".join(str(msg.get("content", "")).split())
        if content:
            excerpt_lines.append(f"{role}: {content[:240]}")

    if doc_names:
        excerpt_lines.append(f"Uploaded documents: {', '.join(doc_names[:5])}")

    if not excerpt_lines:
        return None

    if llm is not None or model.strip():
        try:
            chat_model = llm or ChatOllama(
                model=model.strip(),
                temperature=0.2,
                num_predict=24,
                base_url=normalize_base_url(base_url),
                client_kwargs={"headers": dict(auth_headers)} if auth_headers else {},
            )
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Create a concise, meaningful 3 to 6 word title for the "
                        "conversation below. Reply with ONLY the title text—no "
                        "quotes, no bullet points, and no trailing punctuation.",
                    ),
                    ("human", "{excerpt}"),
                ]
            )
            raw_title = (prompt | chat_model | StrOutputParser()).invoke(
                {"excerpt": "\n".join(excerpt_lines)}
            )
            first_line = next(
                (line.strip() for line in raw_title.splitlines() if line.strip()),
                "",
            )
            cleaned = first_line.strip(" \"'`#*:-").rstrip(".!?")
            if cleaned:
                if len(cleaned) > max_length:
                    return f"{cleaned[: max_length - 3].rstrip()}..."
                return cleaned
        except Exception:  # noqa: BLE001
            pass

    return _heuristic_chat_title(messages, doc_names=doc_names, max_length=max_length)
