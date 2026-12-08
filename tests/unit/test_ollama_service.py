"""Unit tests for ollama_qa.services.ollama_service."""

from __future__ import annotations

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from ollama_qa import config
from ollama_qa.services import ollama_service


def test_normalize_base_url() -> None:
    assert config.normalize_base_url(None) == "http://localhost:11434"
    assert config.normalize_base_url("   ") == "http://localhost:11434"
    assert (
        config.normalize_base_url(" http://127.0.0.1:11434/// ")
        == "http://127.0.0.1:11434"
    )


def test_fetch_installed_models_success_and_auth_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_get(
        url: str, timeout: float, headers: dict[str, str] | None = None
    ) -> httpx.Response:
        assert url == "http://localhost:11434/api/tags"
        assert timeout == 3.0
        assert headers == {"Authorization": "Bearer secret-key"}
        request = httpx.Request("GET", url)
        return httpx.Response(
            200,
            request=request,
            json={
                "models": [
                    {"name": "qwen2.5:7b"},
                    {"name": "llama3.2:latest"},
                    {"name": "qwen2.5:7b"},
                    {"model": "mistral:7b"},
                ]
            },
        )

    monkeypatch.setattr(ollama_service.httpx, "get", fake_get)

    models, error = ollama_service.fetch_installed_models(
        auth_headers={"Authorization": "Bearer secret-key"}
    )
    assert error is None
    assert models == ["qwen2.5:7b", "llama3.2:latest", "mistral:7b"]


def test_fetch_installed_models_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_get(
        url: str, timeout: float, headers: dict[str, str] | None = None
    ) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=httpx.Request("GET", url))

    monkeypatch.setattr(ollama_service.httpx, "get", fake_get)

    models, error = ollama_service.fetch_installed_models("http://localhost:11434/")
    assert models == []
    assert error is not None
    assert "Could not connect to Ollama at http://localhost:11434" in error


def test_fetch_installed_models_unexpected_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_get(
        url: str, timeout: float, headers: dict[str, str] | None = None
    ) -> httpx.Response:
        return httpx.Response(200, request=httpx.Request("GET", url), json={"bad": 1})

    monkeypatch.setattr(ollama_service.httpx, "get", fake_get)

    models, error = ollama_service.fetch_installed_models()
    assert models == []
    assert error is not None
    assert "Unexpected response format" in error


def test_convert_chat_history() -> None:
    history = ollama_service.convert_chat_history(
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": ""},
            {"role": "system", "content": "ignored"},
        ]
    )
    assert history == [
        HumanMessage(content="Hi"),
        AIMessage(content="Hello!"),
    ]


def test_build_chat_model_validation_and_config() -> None:
    with pytest.raises(ValueError, match="Model name must not be empty"):
        ollama_service.build_chat_model("   ")

    llm = ollama_service.build_chat_model(
        model=" qwen2.5:7b ",
        temperature=0.35,
        base_url="http://localhost:11434/",
        auth_headers={"Authorization": "Bearer abc"},
    )
    assert llm.model == "qwen2.5:7b"
    assert llm.temperature == 0.35
    assert llm.base_url == "http://localhost:11434"
    assert llm.client_kwargs == {"headers": {"Authorization": "Bearer abc"}}


def test_stream_answer_with_context_and_braces() -> None:
    fake_llm = FakeListChatModel(responses=["LangChain connects LLMs cleanly."])
    chunks = list(
        ollama_service.stream_answer(
            "What is LangChain?",
            model="qwen2.5:7b",
            temperature=0.2,
            history=[
                {"role": "user", "content": "Previous question"},
                {"role": "assistant", "content": "Previous answer"},
            ],
            system_prompt="Return concise answers; JSON examples like {key: value} are fine.",
            context='[1] (doc.json)\n{"framework": "LangChain"}',
            llm=fake_llm,
        )
    )
    assert "".join(chunks) == "LangChain connects LLMs cleanly."


def test_invoke_answer_non_streaming() -> None:
    fake_llm = FakeListChatModel(responses=["Complete non-streamed answer."])
    answer = ollama_service.invoke_answer(
        "Explain caching.",
        model="qwen2.5:7b",
        llm=fake_llm,
    )
    assert answer == "Complete non-streamed answer."


def test_stream_answer_rejects_empty_question() -> None:
    fake_llm = FakeListChatModel(responses=["unused"])
    with pytest.raises(ValueError, match="Question must not be empty"):
        list(ollama_service.stream_answer("   ", model="qwen2.5:7b", llm=fake_llm))
