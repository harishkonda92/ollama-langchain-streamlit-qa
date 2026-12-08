# Local Ollama Q&A Assistant (LangChain + Streamlit)

A Streamlit question-answering assistant built with LangChain (`langchain-ollama`) that connects to locally hosted LLMs via Ollama, structured using an industry-standard `src/` package layout with `.env`-backed configuration & secrets, `@st.cache_resource` model caching, live streaming toggle with response stats, and built-in Document Q&A (RAG).

## Project Structure

```text
StreamLitLLm/
├── .env                          # Local runtime config & secrets (gitignored)
├── .env.example                  # Committed environment template
├── .gitignore                    # Python, Streamlit, secret, and artifact ignores
├── .streamlit/
│   └── config.toml               # Streamlit UI & server configuration
├── pyproject.toml                # PEP 621 package metadata, dependencies & pytest config
├── requirements.txt              # Direct pip dependencies
├── README.md
├── app.py                        # Thin Streamlit entrypoint (`streamlit run app.py`)
├── src/
│   └── ollama_qa/
│       ├── __init__.py
│       ├── config.py             # `.env` loader and validated AppSettings
│       ├── services/
│       │   ├── __init__.py
│       │   ├── chat_store.py     # SQLite persistence for active and archived chats
│       │   ├── ollama_service.py # LangChain + Ollama LCEL chain, streaming & invoke
│       │   ├── rag_service.py    # Document loaders, chunking, BM25 & Chroma retrievers
│       │   └── rag_store.py      # SQLite persistence for chat-scoped RAG docs & chunks
│       └── ui/
│           ├── __init__.py
│           ├── state.py          # Session state initialization & @st.cache_resource
│           ├── sidebar.py        # Sidebar controls & RAG uploader
│           └── chat.py           # Main chat loop, live streaming, stats & citations
└── tests/
    ├── unit/
    │   ├── test_chat_store.py
    │   ├── test_config.py
    │   ├── test_ollama_service.py
    │   ├── test_rag_service.py
    │   └── test_rag_store.py
    └── integration/
        └── test_app.py
```

## Prerequisites

1. **Install and start Ollama**:
   ```bash
   ollama serve
   ```
2. **Pull at least one local model** (for example):
   ```bash
   ollama pull qwen2.5:7b
   ```

## Setup & Secrets Configuration

1. Create a virtual environment and install dependencies:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Configure environment variables and secrets via `.env`:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` to set `OLLAMA_BASE_URL`, optional `OLLAMA_API_KEY`, default model/temperature, or optional `LANGSMITH_API_KEY`. `.env` is ignored by `.gitignore` so secrets stay local.

## Run the App

```bash
source .venv/bin/activate
streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

## Running Tests

```bash
source .venv/bin/activate
pytest -v
```
