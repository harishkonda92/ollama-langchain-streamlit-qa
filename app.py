"""Streamlit application entrypoint for the Local Ollama Q&A Assistant."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ollama_qa.ui.chat import run_app  # noqa: E402

if __name__ == "__main__":
    run_app()
