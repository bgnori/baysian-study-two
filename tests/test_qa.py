from __future__ import annotations

from pathlib import Path
import os

from qa.context_builder import build_context
from qa.diff_logger import get_diff_context
from qa.execution_logger import run_script_and_capture
from qa.orchestrator import QAOrchestrator


ROOT = Path(__file__).resolve().parents[1]


def test_execution_logger_creates_json_log() -> None:
    payload = run_script_and_capture(ROOT, "run_demo.py")
    assert payload["execution_id"].startswith("exec-")
    assert payload["script"] == "run_demo.py"
    assert "path" in payload


def test_context_builder_has_docs_or_execution() -> None:
    diff_ctx = get_diff_context(ROOT)
    context = build_context(ROOT, "Beta 分布の理由", diff_ctx)
    assert "docs" in context
    assert "code_changes" in context


def test_orchestrator_returns_sources() -> None:
    qa = QAOrchestrator(ROOT)
    resp = qa.ask("Beta 分布を使う理由は？")
    assert isinstance(resp.answer, str)
    assert len(resp.answer) > 0
    assert isinstance(resp.sources, list)
    assert len(resp.sources) > 0


def test_openai_backend_falls_back_without_api_key() -> None:
    old = os.environ.pop("OPENAI_API_KEY", None)
    try:
        qa = QAOrchestrator(ROOT)
        resp = qa.ask("Beta 分布を使う理由は？", backend="openai")
        assert "フォールバック" in resp.answer
        assert len(resp.sources) > 0
    finally:
        if old is not None:
            os.environ["OPENAI_API_KEY"] = old


def test_ollama_backend_falls_back_without_server() -> None:
    old = os.environ.get("OLLAMA_BASE_URL")
    os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:65535"
    try:
        qa = QAOrchestrator(ROOT)
        resp = qa.ask("Beta 分布を使う理由は？", backend="ollama", model="llama3.2:3b")
        assert "フォールバック" in resp.answer
        assert len(resp.sources) > 0
    finally:
        if old is None:
            os.environ.pop("OLLAMA_BASE_URL", None)
        else:
            os.environ["OLLAMA_BASE_URL"] = old
