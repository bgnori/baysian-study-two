from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .context_builder import build_context
from .diff_logger import get_diff_context
from .knowledge_base import list_all_sources, lookup
from .llm_adapter import ask_ollama, ask_openai


@dataclass
class QAResponse:
    answer: str
    sources: list[str]


class QAOrchestrator:
    def __init__(self, root: Path) -> None:
        self.root = root

    def ask(
        self,
        query: str,
        backend: Literal["kb", "openai", "ollama"] = "kb",
        model: str = "gpt-4o-mini",
    ) -> QAResponse:
        diff_ctx = get_diff_context(self.root)
        ctx = build_context(self.root, query=query, diff_context=diff_ctx)
        kb_hits = lookup(query)

        lines: list[str] = []
        sources: list[str] = []
        llm_fallback = False

        if backend == "openai":
            try:
                llm_answer = ask_openai(query=query, context=ctx, model=model)
                lines.append("OpenAI回答:")
                lines.append(llm_answer)
            except Exception as exc:
                lines.append("OpenAIバックエンドを利用できなかったため、KB回答へフォールバックしました。")
                lines.append(f"理由: {exc}")
                llm_fallback = True

        if backend == "ollama":
            try:
                llm_answer = ask_ollama(query=query, context=ctx, model=model)
                lines.append("Ollama回答:")
                lines.append(llm_answer)
            except Exception as exc:
                lines.append("Ollamaバックエンドを利用できなかったため、KB回答へフォールバックしました。")
                lines.append(f"理由: {exc}")
                llm_fallback = True

        if kb_hits and (backend == "kb" or llm_fallback):
            lines.append("知識ベースに基づく回答:")
            for hit in kb_hits:
                lines.append(f"- {hit.answer}")
            for src in list_all_sources(kb_hits):
                if src not in sources:
                    sources.append(src)

        execution = ctx.get("execution")
        if execution:
            lines.append("\n直近の実行コンテクスト:")
            lines.append(
                f"- script={execution.get('script')} return_code={execution.get('return_code')}"
            )
            stdout = (execution.get("stdout") or "").strip()
            if stdout:
                short = stdout if len(stdout) < 600 else stdout[:600] + "..."
                lines.append("- stdout要約:")
                lines.append(short)
            exec_path = execution.get("path")
            if exec_path and exec_path not in sources:
                sources.append(exec_path)

        docs_hits = ctx.get("docs", [])
        if docs_hits:
            lines.append("\n関連ドキュメント:")
            for hit in docs_hits:
                lines.append(f"- {hit['path']}")
                if hit["path"] not in sources:
                    sources.append(hit["path"])

        changes = ctx.get("code_changes", {})
        changed_files = changes.get("changed_files") or []
        # qa/、.devcontainer/ などのインフラ系ファイルはコンテクストから除外する
        _EXCLUDE_PREFIXES = ("qa/", ".devcontainer/", "tests/", "pytest.ini", "README.md")
        study_changes = [p for p in changed_files if not p.startswith(_EXCLUDE_PREFIXES)]
        if study_changes:
            lines.append("\n未コミット変更:")
            for p in study_changes[:8]:
                lines.append(f"- {p}")
                if p not in sources:
                    sources.append(p)

        if not lines:
            lines.append(
                "十分な根拠が見つかりませんでした。まず python qa_cli.py run run_demo.py を実行し、"
                "その後に質問してください。"
            )

        return QAResponse(answer="\n".join(lines), sources=sources)
