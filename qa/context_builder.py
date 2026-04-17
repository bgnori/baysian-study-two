from __future__ import annotations

from pathlib import Path
from typing import Any

from .storage import ensure_storage, read_json


def _read_text(path: Path, max_chars: int = 3000) -> str:
    text = path.read_text(encoding="utf-8")
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[truncated]"


def _search_docs(root: Path, query: str, top_k: int = 3) -> list[dict[str, str]]:
    docs_dir = root / "docs"
    if not docs_dir.exists():
        return []

    q_tokens = [t for t in query.lower().split() if t]
    results: list[tuple[int, Path]] = []

    for md in docs_dir.glob("*.md"):
        content = md.read_text(encoding="utf-8").lower()
        score = sum(1 for t in q_tokens if t in content)
        if score > 0:
            results.append((score, md))

    results.sort(key=lambda x: x[0], reverse=True)
    selected = results[:top_k]

    return [
        {
            "path": str(p.relative_to(root)),
            "excerpt": _read_text(p),
        }
        for _, p in selected
    ]


def latest_execution(root: Path) -> dict[str, Any] | None:
    paths = ensure_storage(root)
    files = sorted(paths.executions.glob("exec-*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        return None
    return read_json(files[-1])


def build_context(root: Path, query: str, diff_context: dict[str, Any]) -> dict[str, Any]:
    exec_payload = latest_execution(root)
    docs_hits = _search_docs(root, query)

    context: dict[str, Any] = {
        "query": query,
        "docs": docs_hits,
        "execution": exec_payload,
        "code_changes": diff_context,
    }
    return context
