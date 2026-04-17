from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class StoragePaths:
    root: Path

    @property
    def qa_logs(self) -> Path:
        return self.root / "qa_logs"

    @property
    def executions(self) -> Path:
        return self.qa_logs / "executions"

    @property
    def sessions(self) -> Path:
        return self.qa_logs / "sessions"


def ensure_storage(root: Path) -> StoragePaths:
    paths = StoragePaths(root=root)
    paths.executions.mkdir(parents=True, exist_ok=True)
    paths.sessions.mkdir(parents=True, exist_ok=True)
    return paths


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex[:10]}"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
