from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


def _run_git(root: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip()


def get_diff_context(root: Path) -> dict[str, Any]:
    names = _run_git(root, ["diff", "--name-only"])
    stat = _run_git(root, ["diff", "--stat"])

    changed_files = [line for line in names.splitlines() if line]
    summary_lines = [line for line in stat.splitlines() if line]

    return {
        "changed_files": changed_files,
        "diff_stat": summary_lines,
    }
