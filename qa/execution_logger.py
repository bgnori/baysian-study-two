from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from .storage import ensure_storage, new_id, utc_now_iso, write_json


def run_script_and_capture(root: Path, script_path: str) -> dict[str, Any]:
    paths = ensure_storage(root)
    exec_id = new_id("exec")
    started_at = utc_now_iso()

    cmd = [sys.executable, script_path]
    proc = subprocess.run(
        cmd,
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )

    payload: dict[str, Any] = {
        "execution_id": exec_id,
        "script": script_path,
        "command": " ".join(cmd),
        "started_at": started_at,
        "finished_at": utc_now_iso(),
        "return_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }

    out_path = paths.executions / f"{exec_id}.json"
    write_json(out_path, payload)
    payload["path"] = str(out_path.relative_to(root))
    return payload
