"""Trace persistence — JSON files under data/agent_traces (replay source)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from app.config import BACKEND_ROOT

TRACE_DIR = BACKEND_ROOT / "data" / "agent_traces"


def save_trace(payload: Dict[str, Any], trace_dir: Optional[Path] = None) -> Path:
    directory = trace_dir or TRACE_DIR
    directory.mkdir(parents=True, exist_ok=True)
    trace_id = payload.get("trace_id") or "unknown"
    path = directory / f"{trace_id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_trace(trace_id: str, trace_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    directory = trace_dir or TRACE_DIR
    path = directory / f"{trace_id}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
