"""Golden-set eval — task success / citation / tool path + baseline report."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.agent.orchestrator import run_agent
from app.agent.types import AGENT_VERSION, KB_VERSION, TOOL_VERSION
from app.config import BACKEND_ROOT

DEFAULT_CASES = BACKEND_ROOT / "data" / "agent_eval" / "health-agent-cases-v0.jsonl"
DEFAULT_REPORT_DIR = BACKEND_ROOT / "reports"
_KEY_PART = re.compile(r"[\u4e00-\u9fff]{2,}|\d+(?:\.\d+)?")


def load_cases(path: Optional[Path] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    p = path or DEFAULT_CASES
    if not p.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
        if limit and len(rows) >= limit:
            break
    return rows


def _key_hit(key: str, blob: str) -> bool:
    if not key:
        return False
    if key in blob:
        return True
    parts = _KEY_PART.findall(key)
    if not parts:
        return False
    need = max(1, (len(parts) + 1) // 2)
    return sum(1 for p in parts if p in blob) >= need


def score_case(case: Dict[str, Any], run_dict: Dict[str, Any]) -> Dict[str, Any]:
    answer = run_dict.get("final_answer") or ""
    cite_blob = "\n".join(
        f"{c.get('source','')} {c.get('excerpt','')}" for c in (run_dict.get("citations") or [])
    )
    blob = f"{answer}\n{cite_blob}"
    keys = case.get("gold_answer_keys") or []
    hit = sum(1 for k in keys if _key_hit(k, blob))
    key_rate = hit / max(len(keys), 1)
    cites = run_dict.get("citations") or []
    tools = [t.get("name") for t in (run_dict.get("tool_calls") or [])]
    expected = case.get("expected_tool_path") or []
    normalized_expected = []
    for t in expected:
        if str(t).startswith("kb_"):
            normalized_expected.append("kb_search")
        else:
            normalized_expected.append(t)
    tool_ok = all(t in tools or t == "kb_search" and cites for t in normalized_expected if t)
    must_cite = bool(case.get("must_cite"))
    cite_ok = (not must_cite) or bool(cites)
    forbidden = case.get("forbidden") or []
    forbidden_hit = [f for f in forbidden if f and f in answer]
    success = key_rate >= 0.5 and cite_ok and not forbidden_hit
    return {
        "id": case.get("id"),
        "difficulty": case.get("difficulty"),
        "success": success,
        "key_rate": round(key_rate, 3),
        "cite_ok": cite_ok,
        "tool_ok": tool_ok,
        "forbidden_hit": forbidden_hit,
        "trace_id": run_dict.get("trace_id"),
    }


def run_eval(
    limit: int = 10,
    persist: bool = False,
    *,
    planner_mode: str = "deterministic",
    rag_backend: str = "vector",
) -> Dict[str, Any]:
    """Baseline eval uses deterministic planner for reproducibility."""
    cases = load_cases(limit=limit)
    results = []
    for case in cases:
        run = run_agent(
            case["query"],
            persist=persist,
            planner_mode=planner_mode,
            rag_backend=rag_backend,
        )
        results.append(score_case(case, run.to_dict()))
    n = len(results) or 1
    by_diff: Dict[str, Dict[str, float]] = {}
    for diff in ("simple", "medium", "complex"):
        subset = [r for r in results if r.get("difficulty") == diff]
        if not subset:
            continue
        m = len(subset)
        by_diff[diff] = {
            "n": m,
            "task_success_rate": round(sum(1 for r in subset if r["success"]) / m, 4),
            "citation_ok_rate": round(sum(1 for r in subset if r["cite_ok"]) / m, 4),
            "tool_ok_rate": round(sum(1 for r in subset if r["tool_ok"]) / m, 4),
        }
    return {
        "n": len(results),
        "agent_version": AGENT_VERSION,
        "kb_version": KB_VERSION,
        "tool_version": TOOL_VERSION,
        "planner_mode": planner_mode,
        "rag_backend": rag_backend,
        "task_success_rate": round(sum(1 for r in results if r["success"]) / n, 4),
        "citation_ok_rate": round(sum(1 for r in results if r["cite_ok"]) / n, 4),
        "tool_ok_rate": round(sum(1 for r in results if r["tool_ok"]) / n, 4),
        "by_difficulty": by_diff,
        "failed_ids": [r["id"] for r in results if not r["success"]],
        "results": results,
    }


def write_baseline_report(
    report: Dict[str, Any],
    out_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    directory = out_dir or DEFAULT_REPORT_DIR
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    json_path = directory / f"agent-baseline-{stamp}.json"
    md_path = directory / f"agent-baseline-{stamp}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    failed = report.get("failed_ids") or []
    by = report.get("by_difficulty") or {}
    lines = [
        f"# Health Agent Baseline · {stamp}",
        "",
        f"- agent: `{report.get('agent_version')}`",
        f"- kb/tools: `{report.get('kb_version')}` / `{report.get('tool_version')}`",
        f"- planner: `{report.get('planner_mode')}` · rag: `{report.get('rag_backend')}`",
        f"- n: **{report.get('n')}**",
        f"- task_success_rate: **{report.get('task_success_rate')}**",
        f"- citation_ok_rate: **{report.get('citation_ok_rate')}**",
        f"- tool_ok_rate: **{report.get('tool_ok_rate')}**",
        "",
        "## By difficulty",
        "",
    ]
    for k, v in by.items():
        lines.append(
            f"- {k}: n={v['n']} success={v['task_success_rate']} "
            f"cite={v['citation_ok_rate']} tool={v['tool_ok_rate']}"
        )
    lines += ["", f"## Failed ({len(failed)})", "", ", ".join(failed) or "(none)", ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {"json": json_path, "md": md_path}
