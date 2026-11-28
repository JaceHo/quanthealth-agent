"""HTTP surface for Health Agent kernel (ask / trace replay / smoke eval)."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.agent.eval_runner import run_eval, write_baseline_report
from app.agent.orchestrator import replay_trace, run_agent
from app.agent.tools import TOOL_SPECS
from app.agent.types import AGENT_VERSION, KB_VERSION, TOOL_VERSION
from app.contracts import ApiResponse

router = APIRouter(prefix="/agent", tags=["agent"])


class AskBody(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    persist: bool = True
    planner_mode: Literal["auto", "deterministic", "llm"] = "auto"
    rag_backend: Literal["vector", "keyword", "auto"] = "vector"


class EvalBody(BaseModel):
    limit: int = Field(10, ge=1, le=50)
    persist: bool = False
    planner_mode: Literal["auto", "deterministic", "llm"] = "deterministic"
    rag_backend: Literal["vector", "keyword", "auto"] = "vector"
    write_report: bool = False


@router.get("/health", response_model=ApiResponse)
def agent_health() -> ApiResponse:
    return ApiResponse(
        ok=True,
        data={
            "agent_version": AGENT_VERSION,
            "kb_version": KB_VERSION,
            "tool_version": TOOL_VERSION,
            "tools": TOOL_SPECS,
            "planner_modes": ["auto", "deterministic", "llm"],
            "rag_backends": ["vector", "keyword", "auto"],
        },
    )


@router.post("/ask", response_model=ApiResponse)
def agent_ask(body: AskBody) -> ApiResponse:
    run = run_agent(
        body.query,
        persist=body.persist,
        planner_mode=body.planner_mode,
        rag_backend=body.rag_backend,
    )
    return ApiResponse(ok=True, data=run.to_dict())


@router.get("/traces/{trace_id}", response_model=ApiResponse)
def agent_trace(trace_id: str) -> ApiResponse:
    payload: Optional[Dict[str, Any]] = replay_trace(trace_id)
    if not payload:
        return ApiResponse(ok=False, data=None, error="trace not found", error_code="NOT_FOUND")
    return ApiResponse(ok=True, data=payload)


@router.post("/eval/smoke", response_model=ApiResponse)
def agent_eval_smoke(body: EvalBody) -> ApiResponse:
    report = run_eval(
        limit=body.limit,
        persist=body.persist,
        planner_mode=body.planner_mode,
        rag_backend=body.rag_backend,
    )
    paths = None
    if body.write_report:
        written = write_baseline_report(report)
        paths = {k: str(v) for k, v in written.items()}
    return ApiResponse(ok=True, data={**report, "report_paths": paths})
