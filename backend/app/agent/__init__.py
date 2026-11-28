"""Health Agent kernel — RAG citations + tools + replayable traces.

SOTA-aligned harness (no LangGraph): explicit tools/retriever, immutable
trace steps, golden-set eval. Product surface lives in QuantHealth/TimeMetric.
"""

from __future__ import annotations

from app.agent.orchestrator import run_agent
from app.agent.types import AgentRun, AGENT_VERSION

__all__ = ["run_agent", "AgentRun", "AGENT_VERSION"]
