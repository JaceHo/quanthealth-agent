"""Shared agent contracts — versioned, JSON-serializable, replay-friendly."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

AGENT_VERSION = "health-agent-kernel-v0.3.0"
KB_VERSION = "kb-v0.2.0"
TOOL_VERSION = "tools-v0.2.0"


@dataclass
class TraceStep:
    node_id: str
    kind: str  # plan | retrieve | tool | answer | error
    input: Any = None
    output: Any = None
    duration_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Citation:
    doc_id: str
    source: str
    excerpt: str
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentRun:
    trace_id: str
    version: str
    kb_version: str
    tool_version: str
    query: str
    steps: List[TraceStep] = field(default_factory=list)
    citations: List[Citation] = field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    final_answer: str = ""
    finished: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "version": self.version,
            "kb_version": self.kb_version,
            "tool_version": self.tool_version,
            "query": self.query,
            "steps": [s.to_dict() for s in self.steps],
            "citations": [c.to_dict() for c in self.citations],
            "tool_calls": self.tool_calls,
            "final_answer": self.final_answer,
            "finished": self.finished,
        }
