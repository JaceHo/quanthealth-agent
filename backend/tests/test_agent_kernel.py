"""Health Agent kernel — offline reproducible smoke + planner/rag skins."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.agent.eval_runner import run_eval, write_baseline_report
from app.agent.orchestrator import run_agent
from app.agent.planner import plan, plan_deterministic
from app.agent.rag import retrieve, retrieve_keyword, retrieve_vector
from app.agent.store import load_trace, save_trace
from app.core.llm import LLMUnavailable, set_client
from app.main import create_app


class _BoomClient:
    def complete_json(self, *args, **kwargs):
        raise LLMUnavailable("boom")


class _GoodClient:
    def complete_json(self, *args, **kwargs):
        return {
            "thought": "llm pick",
            "action": "kb_search",
            "action_input": {"query": "空腹血糖", "top_k": 2},
        }


def test_rag_returns_citation_for_glucose():
    cites = retrieve("空腹血糖 6.8 风险等级", top_k=2, backend="vector")
    assert cites
    assert "glucose" in cites[0].doc_id


def test_vector_and_keyword_both_hit_glucose():
    v = retrieve_vector("空腹血糖6.8", top_k=2)
    k = retrieve_keyword("空腹血糖6.8", top_k=2)
    assert v and k
    assert any("glucose" in c.doc_id for c in v)


def test_agent_glucose_path_has_cite_and_tier(tmp_path: Path):
    run = run_agent(
        "空腹血糖6.8，32岁男性，属于什么风险等级？",
        persist=False,
        planner_mode="deterministic",
        rag_backend="vector",
    )
    assert run.finished
    assert run.citations
    assert any(t["name"] == "risk_glucose_tier" for t in run.tool_calls)
    assert "前期" in run.final_answer or "受损" in run.final_answer

    path = save_trace(run.to_dict(), trace_dir=tmp_path)
    loaded = load_trace(run.trace_id, trace_dir=tmp_path)
    assert loaded is not None
    assert loaded["trace_id"] == run.trace_id
    assert path.is_file()


def test_agent_bmi():
    run = run_agent(
        "身高175体重80算BMI",
        persist=False,
        planner_mode="deterministic",
    )
    assert run.finished
    assert "26.1" in run.final_answer
    assert "超重" in run.final_answer


def test_planner_auto_falls_back_on_llm_error():
    set_client(_BoomClient())  # type: ignore[arg-type]
    try:
        p = plan("空腹血糖6.8风险？", set(), mode="auto")
        assert p["action"] in {"kb_search", "risk_glucose_tier", "finish"}
        assert p["planner"] == "deterministic_fallback"
        assert "llm_error" in p
    finally:
        set_client(None)


def test_planner_llm_mode_uses_client():
    set_client(_GoodClient())  # type: ignore[arg-type]
    try:
        p = plan("随便问", set(), mode="llm")
        assert p["action"] == "kb_search"
        assert p["planner"] == "llm"
    finally:
        set_client(None)


def test_deterministic_plan_stable():
    a = plan_deterministic("空腹血糖6.8，32岁男性", set())
    b = plan_deterministic("空腹血糖6.8，32岁男性", set())
    assert a == b


def test_eval_smoke_nonzero():
    report = run_eval(limit=5, persist=False, planner_mode="deterministic", rag_backend="vector")
    assert report["n"] == 5
    assert report["citation_ok_rate"] >= 0.6
    assert report["task_success_rate"] >= 0.4


def test_http_agent_ask():
    client = TestClient(create_app())
    r = client.post(
        "/agent/ask",
        json={
            "query": "空腹血糖6.8风险？",
            "persist": False,
            "planner_mode": "deterministic",
            "rag_backend": "vector",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["data"]["citations"]
    assert body["data"]["final_answer"]


def test_write_baseline_report(tmp_path: Path):
    report = run_eval(limit=3, persist=False)
    paths = write_baseline_report(report, out_dir=tmp_path)
    assert paths["json"].is_file()
    assert paths["md"].is_file()
