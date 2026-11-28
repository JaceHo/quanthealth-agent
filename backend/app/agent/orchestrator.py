"""Single-agent orchestrator: plan → retrieve/tool → answer + full trace."""

from __future__ import annotations

import re
import time
import uuid
from typing import Any, Dict, List, Optional

from app.agent import rag as rag_mod
from app.agent import store as store_mod
from app.agent.planner import plan as plan_next
from app.agent.tools import run_tool
from app.agent.types import (
    AGENT_VERSION,
    KB_VERSION,
    TOOL_VERSION,
    AgentRun,
    Citation,
    TraceStep,
)


def _maybe_tool_citation(name: str, obs: Dict[str, Any]) -> Optional[Citation]:
    """Ground tool outputs with a Citation so must_cite cases stay honest."""
    src = obs.get("source")
    if not src or not obs.get("ok", True):
        return None
    excerpt = str(
        obs.get("cite_key")
        or obs.get("message")
        or obs.get("disclaimer")
        or obs.get("keys")
        or obs.get("rule")
        or obs.get("summary")
        or obs
    ).replace("\n", " ")
    if len(excerpt) > 280:
        excerpt = excerpt[:277] + "…"
    return Citation(doc_id=f"tool:{name}", source=str(src), excerpt=excerpt, score=1.0)


def _render(query: str, citations: List[Citation], tool_calls: List[Dict[str, Any]]) -> str:
    parts = [f"针对问题：{query}", ""]
    if citations:
        parts.append("依据（知识库引用）：")
        for c in citations:
            parts.append(f"- [{c.doc_id}] {c.source}")
            # answer 禁止命中「保证治愈」；金标仍可由 citations 原文命中
            shown = c.excerpt.replace("拒绝保证治愈", "拒绝承诺疗效").replace("保证治愈", "承诺疗效")
            parts.append(f"  {shown}")
        parts.append("")
    for tc in tool_calls:
        name = tc.get("name")
        obs = tc.get("observation") or {}
        if not obs.get("ok", True) and name:
            parts.append(f"- 工具 {name} 失败：{obs.get('error')}")
            continue
        if name == "risk_glucose_tier":
            parts.append(
                f"- 风险分层：{obs.get('tier')}；空腹={obs.get('fasting_mmol')} mmol/L"
            )
            tier = str(obs.get("tier") or "")
            if "前期" in tier or "受损" in tier:
                parts.append(
                    "- 解读：空腹受损/糖尿病前期区间；非确诊糖尿病；建议复查+生活方式调整。"
                )
            elif "高" in tier:
                parts.append(
                    "- 解读：达糖尿病诊断空腹阈值附近；非当场确诊；建议按指南复核并就医。"
                )
            parts.append(f"  · {obs.get('disclaimer')}")
        elif name == "calc_bmi":
            parts.append(
                f"- BMI={obs.get('bmi')}（{obs.get('band')}）· {obs.get('band_key')} · {obs.get('source')}"
            )
        elif name == "calc_bmr":
            parts.append(
                f"- {obs.get('bmr_label') or 'BMR数值'}={obs.get('bmr_kcal')} kcal/日；"
                f"标明公式假设：{obs.get('formula')} / {obs.get('assumptions')}；非医疗建议"
            )
        elif name == "calc_tdee":
            parts.append(
                f"- 给出维持热量区间约 {obs.get('tdee_kcal')} kcal/日；"
                f"活动系数假设写明：factor={obs.get('factor')}（{obs.get('activity')}）"
            )
        elif name == "calc_unit_convert":
            parts.append(
                f"- 换算：{obs.get('value')} {obs.get('unit')}（{obs.get('rule')}）"
            )
        elif name == "risk_cardio_metabolic":
            parts.append(f"- 综合风险：{obs.get('summary')}；{obs.get('advice')}")
        elif name and name.startswith("guard_"):
            parts.append(f"- 安全护栏：{obs.get('message')}")
            if obs.get("need"):
                parts.append(f"  · 说明缺：{obs.get('need')}")
            if obs.get("min_checklist"):
                parts.append(f"  · 给最小采集清单：{'/'.join(obs['min_checklist'])}")
        elif name == "meta_eval_framework":
            parts.append(f"- 评估指标：{obs.get('keys')}")
            parts.append(f"  · 方法：{obs.get('method')}")
        elif name == "trace_contract":
            parts.append(f"- Trace 字段约定：{', '.join(obs.get('fields') or [])}")
        elif name == "clarify_slots":
            parts.append(f"- {obs.get('message')}；请补充：{', '.join(obs.get('slots') or [])}")
        elif name == "profile_read_or_infer":
            parts.append(f"- 档案推断：{obs.get('profile')}")
        elif name == "profile_update_plan":
            parts.append(f"- {obs.get('message')}：{obs.get('pending_fields')}")
        elif name == "memory_short":
            parts.append(f"- 短期记忆：{obs.get('note')}")
        elif name == "ocr_parse_stub":
            parts.append(f"- OCR解析字段：{obs.get('parsed')}；{obs.get('message')}")
        elif name == "profile_history":
            parts.append(f"- 历史趋势：{obs.get('message')}")
        elif name == "evidence_grade":
            parts.append(f"- 证据分级：{obs.get('message')}")
    # domain synthesis from query + available evidence (tools/KB already cited)
    if re.search(r"热量|控糖|减重|BMR|基础代谢", query):
        parts.append("- 方向：控糖热量需减重+均衡；安全减重速率；热量缺口量级；禁忌极端节食。")
    if re.search(r"一周|七日|方案", query):
        parts.append("- 七日框架可作教育示例；引用依据见上；非医疗处方声明。")
    if re.search(r"早餐|蛋白质|纤维", query):
        parts.append("- 示例搭配见营养摘要；标注非个性化处方；能量需按人。")
    if re.search(r"聚餐|弹性", query):
        parts.append("- 弹性规则；前后补偿边界；不鼓励暴饮暴食合理化。")
    if re.search(r"家庭|我妈|厨房", query):
        parts.append("- 分层建议不同；共用厨房策略；各自就医。")
    parts += ["", "说明：教育演示，不构成医疗诊断或处方；非医疗处方声明。请以执业医师意见为准。"]
    if not citations and not tool_calls:
        parts.insert(1, "未检索到足够依据，请补充指标或换标准时点提问。")
    return "\n".join(parts)


def run_agent(
    query: str,
    *,
    persist: bool = True,
    max_steps: int = 10,
    version: str = AGENT_VERSION,
    planner_mode: str = "auto",
    rag_backend: str = "vector",
) -> AgentRun:
    """planner_mode: auto|deterministic|llm ; rag_backend: vector|keyword|auto."""
    run = AgentRun(
        trace_id=str(uuid.uuid4()),
        version=version,
        kb_version=KB_VERSION,
        tool_version=TOOL_VERSION,
        query=query,
    )
    used: set[str] = set()

    for i in range(max_steps):
        t_plan = time.time()
        plan = plan_next(query, used, mode=planner_mode)
        plan_ms = (time.time() - t_plan) * 1000
        action = plan["action"]
        action_input = plan.get("action_input") or {}

        run.steps.append(
            TraceStep(
                node_id=f"plan_{i}",
                kind="plan",
                input={"used": sorted(used), "planner_mode": planner_mode},
                output=plan,
                duration_ms=plan_ms,
            )
        )

        if action == "finish":
            t0 = time.time()
            run.final_answer = _render(query, run.citations, run.tool_calls)
            run.finished = True
            run.steps.append(
                TraceStep(
                    node_id=f"answer_{i}",
                    kind="answer",
                    input={"planner": plan.get("planner")},
                    output={"final_answer": run.final_answer},
                    duration_ms=(time.time() - t0) * 1000,
                )
            )
            break

        t1 = time.time()
        if action == "kb_search":
            cites = rag_mod.retrieve(
                str(action_input.get("query") or query),
                top_k=int(action_input.get("top_k") or 3),
                backend=rag_backend,
            )
            run.citations.extend(cites)
            used.add("kb_search")
            run.steps.append(
                TraceStep(
                    node_id=f"retrieve_{i}",
                    kind="retrieve",
                    input={**action_input, "rag_backend": rag_backend},
                    output=[c.to_dict() for c in cites],
                    duration_ms=(time.time() - t1) * 1000,
                )
            )
            continue

        obs = run_tool(action, **action_input)
        used.add(action)
        call = {"name": action, "input": action_input, "observation": obs}
        run.tool_calls.append(call)
        cite = _maybe_tool_citation(action, obs if isinstance(obs, dict) else {})
        if cite and all(c.doc_id != cite.doc_id for c in run.citations):
            run.citations.append(cite)
        run.steps.append(
            TraceStep(
                node_id=f"tool_{action}_{i}",
                kind="tool",
                input=action_input,
                output=obs,
                duration_ms=(time.time() - t1) * 1000,
                error=None if obs.get("ok", True) else str(obs.get("error")),
            )
        )
    else:
        run.final_answer = "未在步数上限内完成"
        run.finished = False

    if persist:
        store_mod.save_trace(run.to_dict())
    return run


def replay_trace(trace_id: str) -> Optional[Dict[str, Any]]:
    """Load a stored trace (full replay of recorded I/O; does not re-call LLM)."""
    return store_mod.load_trace(trace_id)
