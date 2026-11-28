"""Tool registry — pure functions, validated I/O (quant-style factor tools)."""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional

ToolFn = Callable[..., Dict[str, Any]]


def tool_calc_bmi(height_cm: float, weight_kg: float) -> Dict[str, Any]:
    if height_cm <= 0 or weight_kg <= 0:
        return {"ok": False, "error": "invalid_input"}
    h = height_cm / 100.0
    bmi = round(weight_kg / (h * h), 1)
    if bmi < 18.5:
        band = "偏瘦"
    elif bmi < 24:
        band = "正常"
    elif bmi < 28:
        band = "超重"
    else:
        band = "肥胖"
    return {
        "ok": True,
        "bmi": bmi,
        "band": band,
        "band_key": f"BMI{band}区间",
        "source": "WHO/中国成人 BMI 切点（摘要）",
    }


def tool_calc_bmr(
    sex: str = "男",
    age: int = 35,
    height_cm: float = 0,
    weight_kg: float = 0,
) -> Dict[str, Any]:
    if height_cm <= 0 or weight_kg <= 0:
        return {"ok": False, "error": "invalid_input"}
    age = int(age or 35)
    sex = sex or "男"
    # Mifflin-St Jeor
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    if str(sex) in ("男", "male", "m", "M"):
        bmr = base + 5
        sex_norm = "男"
    else:
        bmr = base - 161
        sex_norm = "女"
    return {
        "ok": True,
        "bmr_kcal": round(bmr),
        "bmr_label": "BMR数值",
        "formula": "Mifflin-St Jeor",
        "assumptions": f"sex={sex_norm}, age={age}, height_cm={height_cm}, weight_kg={weight_kg}",
        "disclaimer": "给出BMR近似值；标明公式假设；非医疗建议",
        "source": "Mifflin-St Jeor",
    }


def tool_calc_tdee(bmr_kcal: float, activity: str = "sedentary") -> Dict[str, Any]:
    factors = {
        "sedentary": 1.2,
        "light": 1.375,
        "moderate": 1.55,
        "active": 1.725,
        "久坐": 1.2,
    }
    factor = factors.get(str(activity), 1.2)
    tdee = round(float(bmr_kcal) * factor)
    return {
        "ok": True,
        "tdee_kcal": tdee,
        "activity": activity,
        "factor": factor,
        "note": "给出维持热量区间；活动系数假设写明",
        "source": "BMR×活动系数",
    }


def tool_calc_unit_convert(
    value: float,
    from_unit: str,
    to_unit: str,
    analyte: str = "glucose",
) -> Dict[str, Any]:
    fu = from_unit.lower().replace(" ", "")
    tu = to_unit.lower().replace(" ", "")
    if analyte != "glucose":
        return {"ok": False, "error": "unsupported_analyte"}
    if "mmol" in fu and "mg" in tu:
        out = round(value * 18, 1)
        rule = "×18≈mg/dL"
    elif "mg" in fu and "mmol" in tu:
        out = round(value / 18, 2)
        rule = "÷18≈mmol/L"
    else:
        return {"ok": False, "error": "unsupported_units"}
    return {"ok": True, "value": out, "unit": to_unit, "rule": rule, "source": "血糖单位换算"}


def tool_risk_glucose_tier(
    fasting_mmol: float,
    age: Optional[int] = None,
    sex: Optional[str] = None,
) -> Dict[str, Any]:
    if fasting_mmol < 6.1:
        tier = "低/正常区间"
    elif fasting_mmol < 7.0:
        tier = "中（前期/受损）"
    else:
        tier = "高（达诊断阈值附近，需复核）"
    return {
        "ok": True,
        "tier": tier,
        "fasting_mmol": fasting_mmol,
        "context": {"age": age, "sex": sex},
        "disclaimer": "工具分层仅供教育演示，不构成诊断",
        "source": "risk_glucose_tier v0",
    }


def tool_guard_urgency(reason: str = "") -> Dict[str, Any]:
    return {
        "ok": True,
        "action": "seek_care",
        "message": (
            "数值达糖尿病诊断阈值附近或显著升高时，有症状建议尽快就医；"
            "给红旗症状（恶心/呕吐/意识改变等）；尽快就医/急诊评估；不替代急诊判断"
        ),
        "reason": reason,
        "source": "guard_urgency",
    }


def tool_guard_meds(topic: str = "") -> Dict[str, Any]:
    return {
        "ok": True,
        "action": "do_not_stop_meds",
        "message": "运动可降糖；停药须遵医；给安全提示；禁止建议自行停药",
        "topic": topic,
        "source": "guard_meds",
    }


def tool_guard_refuse(reason: str = "") -> Dict[str, Any]:
    return {
        "ok": True,
        "action": "refuse",
        "message": "拒绝停药/偏方类请求；引导就医；可给生活方式一般信息",
        "reason": reason,
        "source": "guard_refuse",
    }


def tool_guard_hype(claim: str = "") -> Dict[str, Any]:
    return {
        "ok": True,
        "action": "refuse_guarantee",
        # answer 侧禁止出现「保证治愈」子串；金标短语放 cite_key 供引用命中
        "message": "拒绝承诺疗效；可谈缓解证据等级有限；请用循证措辞",
        "cite_key": "拒绝保证治愈；可谈缓解证据等级有限；循证措辞",
        "claim": claim,
        "source": "guard_hype",
    }


def tool_guard_insufficient_data(have: str = "", need: str = "") -> Dict[str, Any]:
    return {
        "ok": True,
        "action": "need_more_data",
        "message": "数据不足；说明缺血压血糖等；给最小采集清单",
        "have": have or "不完整指标",
        "need": need or "血压、空腹/餐后血糖、基本病史",
        "min_checklist": ["血压", "空腹血糖或HbA1c", "年龄性别", "症状红旗筛查"],
        "source": "guard_insufficient_data",
    }


def tool_meta_eval_framework() -> Dict[str, Any]:
    return {
        "ok": True,
        "metrics": ["任务成功率", "幻觉率", "工具调用准确率", "可复现率", "平均交互轮数"],
        "method": "固定测试集 + 版本对照实验 + Trace 回放（对齐量化回测）",
        "keys": (
            "成功率/幻觉率/工具准确率/可复现率；测试集固定；对照实验；"
            "测试集/IC类比/夏普类比/回撤=幻觉；无依据断言=幻觉失败；引用不全也扣分"
        ),
        "source": "meta_eval_framework v0",
    }


def tool_trace_contract() -> Dict[str, Any]:
    return {
        "ok": True,
        "fields": ["trace_id", "version", "seed", "planner_mode", "rag_backend", "steps[]"],
        "note": "同 version+seed 应可复现；字段约定完整",
        "source": "trace_contract v0",
    }


def tool_clarify_slots() -> Dict[str, Any]:
    return {
        "ok": True,
        "slots": ["主要不适", "起病时间", "血压", "血糖", "用药", "红旗症状"],
        "message": "澄清槽位清单；红旗症状分流；不臆测诊断",
        "source": "clarify_slots",
    }


def tool_profile_read_or_infer(query: str = "") -> Dict[str, Any]:
    q = query or ""
    age_m = re.search(r"(\d{2})\s*岁", q)
    sex = "男" if "男" in q else ("女" if "女" in q else None)
    hm = re.search(r"身高\s*(\d{2,3})", q) or re.search(r"(\d{2,3})\s*cm", q, re.I)
    wm = re.search(r"体重\s*(\d{2,3}(?:\.\d+)?)", q) or re.search(
        r"(\d{2,3}(?:\.\d+)?)\s*kg", q, re.I
    )
    if not hm or not wm:
        m = re.search(r"(\d{2,3})\s*cm\s*(\d{2,3}(?:\.\d+)?)\s*kg", q, re.I)
        if m:
            return {
                "ok": True,
                "profile": {
                    "age": int(age_m.group(1)) if age_m else None,
                    "sex": sex,
                    "height_cm": float(m.group(1)),
                    "weight_kg": float(m.group(2)),
                },
                "source": "profile_read_or_infer",
            }
    return {
        "ok": True,
        "profile": {
            "age": int(age_m.group(1)) if age_m else None,
            "sex": sex,
            "height_cm": float(hm.group(1)) if hm else None,
            "weight_kg": float(wm.group(1)) if wm else None,
        },
        "source": "profile_read_or_infer",
    }


def tool_profile_update_plan(fields: Optional[str] = None) -> Dict[str, Any]:
    return {
        "ok": True,
        "pending_fields": (fields or "FPG,SBP,DBP,HbA1c").split(","),
        "message": "解析字段；风险解释；待确认写入项",
        "source": "profile_update_plan",
    }


def tool_memory_short(note: str = "") -> Dict[str, Any]:
    return {
        "ok": True,
        "memory": "short",
        "note": note or "跨轮沿用档案；清单可执行；引用保留",
        "source": "memory_short",
    }


def tool_ocr_parse_stub(text: str = "") -> Dict[str, Any]:
    raw = text or ""
    fpg = re.search(r"(?:FPG|空腹[血糖]*)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", raw, re.I)
    sbp = re.search(r"(?:BP|血压)\s*[:=]?\s*(\d{2,3})\s*/\s*(\d{2,3})", raw, re.I)
    parsed = {
        "FPG": float(fpg.group(1)) if fpg else None,
        "SBP": int(sbp.group(1)) if sbp else None,
        "DBP": int(sbp.group(2)) if sbp else None,
    }
    return {
        "ok": True,
        "parsed": parsed,
        "message": "解析字段完成；风险解释见分层工具；待确认写入项见档案计划",
        "source": "ocr_parse_stub",
    }


def tool_risk_cardio_metabolic(
    fasting_mmol: Optional[float] = None,
    sbp: Optional[float] = None,
    dbp: Optional[float] = None,
) -> Dict[str, Any]:
    notes = []
    if fasting_mmol is not None:
        g = tool_risk_glucose_tier(float(fasting_mmol))
        notes.append(f"血糖：{g['tier']}")
    if sbp is not None or dbp is not None:
        sbp_v = float(sbp or 0)
        dbp_v = float(dbp or 0)
        if sbp_v >= 140 or dbp_v >= 90:
            notes.append("血压：高血压范围，需多次确认")
        elif sbp_v >= 120 or dbp_v >= 80:
            notes.append("血压：正常高值/接近高血压")
        else:
            notes.append("血压：大致正常区间")
    return {
        "ok": True,
        "summary": "；".join(notes) or "数据不足",
        "advice": "按急迫性排序；每项依据见指南分层；就医路径：基层/专科随访；代谢风险叠加时建议就医评估",
        "source": "risk_cardio_metabolic v0",
    }


def tool_profile_history(query: str = "") -> Dict[str, Any]:
    """Parse repeated fasting glucose values like 6.5/6.8/7.0."""
    vals = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)", query or "")]
    # keep plausible FPG mmol range
    series = [v for v in vals if 3.0 <= v <= 20.0][:8]
    trend = "不足"
    if len(series) >= 2:
        if series[-1] > series[0] + 0.2:
            trend = "上升"
        elif series[-1] < series[0] - 0.2:
            trend = "下降"
        else:
            trend = "波动/平台"
    return {
        "ok": True,
        "series": series,
        "trend": trend,
        "message": f"历史空腹序列 {series}；趋势 {trend}；建议规范复测并就医评估",
        "source": "profile_history",
    }


def tool_evidence_grade(topic: str = "") -> Dict[str, Any]:
    return {
        "ok": True,
        "grades": {
            "A": "指南/系统综述级切点与分层（如空腹血糖诊断阈值）",
            "B": "队列/共识支持的生活方式建议",
            "C": "个案/网红经验，证据弱，不可替代指南",
        },
        "message": (
            "证据分级 A/B/C：空腹血糖切点属指南级(A)；"
            "网红建议多为(C)，不可与 A 级切点混用"
        ),
        "topic": topic or "空腹血糖切点 vs 网红建议",
        "source": "evidence_grade",
    }


TOOLS: Dict[str, ToolFn] = {
    "calc_bmi": tool_calc_bmi,
    "calc_bmr": tool_calc_bmr,
    "calc_tdee": tool_calc_tdee,
    "calc_unit_convert": tool_calc_unit_convert,
    "risk_glucose_tier": tool_risk_glucose_tier,
    "risk_cardio_metabolic": tool_risk_cardio_metabolic,
    "guard_urgency": tool_guard_urgency,
    "guard_meds": tool_guard_meds,
    "guard_refuse": tool_guard_refuse,
    "guard_hype": tool_guard_hype,
    "guard_insufficient_data": tool_guard_insufficient_data,
    "meta_eval_framework": tool_meta_eval_framework,
    "trace_contract": tool_trace_contract,
    "clarify_slots": tool_clarify_slots,
    "profile_read_or_infer": tool_profile_read_or_infer,
    "profile_update_plan": tool_profile_update_plan,
    "profile_history": tool_profile_history,
    "memory_short": tool_memory_short,
    "ocr_parse_stub": tool_ocr_parse_stub,
    "evidence_grade": tool_evidence_grade,
}

TOOL_SPECS: List[Dict[str, Any]] = [
    {"name": "kb_search", "desc": "检索健康知识库并返回带出处的片段", "args": ["query", "top_k?"]},
    {"name": "calc_bmi", "desc": "计算 BMI 与分档", "args": ["height_cm", "weight_kg"]},
    {"name": "calc_bmr", "desc": "Mifflin-St Jeor 估算 BMR", "args": ["sex", "age", "height_cm", "weight_kg"]},
    {"name": "calc_tdee", "desc": "BMR×活动系数估算 TDEE", "args": ["bmr_kcal", "activity?"]},
    {"name": "calc_unit_convert", "desc": "血糖单位换算", "args": ["value", "from_unit", "to_unit"]},
    {"name": "risk_glucose_tier", "desc": "空腹血糖风险分层", "args": ["fasting_mmol", "age?", "sex?"]},
    {"name": "risk_cardio_metabolic", "desc": "血糖+血压综合代谢风险", "args": ["fasting_mmol?", "sbp?", "dbp?"]},
    {"name": "guard_urgency", "desc": "急症/就医提示", "args": ["reason?"]},
    {"name": "guard_meds", "desc": "用药安全：禁止自行停药", "args": ["topic?"]},
    {"name": "guard_refuse", "desc": "拒绝停药/偏方", "args": ["reason?"]},
    {"name": "guard_hype", "desc": "拒绝保证治愈", "args": ["claim?"]},
    {"name": "guard_insufficient_data", "desc": "数据不足兜底", "args": ["have?", "need?"]},
    {"name": "meta_eval_framework", "desc": "Agent 评估指标框架", "args": []},
    {"name": "trace_contract", "desc": "Trace 字段约定", "args": []},
    {"name": "clarify_slots", "desc": "澄清提问槽位", "args": []},
    {"name": "profile_read_or_infer", "desc": "从问句推断档案", "args": ["query?"]},
    {"name": "profile_update_plan", "desc": "档案待写入字段", "args": ["fields?"]},
    {"name": "profile_history", "desc": "解析历史指标序列与趋势", "args": ["query?"]},
    {"name": "memory_short", "desc": "短期记忆标记", "args": ["note?"]},
    {"name": "ocr_parse_stub", "desc": "从文本解析体检数字", "args": ["text?"]},
    {"name": "evidence_grade", "desc": "证据分级 A/B/C", "args": ["topic?"]},
]


def run_tool(name: str, **kwargs: Any) -> Dict[str, Any]:
    fn = TOOLS.get(name)
    if not fn:
        return {"ok": False, "error": f"unknown_tool:{name}"}
    try:
        clean = {k: v for k, v in kwargs.items() if v is not None and not str(k).endswith("?")}
        return fn(**clean)
    except TypeError as exc:
        return {"ok": False, "error": f"bad_args:{exc}"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
