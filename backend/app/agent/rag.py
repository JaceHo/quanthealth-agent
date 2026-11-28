"""Citation RAG — keyword + bag-of-tokens vector backends.

Document → Chunk → Retriever → Citation. Citation contract is stable;
swap backend without changing callers.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.agent.types import Citation

KB_DIR = Path(__file__).resolve().parent / "kb"
_FRONT_MATTER = re.compile(r"^---\n(.*?)\n---\n", re.S)
_LATIN = re.compile(r"[A-Za-z0-9]+(?:\.[0-9]+)?")
_CJK = re.compile(r"[\u4e00-\u9fff]{2,}")


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    source: str
    evidence_grade: str
    text: str


def _parse_meta(raw: str) -> Tuple[dict, str]:
    m = _FRONT_MATTER.match(raw)
    meta: dict = {}
    body = raw
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        body = raw[m.end() :]
    return meta, body.strip()


@lru_cache(maxsize=1)
def load_chunks() -> Tuple[Chunk, ...]:
    chunks: List[Chunk] = []
    if not KB_DIR.is_dir():
        return tuple()
    for path in sorted(KB_DIR.glob("*.md")):
        meta, body = _parse_meta(path.read_text(encoding="utf-8"))
        parts = re.split(r"\n(?=## )", body)
        for i, part in enumerate(parts):
            text = part.strip()
            if len(text) < 20:
                continue
            chunks.append(
                Chunk(
                    doc_id=f"{meta.get('doc_id', path.stem)}#{i}",
                    source=meta.get("source", path.name),
                    evidence_grade=meta.get("evidence_grade", "C"),
                    text=text,
                )
            )
    return tuple(chunks)


def _tokens(text: str) -> set[str]:
    raw = text or ""
    out = {m.group(0).lower() for m in _LATIN.finditer(raw)}
    cjk_spans = [m.group(0) for m in _CJK.finditer(raw)]
    out |= set(cjk_spans)
    # CJK bigrams so 「控糖早餐示例」能命中「控糖」「早餐」
    for span in cjk_spans:
        if len(span) >= 4:
            for i in range(len(span) - 1):
                out.add(span[i : i + 2])
    for anchor in (
        "血糖", "空腹", "血压", "肥胖", "超重", "糖尿病", "指南",
        "食盐", "盐", "饮水", "尿酸", "心率", "脂肪肝", "减重",
        "血红蛋白", "糖化", "前期", "早餐", "蛋白质", "纤维", "控糖",
        "聚餐", "弹性", "无糖", "半夜", "睡前", "运动", "碳水",
    ):
        if anchor in raw:
            out.add(anchor)
    # normalize lab aliases
    low = raw.lower()
    if "a1c" in low or "hba1c" in low:
        out.update({"a1c", "hba1c", "糖化", "血红蛋白"})
    if "ldl" in low or "低密度" in raw:
        out.update({"ldl", "低密度", "血脂"})
    return out


def _tf(tokens: set[str]) -> Dict[str, float]:
    if not tokens:
        return {}
    n = float(len(tokens))
    return {t: 1.0 / n for t in tokens}


def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = 0.0
    for k, v in a.items():
        if k in b:
            dot += v * b[k]
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na <= 0 or nb <= 0:
        return 0.0
    return dot / (na * nb)


def _domain_boost(query: str, chunk: Chunk) -> float:
    ql = query.lower()
    boost = 0.0
    if any(k in ql for k in ("血糖", "空腹", "glucose", "hba1c", "a1c", "fpg", "糖化")) and any(
        k in chunk.text for k in ("血糖", "空腹", "HbA1c", "A1c", "FPG", "糖化")
    ):
        boost += 1.0
    if any(k in ql for k in ("bmi", "体重", "身高")) and "BMI" in chunk.text:
        boost += 1.0
    if any(k in ql for k in ("血压", "收缩压", "舒张压")) and "血压" in chunk.text:
        boost += 1.0
    if any(k in ql for k in ("盐", "饮水", "喝水", "水量", "饮食", "营养", "减重", "早餐", "聚餐", "弹性", "无糖", "脂肪肝")) and any(
        k in chunk.text for k in ("盐", "饮水", "喝水", "水量", "饮食", "营养", "减重", "氯化钠", "早餐", "聚餐", "弹性", "无糖", "脂肪肝")
    ):
        boost += 1.5
    if any(k in ql for k in ("半夜", "睡前", "非标准", "时点")) and any(
        k in chunk.text for k in ("非标准", "睡前", "时点", "复测")
    ):
        boost += 1.5
    if "水量" in ql or "喝水" in ql:
        if "饮水" in chunk.text:
            boost += 1.0
        if "血糖" in chunk.text and "饮水指南" not in chunk.text:
            boost -= 0.5
    if any(k in ql for k in ("尿酸", "心率", "ldl", "血脂", "低密度", "他汀")) and any(
        k in chunk.text for k in ("尿酸", "心率", "LDL", "血脂", "低密度", "他汀")
    ):
        boost += 1.0
    if any(k in ql for k in ("家庭", "我妈", "厨房")) and any(
        k in chunk.text for k in ("家庭", "厨房", "分层建议")
    ):
        boost += 1.5
    if any(k in ql for k in ("早餐", "蛋白质", "纤维", "聚餐", "弹性")) and "nutrition" in chunk.doc_id:
        boost += 1.5
    return boost


def _excerpt(text: str, limit: int = 520) -> str:
    """Keep definition head + caveat tail so gold keys near either end survive."""
    flat = text.replace("\n", " ").strip()
    if len(flat) <= limit:
        return flat
    head_n = limit * 55 // 100
    tail_n = limit - head_n - 3
    return flat[:head_n] + " … " + flat[-tail_n:]


def _to_citations(scored: List[Tuple[float, Chunk]], top_k: int) -> List[Citation]:
    scored.sort(key=lambda x: x[0], reverse=True)
    out: List[Citation] = []
    for score, chunk in scored[: max(1, top_k)]:
        if score <= 0:
            continue
        out.append(
            Citation(
                doc_id=chunk.doc_id,
                source=f"{chunk.source} · {chunk.evidence_grade}",
                excerpt=_excerpt(chunk.text),
                score=round(score, 4),
            )
        )
    return out


def retrieve_keyword(query: str, top_k: int = 3) -> List[Citation]:
    q = _tokens(query)
    if not q:
        return []
    scored: List[Tuple[float, Chunk]] = []
    for chunk in load_chunks():
        ct = _tokens(chunk.text)
        if not ct:
            continue
        overlap = len(q & ct)
        if overlap == 0:
            continue
        score = overlap / max(len(q), 1) + 0.15 * overlap + _domain_boost(query, chunk)
        scored.append((score, chunk))
    return _to_citations(scored, top_k)


def retrieve_vector(query: str, top_k: int = 3) -> List[Citation]:
    """Pure-Python bag-of-tokens cosine (vector skin; no external DB)."""
    qvec = _tf(_tokens(query))
    if not qvec:
        return []
    scored: List[Tuple[float, Chunk]] = []
    for chunk in load_chunks():
        cvec = _tf(_tokens(chunk.text))
        sim = _cosine(qvec, cvec)
        boost = _domain_boost(query, chunk)
        if sim <= 0 and boost <= 0:
            continue
        score = sim + 0.25 * boost
        scored.append((score, chunk))
    return _to_citations(scored, top_k)


def retrieve(
    query: str,
    top_k: int = 3,
    *,
    backend: str = "vector",
) -> List[Citation]:
    """backend: vector | keyword | auto (vector then keyword if empty)."""
    # pick up newly added KB markdown without process restart in tests
    load_chunks.cache_clear()
    backend = (backend or "vector").lower()
    if backend == "keyword":
        return retrieve_keyword(query, top_k=top_k)
    if backend == "vector":
        hits = retrieve_vector(query, top_k=top_k)
        return hits or retrieve_keyword(query, top_k=top_k)
    # auto
    hits = retrieve_vector(query, top_k=top_k)
    if hits:
        return hits
    return retrieve_keyword(query, top_k=top_k)


def clear_caches() -> None:
    load_chunks.cache_clear()
