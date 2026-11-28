# SOTA 对标 · QuantHealth Health Agent + Golden Eval（2026-11-27）

> 网上检索快照（非 exhaustive）。用于公开仓 README「我们站在哪」一节。  
> **未对外 push** — 等 OPEN **#2271** 绿灯。

## 对标地图

| 项目 | 类型 | 强项 | 与我们差集 |
|---|---|---|---|
| [OpenJudge](https://github.com/agentscope-ai/OpenJudge) / PawBench | 通用 Agent 评测框架 | Final/Step/Trajectory grader；model×harness 共评 | 框架/榜；**无健康垂直运行时** |
| [MedEval](https://github.com/Mohit-Bapatla/medeval) | 医疗 RAG **评测套件** | 引用/拒答/失败分类/可复现报告 | 偏 harness；**不是可演示的产品 Agent** |
| [rag-hallu-bench](https://github.com/mauroforlin/rag-hallu-bench) | 医疗幻觉检测器对比 | 5k+ 行、AUROC | 评 checker，不交付 Agent |
| [MedCite](https://github.com/Supercomputing-System-AI-Lab/MedCite) | 引用质量工具 | citation P/R | 单点工具 |
| [clinical_rag_agent](https://github.com/cstebs/clinical_rag_agent) | 临床 RAG Agent + 金标对照 | LangGraph 环、groundedness A/B | 框架重；对照是研究实验 |
| [Biomedical-RAG-Agent](https://github.com/Lawson-Darrow/Biomedical-RAG-Agent) | 生医 RAG + faith eval | PubMed、frontier vs open | 文献问答，非个人健康指标 Agent |

## 我们的定位（一句话）

**可运行的健康垂直 Agent（工具+RAG+拒答）+ 固定 50 黄金集 + Trace 回放 + 量化式基线报告**——评测口径对齐 OpenJudge（Final/Step/安全），实现不绑 AgentScope；差异不是「更大的榜」，是「能演示、能量化、可写进简历链接」。

## 本地已有证据（发布子集应带上）

| 资产 | 路径 | 数字 |
|---|---|---|
| Agent 内核 | `backend/app/agent/` | orchestrator / tools / rag / planner |
| 黄金集 | `backend/data/agent_eval/health-agent-cases-v0.jsonl`（或 `data/agent_eval/`） | 50 条 S/M/C |
| 基线报告 | `reports/agent-baseline-20261114.md` | task_success / citation / tool_ok **全 1.0** |
| Demo | `frontend/agent-demo/` + `POST /agent/ask` | 本机可走 |

## 推荐发布形态（OPEN #2271 · 建议 a）

新建 **`JaceHo/quanthealth-agent`**（MIT 或 Apache-2.0），**只抽**：

```
quanthealth-agent/
  README.md          # 架构图 + SOTA 表 + 复现命令 + 免责声明
  agent/             # 编排+工具+RAG（脱敏）
  eval/              # cases + runner + baseline 样例 JSON/MD
  demo/              # 最小 API 或静态说明
  NOTICE             # 非医疗建议 / 教育演示
```

**禁止进公开仓**：支付密钥、用户 DB、支付宝/微信商户配置、本机 `data/*.db` 用户内容、未 scrub 的 `.env`。

## 复现命令（公开 README 应写死）

```bash
# 从发布仓根目录（路径以抽样子集为准）
python -m pytest backend/tests/test_agent_kernel.py -q
python -c "from app.agent.eval_runner import run_baseline; run_baseline()"  # 或仓库文档中的等价入口
```

## 简历链接句（绿灯后贴）

> QuantHealth health Agent — golden-set eval (n=50, task_success/citation/tool_ok=1.0) + replayable Trace: https://github.com/JaceHo/quanthealth-agent
