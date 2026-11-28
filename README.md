# quanthealth-agent

**Reproducible health Agent kernel** — single-agent + multi-tool + RAG citations + replayable Trace + golden-set eval.

Extracted from [QuantHealth / TimeMetric](https://gitee.com/kimiscircle/quanthealth) for a clean public portfolio (no payments / user DB).

> **Not medical advice.** Educational demo only. Do not use for diagnosis or treatment decisions.

## Why this exists

Most Agent demos stop at “it called a tool.” This kit treats the agent like a **quant backtest**:

| Quant idea | Agent eval |
|---|---|
| Fixed sample set | 50 golden cases (`health-agent-cases-v0.jsonl`) |
| Factor IC | Tool-path accuracy |
| Strategy PnL | `task_success` |
| Max drawdown | Hallucination / uncited claims |
| Version compare | Baseline report + Trace replay |

Eval granularity aligns with **OpenJudge-style** Final / Step / Trajectory thinking — implemented locally (no AgentScope dependency).

## Baseline (frozen scorer)

From `reports/agent-baseline-20261114.md`:

- **n = 50**
- **task_success_rate = 1.0**
- **citation_ok_rate = 1.0**
- **tool_ok_rate = 1.0**

Re-run; do not relax the scorer to chase greens.

## Quick start

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
uvicorn app.main:app --reload --port 8011
```

- API: `POST http://127.0.0.1:8011/agent/ask` `{"query":"空腹血糖6.8，32岁男性，属于什么风险等级？"}`
- Demo UI: `http://127.0.0.1:8011/agent-demo/`
- Health: `GET /agent/health`

Optional LLM planner: point `TM_AI_BASE_URL` / `TM_AI_API_KEY` at a local OpenAI-compatible gateway. Default path is **deterministic** (offline-reproducible).

## Layout

```
backend/app/agent/     # orchestrator, planner, tools, RAG, eval_runner, kb/
backend/data/agent_eval/
backend/reports/       # baseline JSON/MD
frontend/agent-demo/
docs/SOTA-AGENT-EVAL-POSITIONING-2026-11-27.md
```

## SOTA positioning

See `docs/SOTA-AGENT-EVAL-POSITIONING-2026-11-27.md` (OpenJudge / MedEval / clinical RAG agents — where we sit).

## License

MIT — see `LICENSE`. Knowledge snippets in `kb/` are **summaries for demo**, not full guideline text.
