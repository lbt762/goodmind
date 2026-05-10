# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

GoodMind — 基于 LangGraph 的通用多模型研究管线。meta-planner 动态规划研究视角，标签系统自动匹配最佳模型，生成 schema 校验的结构化研究报告。

## Running

```bash
source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
python main.py                  # Full pipeline
python main.py --resume [RUN_ID] --from <node>  # Resume from a previous run
python configure.py             # Interactive research topic setup
python ingest.py --seed         # Seed RAG knowledge base
```

Resume nodes: `report_depth_gate` `memory` `deep_analysis` `draft` `self_refine` `verify` `chain_check` `reviews` `finalize` `coverage_audit` `markdown`.

Requires `.env` with at least `OPENAI_API_KEY` + `OPENAI_BASE_URL` and one search adapter key.

## Architecture

```
START → meta_planner (LLM decides N perspectives + M review angles)
      → [Send ×N] generate_query (independent checkpoint per perspective)
      → search (shared) → url_verify
      → [Send ×N] write_report (ReAct agent with tools, independent checkpoint)
      → depth_gate ─┬→ augment loop
                    └→ memory → deep_analysis (ReAct agent) → draft → self_refine
      → verify (ReAct agent) → chain_check
      → [Send ×M] run_review (independent checkpoint per angle)
      → review_sync → finalize → coverage_audit → markdown → END
```

### Key Design Decisions

- **RunnableConfig injection**: all nodes `(state, config: RunnableConfig)`. Graph built once, reused.
- **CLI-only runtime**: FastAPI/WebSocket entrypoints were removed; use `main.py` and workspace tools.
- **Stage registry**: ordinary stages are registered in Python and wrapped by shared workspace runners.
- **Tag-based model routing**: `providers.json` + `ProviderRegistry.match(needs)`. GPT fallback.
- **Send fan-out**: query/report/review use LangGraph Send API for per-instance checkpoint + retry.
- **ReAct agents**: write_report, verify, deep_analysis use `create_react_agent` with shared tools.
- **Programmatic finalizer**: draft parsed by code into JSON sections. LLM only generates short metadata.
- **Prompt consolidation**: all templates in `prompts.yaml` with `{var}` placeholders.

## Provider System

`providers.json` defines models with 8-dimensional capability scores (0-100):
- `reasoning` — deep reasoning, logic chains, contradiction detection
- `structured_output` — JSON schema compliance, format stability
- `speed` — response speed, throughput
- `long_context` — long text processing capability
- `creativity` — synthesis innovation, perspective diversity
- `cost_efficiency` — price/performance ratio
- `realtime` — real-time information access
- `grounding` — factual accuracy, citation quality

**Model matching**: Each stage declares requirements as `{capability: weight}`. `ProviderRegistry.match()` computes weighted scores and selects the best available model. Meta-planner can specify different requirements per perspective for automatic model assignment.

**Extends inheritance**: Models can inherit config via `"extends": "parent_model"` to avoid repeating `api_key_env`, `base_url_env`, etc.

**Reliability tracking**: `src/experience.py` records success/failure per provider. Consecutive failures temporarily reduce reliability weight in matching.

## Configuration Files

- `providers.json` — model definitions + capability scores + stage requirements
- `project.yaml` — research domain config (topic, constraints, query_guidance)
- `prompts.yaml` — all prompt templates (infrastructure, domain-agnostic)
- `.env` — API keys and model overrides

Switch research domains via `project.yaml` without touching `prompts.yaml`.

## Development Commands

```bash
# Multi-project workspace management
python workspace.py list              # List all projects
python workspace.py switch <name>     # Switch active project
python workspace.py create <name>     # Create new project

# RAG knowledge base
python ingest.py --seed               # Auto-seed from project.yaml
python ingest.py --search "keywords"  # Search and ingest
python ingest.py --text "content"     # Manual text ingest
python ingest.py --file notes.md      # Ingest file
python ingest.py --dir ./papers/      # Ingest directory
python ingest.py --query "test" --top-k 5  # Test retrieval
python ingest.py --stats              # Show statistics

# Debugging
python scripts/view_model_logs.py     # View model selection logs
```

Run logs are stored in `runs/run-<timestamp>/` (or `projects/<name>/runs/` for multi-project setups).

## Known Constraints

- **Windows GBK**: use `[OK]` not Unicode symbols in console output
- **Thinking models**: wrap JSON in ```json fences — handled by `extract_json_from_response`
- **Third-party proxies**: `_CLEAN_HEADERS` overrides `X-Stainless-*` headers
- **Claude proxy auth**: Bearer token via `default_headers`, not SDK's native `x-api-key`

## Quality Priorities

**Accuracy → Evidence quality → Depth → Coverage → Speed** (speed is always last).

## Prompt Writing Rules

1. **Context, not symptoms** — explain mechanism and desired behavior, not run history
2. **Generic terminology** — don't hardcode section names; use "each output section"
3. **Behavior, not metrics** — "cite unique evidence per section" not "Jaccard > 0.3"
4. **Achievable constraints** — rules the LLM can follow, not metrics it can't compute
