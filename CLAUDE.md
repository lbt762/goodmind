# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Multi-agent research planner that orchestrates GPT, Gemini, Claude, and Grok models via LangGraph to produce structured, schema-validated research plans. All nodes are named by **role** (not model), with model assignment configured in `src/roles.py`.

## Running

```bash
source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
python main.py
```

Requires `.env` with at least `OPENAI_API_KEY` + `OPENAI_BASE_URL` and one search adapter key (`BING_API_KEY`, `SEARCH_ENDPOINT`, or `GROK_API_KEY`). Copy `.env.example` for reference.

## Architecture

LangGraph `StateGraph` pipeline with parallel fan-out/fan-in stages:

```
START ──┬── engineering_query ──┐
        ├── product_query ──────┤  (4-way parallel)
        ├── trend_query ────────┤
        └── risk_query ─────────┤
                                search → url_verify ──┬── engineering_report ──┐
                                                      ├── product_report ─────┤  (4-way parallel)
                                                      ├── trend_report ───────┤
                                                      └── risk_report ────────┤
                                                                              report_depth_gate ─┬→ memory → deep_analysis
                                                                                                 └→ report_augment ─┘ (conditional: thin reports)
                                                                                → draft → self_refine → verify
                                                                                  ──┬── review_technical ─┐
                                                                                    └── review_product ───┤  (2-way parallel)
                                                                                                          finalize → coverage_audit → markdown → END
```

### Configuration Layers (edit order for new research topics)

| Layer | File | Purpose |
|-------|------|---------|
| API keys & model IDs | `.env` | LLM connection info |
| Role → model mapping | `src/roles.py` | Which provider runs which role |
| **All domain content + prompt templates** | `project.yaml` | Single source of truth for prompts, specs, search config |
| Output schema | `src/models.py` | Pydantic v2 `ResearchPlan` — drives what the finalizer outputs |

### Key Design Decisions

- **Prompt consolidation**: ALL prompt templates live in `project.yaml` under the `prompts:` section using `{var}` placeholders. Python agent files only load templates via `get_prompt(name)` and fill variables. Never hardcode prompt text in Python.
- **Schema drives depth**: The `ResearchPlan` fields in `models.py` directly determine what content the LLM produces. Adding a field to the schema (with `min_length` constraints) forces the LLM to generate that content. Removing a field eliminates filler.
- **Manual JSON extraction in finalizer**: The finalizer does NOT use `with_structured_output()` because thinking models wrap JSON in markdown code fences. Instead it uses raw `ainvoke()` → `_extract_text()` → `_extract_json()` (strips ```json fences and `<think>` tags) → `model_validate_json()`.
- **Provider fallback**: Unconfigured providers (no env vars) automatically fall back to GPT. Only GPT is required.
- **`_CLEAN_HEADERS`**: All `ChatOpenAI` instances override `X-Stainless-*` headers because third-party OpenAI-compatible proxies block the SDK's fingerprint headers.

### Model Roles

| Role | Default Provider | Fallback |
|------|-----------------|----------|
| Engineering Query | Claude | GPT |
| Product Query | Gemini | GPT |
| Trend Query | Grok | GPT |
| Risk Query | GPT | — |
| Engineering Report | Claude + web_search | GPT |
| Product Report | Gemini | GPT |
| Trend Report | Grok | GPT |
| Risk Report | Claude + web_search | GPT |
| Deep Analyst | Claude thinking | GPT |
| Planner | Claude | GPT |
| Technical Reviewer | Claude thinking | GPT |
| Product Reviewer | Gemini | GPT |
| Self-Refiner | GPT | — |
| Verifier | GPT | — |
| Finalizer | GPT | — |
| Markdown Writer | Gemini | fallback formatter |

## Key Files

| File | What it does |
|------|-------------|
| `project.yaml` | **All prompts** (system + user templates), role configs, spec templates, search config, fallback sources |
| `src/project.py` | YAML loader with `get_prompt(name)`, `get_role_config(role)`, `get_spec_config(spec)` |
| `src/models.py` | Pydantic v2 output schema (`ResearchPlan` + nested models) |
| `src/roles.py` | `ROLE_MAP` dict + `get_llm(providers, role)` |
| `src/graph.py` | `StateGraph` definition, `build_graph()`, node wiring, `PipelineState` TypedDict |
| `src/agents/providers.py` | `build_providers()` → `Providers(gpt, gemini, claude, claude_thinking, claude_websearch, grok)` dataclass |
| `src/agents/finalizer.py` | JSON extraction from thinking models (`_extract_text`, `_extract_json`), 2-attempt validation |
| `main.py` | Entry point with `astream(stream_mode="updates")` and `InMemorySaver` checkpointing |

## Changing the Research Topic

1. Edit `project.yaml` — topic, constraints, role system prompts, prompt templates, spec focus areas, search queries, fallback sources
2. Edit `src/models.py` — reshape `ResearchPlan` fields to match what you want in the output
3. Optionally edit `src/roles.py` — reassign providers per role
4. Run `python main.py`

No Python agent code changes needed for topic changes — all domain content flows from `project.yaml` + `models.py`.

## Known Constraints

- **Windows GBK encoding**: Use `[OK]` instead of Unicode symbols (✓) in console output
- **httpx.Timeout**: Use `httpx.Timeout(seconds)` with a single positional arg, not keyword-only
- **Thinking models**: `claude-opus-4-6-thinking` wraps JSON in ```json fences — handled by `_extract_json` in finalizer
- **`except ... as e`**: Python 3 deletes the variable after the except block exits (PEP 3110) — save to a separate variable inside the block

## Iteration Priorities

When iterating on pipeline quality, focus on these priorities **in this order**:

1. **Accuracy** — Are claims grounded in real evidence? Are citations valid? Are statistics non-fabricated?
2. **Evidence quality** — Do evidence items have real URLs, specific benchmarks, concrete metrics? Is self-referential meta-evidence eliminated?
3. **Depth** — Are empirical findings specific (benchmark + dataset + metric + value)? Are recommendations novel and non-stale? Shallow research has no value.
4. **Coverage** — Does the citation funnel preserve discovered sources? Are all report agents contributing evidence? Is evidence diverse across sections?
5. **Speed** — **LAST priority. Never optimize for speed at the expense of quality.** Research pipelines exist to produce accurate, well-grounded output. A slower run with better evidence is always preferable.

**Anti-patterns to avoid:**
- Do NOT reduce thinking budget, simplify prompts, or skip stages to save time
- Do NOT use speed metrics (duration, tokens/sec) as primary success criteria
- Do NOT treat deprecation warnings as urgent if the feature works correctly
- When analyzing run results, lead with quality metrics (self-ref ratio, evidence URLs, citation mapping, empirical depth), not timing

## Prompt Writing Rules

When writing or updating prompts in `project.yaml`:

1. **Include context, not just symptoms** — Don't say "X regressed" or "Run N had problem Y". The agent doesn't know our run history. Instead, explain WHAT mechanism was tried, WHY the problem occurs, and WHAT the desired behavior is. Example: BAD: "Run 10: arch vs timeline Jaccard=0.0" → GOOD: "When a pipeline produces multiple output sections, each section should cite a distinct set of evidence. A common failure mode is that structurally similar sections (e.g., implementation roadmap and architecture description) end up citing identical sources because they discuss related topics. The allocation must actively diversify."
2. **Use generic terminology** — Don't hardcode section names like `architecture_approaches` or `timeline` in prompts. The LLM's actual output section names may differ. Use patterns like "each output section", "any pair of sections", "structurally similar sections". If listing examples, say "e.g., roadmap vs architecture" not "timeline MUST differ from architecture_approaches".
3. **Explain the mechanism, not the metric** — Don't say "Jaccard distance must be >0.3". Instead describe the desired behavior: "each section should cite a mostly unique set of evidence IDs, with minimal overlap between any two sections."
4. **Constraints should be achievable** — Don't set targets the LLM can't verify (like computing Jaccard distances). Instead give actionable rules: "no evidence ID should appear as a primary citation in more than one section."

## RunLogger

`RunLogger` creates `runs/<run-id>/` with:
- `events.jsonl` — structured event log
- `<stage>.txt` — raw agent output per stage
- `failures/` — error snapshots
- `final_plan.json` / `final_plan.md` — validated output
