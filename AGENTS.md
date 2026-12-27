# Repository Guidelines

## Project Structure & Module Organization

This repository is a Python multi-agent research pipeline built around LangGraph. Top-level entrypoints include `main.py` for the CLI pipeline, `configure.py` for `project.yaml`, `ingest.py` for search/text/file data, and `workspace.py` for project switching.

Core package code lives in `src/`: `src/agents/` for agent stages, `src/configurator/` for runtime configuration patches, `src/nodes/` for graph nodes, `src/orchestration/` for stage registration/runners, `src/tools/` for search/RAG/evidence tools, and `src/adapters`/`src/ports` for persistence. `src/workspace/`, `src/model_selection.py`, and `src/orchestration/registry.py` are central to the self-converging workspace flow. Long-form audit/design notes live in `docs/`, and maintenance helpers live in `scripts/`.

Tests live in `tests/`. Keep script-style smoke and integration checks there instead of adding more `test_*.py` files at the repository root. Runtime data such as `data/`, `projects/`, `workspace.json`, `experience.json`, and `final_plan.md` is local/generated and normally not committed.

## Build, Test, and Development Commands

Create and populate a local environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Configure and run the pipeline:

```powershell
.\.venv\Scripts\python.exe configure.py
.\.venv\Scripts\python.exe ingest.py --seed
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe main.py --resume
```

## Coding Style & Naming Conventions

Use Python 3 style with 4-space indentation, type hints where they clarify contracts, and Pydantic models for structured data. Keep modules scoped by responsibility: agents in `src/agents/`, orchestration in `src/graph.py`, adapters in `src/adapters/`, and shared helpers in `src/utils.py`. Use `snake_case` for functions, variables, modules, and CLI options; use `PascalCase` for classes and Pydantic models.

Configuration belongs in `.env`, `providers.json`, `prompts.yaml`, or `project.yaml`. Do not hard-code API keys, model credentials, or local absolute paths.

## Testing Guidelines

Use Python 3.12 for the development checks. Install `requirements-web.txt` and `requirements-dev.txt` alongside the core dependencies. Before submitting changes, run the same offline checks as CI:

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m examples.research_agent
```

Name new lightweight tests `test_<behavior>.py` under `tests/`. Use mocks and temporary storage for offline checks. `tests/test_search.py` is excluded from the pytest suite and can be run explicitly when search adapters are configured.

## Commit & Pull Request Guidelines

Recent history uses short imperative or Conventional Commit-style subjects, for example `feat: multi-agent research pipeline with LangGraph`. Use a concise subject that states the user-visible change or maintenance action.

Pull requests should include a short description, commands run, required `.env` or provider changes, and notes about generated artifacts. Link issues when applicable.

## Security & Configuration Tips

Keep `.env` private and update `.env.example` when adding required settings. Treat `data/`, `projects/`, and `experience.json` as local runtime state. Review `providers.json` carefully because model routing, cost, reliability, and grounding depend on it.
