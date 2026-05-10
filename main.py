import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from src.config import (
    DEFAULT_RESEARCH_CONSTRAINTS,
    DEFAULT_RESEARCH_TOPIC,
    build_direction_context,
    get_research_direction_config,
)
from src.container import build as build_container
from src.graph import build_graph
from src.logger import RunLogger
from src.output import plan_to_markdown_fallback
from src.workspace.runtime import node_input_state
from src.workspace.state import WorkspaceState, create_initial_workspace

SEP = "=" * 60

_NODE_LABELS = {
    "controller": "Controller",
    "plan_research": "Research Planning",
    "revise_configuration": "Configuration Revision",
    "generate_queries": "Query Generation",
    "search": "Search",
    "verify_sources": "Source Verification",
    "write_reports": "Report Writing",
    "analyze": "Deep Analysis",
    "draft": "Draft",
    "verify_draft": "Draft Verification",
    "review": "Review",
    "finalize": "Finalize",
    "stop": "Stop",
    "fail": "Fail",
}


def _find_latest_run() -> str | None:
    from src.config import DEFAULT_RUN_LOG_DIR
    if not DEFAULT_RUN_LOG_DIR.exists():
        return None
    runs = sorted(
        (d.name for d in DEFAULT_RUN_LOG_DIR.iterdir()
         if d.is_dir() and d.name.startswith("run-")),
        reverse=True,
    )
    return runs[0] if runs else None


def _load_latest_snapshot(run_id: str) -> WorkspaceState | None:
    from src.config import DEFAULT_RUN_LOG_DIR
    snap_dir = DEFAULT_RUN_LOG_DIR / run_id / "snapshots"
    if not snap_dir.exists():
        return None
    snapshots = sorted(
        snap_dir.glob("*.json"),
        key=lambda path: (path.stat().st_mtime, path.name),
    )
    if not snapshots:
        return None
    return json.loads(snapshots[-1].read_text(encoding="utf-8"))


def build_initial_state(
    *,
    run_id: str,
    topic: str | None = None,
    constraints: str | None = None,
    direction: str | None = None,
) -> WorkspaceState:
    from src.project import load_project_config
    project_config = load_project_config()
    direction_cfg = get_research_direction_config(direction or os.getenv("RESEARCH_DIRECTION"))
    direction_context = build_direction_context(direction_cfg)
    return create_initial_workspace(
        run_id=run_id,
        topic=topic or DEFAULT_RESEARCH_TOPIC,
        constraints=constraints or DEFAULT_RESEARCH_CONSTRAINTS,
        direction_context=direction_context,
        project_config=project_config,
    )


def _merge_stream_update(
    state: WorkspaceState,
    update: dict[str, Any],
) -> WorkspaceState:
    merged: WorkspaceState = {**state, **update}  # type: ignore[assignment]
    for key in ("messages", "work_items", "patch_history"):
        if key in update:
            merged[key] = [  # type: ignore[literal-required]
                *(state.get(key, []) or []),
                *(update.get(key, []) or []),
            ]
    return merged


def _recursion_limit_for_workspace(state: WorkspaceState) -> int:
    """Size LangGraph's step cap from the configured workspace budgets."""
    control = state.get("control", {}) or {}
    budget = control.get("budget", {}) or {}
    max_iterations = int(control.get("max_iterations", 12) or 12)
    max_search_rounds = int(budget.get("max_search_rounds", 3) or 3)
    max_verification_batches = int(budget.get("max_verification_batches", 12) or 12)
    # Most expert actions are followed by a controller turn. Verification can
    # legitimately add many extra turns because it is batched independently.
    estimated_steps = 2 * (
        max_iterations
        + max_search_rounds
        + max_verification_batches
        + 12
    )
    return max(100, estimated_steps)


async def run_workspace(
    *,
    initial_state: WorkspaceState,
    logger: RunLogger,
) -> WorkspaceState:
    from src.agents.providers import build_providers
    from src.context import set_current_run_logger

    set_current_run_logger(logger)

    providers = build_providers()
    container = build_container("default")
    await container.workspace_store.init_run(
        logger.run_id,
        container.user_id,
        initial_state,
    )
    graph = build_graph()
    config = {
        "configurable": {
            "thread_id": logger.run_id,
            "user_id": container.user_id,
            "providers": providers,
            "logger": logger,
            "memory": container.memory,
            "experience": container.experience,
            "workspace_store": container.workspace_store,
        },
        "recursion_limit": _recursion_limit_for_workspace(initial_state),
    }

    result: WorkspaceState = dict(initial_state)  # type: ignore[assignment]
    snapshot_idx = 0
    logger.save_snapshot(snapshot_idx, "initial", result)

    async for chunk in graph.astream(initial_state, config=config, stream_mode="updates"):
        for node_name, update in chunk.items():
            if node_name.startswith("__"):
                continue
            if update:
                result = _merge_stream_update(result, update)
            label = _NODE_LABELS.get(node_name, node_name)
            print(f"  [OK] {label}")
            logger.log_event("node_complete", "ok", node=node_name)
            snapshot_idx += 1
            logger.save_snapshot(snapshot_idx, node_name, result)
            logger.save_artifacts(result.get("artifacts", {}))

    try:
        result = await container.workspace_store.get_snapshot(logger.run_id)
    except Exception:
        pass
    _save_outputs(logger, result)
    _record_experience(logger.run_id, result, container=container)
    return result


async def main() -> None:
    logger = RunLogger()
    state = build_initial_state(run_id=logger.run_id)
    print(f"\n{SEP}")
    print(f"  GoodMind Workspace Agent - {logger.run_id}")
    print(f"{SEP}\n")
    await run_workspace(initial_state=state, logger=logger)


async def resume_pipeline(run_id: str) -> None:
    state = _load_latest_snapshot(run_id)
    if state is None:
        print(f"Error: no workspace snapshot found for {run_id}")
        return
    logger = RunLogger(run_id=run_id)
    print(f"\n{SEP}")
    print(f"  Resume GoodMind Workspace - {run_id}")
    print(f"{SEP}\n")
    await run_workspace(initial_state=state, logger=logger)


def _save_outputs(logger: RunLogger, state: WorkspaceState) -> None:
    flat = node_input_state(state)
    plan = flat.get("final_plan")
    markdown = flat.get("final_markdown")
    if plan:
        logger.save_json("final_plan.json", plan)
        md = markdown or plan_to_markdown_fallback(plan)
        logger.save_text("final_plan.md", md)
        Path("final_plan.md").write_text(md, encoding="utf-8")
        source_count = len(plan.get("sources", []))
        logger.log_event("pipeline", "ok", final_source_count=source_count)
        print(f"\n{SEP}")
        print(f"  Workspace complete - {source_count} sources")
        print(f"  Output: final_plan.md, runs/{logger.run_id}/")
        print(f"{SEP}\n")
    else:
        logger.log_event("pipeline", "warning", message="completed without final_plan")
        print(f"\n{SEP}")
        print(f"  Workspace ended without final_plan")
        print(f"  Run data: runs/{logger.run_id}/")
        print(f"{SEP}\n")


def _record_experience(run_id: str, state: dict[str, Any], container=None) -> None:
    try:
        if container is None:
            container = build_container("default")
        flat = node_input_state(state)  # type: ignore[arg-type]
        exp = container.experience
        exp.record_run(
            run_id=run_id,
            perspectives=flat.get("perspectives", []),
            reports=flat.get("reports", []),
            evidence_count=len(flat.get("evidence_table", [])),
            success=bool(flat.get("final_plan")),
            error="" if flat.get("final_plan") else "no final_plan",
        )
        suggestions = exp.analyze_run(run_id)
        if suggestions:
            print(f"\n{SEP}")
            print("  Trace Analysis - Improvement Suggestions")
            print(f"{SEP}")
            for s in suggestions:
                print(f"  - {s}")
            print()
    except Exception:
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GoodMind self-converging workspace")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="__latest__",
        metavar="RUN_ID",
        help="Resume from the latest workspace snapshot",
    )
    args = parser.parse_args()

    if args.resume:
        rid = args.resume
        if rid == "__latest__":
            rid = _find_latest_run()
            if rid is None:
                parser.error("No previous runs found to resume from")
        asyncio.run(resume_pipeline(rid))
    else:
        asyncio.run(main())
