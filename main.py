import argparse
import asyncio
import json
import os
from pathlib import Path

# Route all HuggingFace traffic to the Chinese mirror.
# Must be set before any huggingface_hub / sentence_transformers import.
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

_NODE_LABELS = {
    "meta_planner": "Meta-Planner",
    "query_fanout": "Query Generation",
    "search": "Search",
    "url_verify": "URL Verify",
    "report_fanout": "Report Writing",
    "report_depth_gate": "Report Depth Gate",
    "report_augment": "Report Augment",
    "memory": "Memory",
    "deep_analysis": "Deep Analysis",
    "draft": "Draft Plan",
    "self_refine": "Self-Refine",
    "verify": "Verification",
    "chain_check": "Chain Check",
    "coverage_audit": "Coverage Audit",
    "review_fanout": "Reviews",
    "finalize": "Finalize",
    "markdown": "Markdown",
}

SEP = "=" * 60


# ---------------------------------------------------------------------------
# State loaders
# ---------------------------------------------------------------------------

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


def _load_resume_state(run_dir: Path) -> dict | None:
    """Load full state from a previous run for pipeline resumption."""
    if not run_dir.exists():
        return None

    state: dict = {}

    # Load all text outputs
    for txt_file in run_dir.glob("*.txt"):
        state[txt_file.stem] = txt_file.read_text(encoding="utf-8")

    # Load JSON artifacts
    _JSON_MAP = {
        "evidence_table.json": "evidence_table",
        "memory_hits.json": "memory_hits",
        "search_diagnostics.json": "search_diagnostics",
        "chain_check.json": "chain_check_result",
        "perspectives.json": "perspectives",
        "review_angles.json": "review_angles",
        "queries.json": "queries",
        "reports.json": "reports",
        "reviews.json": "reviews",
        "final_plan.json": "final_plan",
        "reasoning_chain.json": "reasoning_chain",
    }
    for filename, key in _JSON_MAP.items():
        path = run_dir / filename
        if path.exists():
            state[key] = json.loads(path.read_text(encoding="utf-8"))

    # Reconstruct sources from url_verify.json
    verify_path = run_dir / "url_verify.json"
    if verify_path.exists():
        verified = json.loads(verify_path.read_text(encoding="utf-8"))
        state["evidence_table"] = verified
        state["sources"] = [
            {"url": e.get("url", ""), "title": e.get("title", ""),
             "snippet": e.get("snippet", "")}
            for e in verified if e.get("url")
        ]

    # Reconstruct reports list from individual report txt files (v1 compat)
    if "reports" not in state:
        reports = []
        for txt_file in run_dir.glob("*_report.txt"):
            name = txt_file.stem.replace("_report", "")
            reports.append({
                "perspective": name,
                "text": txt_file.read_text(encoding="utf-8"),
            })
        if reports:
            state["reports"] = reports

    return state


# ---------------------------------------------------------------------------
# Resume pipeline
# ---------------------------------------------------------------------------

_RESUME_STAGE_ORDER = [
    "report_depth_gate",
    "memory",
    "deep_analysis",
    "draft",
    "self_refine",
    "verify",
    "chain_check",
    "reviews",
    "finalize",
    "coverage_audit",
    "markdown",
]


async def resume_pipeline(run_id: str, from_node: str = "report_depth_gate") -> None:
    """Resume pipeline from a specified node using saved state."""
    from src.agents.analyst import deep_analysis_node
    from src.agents.finalizer import finalize_node
    from src.agents.planner import draft_node
    from src.agents.providers import build_providers
    from src.agents.refiner import self_refine_node
    from src.agents.reviewer import run_review_node
    from src.agents.verifier import verify_node
    from src.config import DEFAULT_RUN_LOG_DIR
    from src.nodes.coverage_audit import coverage_audit_node
    from src.nodes.depth_gate import (
        chain_check_node,
        depth_gate_router,
        report_augment_node,
        report_depth_gate_node,
    )
    from src.nodes.memory import memory_node
    from src.output import markdown_node

    run_dir = DEFAULT_RUN_LOG_DIR / run_id
    prev = _load_resume_state(run_dir)
    if prev is None:
        print(f"Error: Run '{run_id}' not found in {DEFAULT_RUN_LOG_DIR}")
        return

    logger = RunLogger(run_id=run_id)
    logger.log_event("resume", "start", from_node=from_node)

    # Set global logger for model selection logging
    from src.context import set_current_run_logger
    set_current_run_logger(logger)

    providers = build_providers()
    container = build_container("default")
    # RunnableConfig — same structure as graph runtime config.
    # Nodes read providers/logger from config["configurable"].
    config = {"configurable": {
        "providers": providers,
        "logger": logger,
        "memory": container.memory,
        "experience": container.experience,
    }}
    direction_cfg = get_research_direction_config(os.getenv("RESEARCH_DIRECTION"))
    direction_context = build_direction_context(direction_cfg)

    state: dict = {
        "topic": DEFAULT_RESEARCH_TOPIC,
        "constraints": DEFAULT_RESEARCH_CONSTRAINTS,
        "direction_context": direction_context,
        "perspectives": prev.get("perspectives", []),
        "review_angles": prev.get("review_angles", []),
        "queries": prev.get("queries", []),
        "sources": prev.get("sources", []),
        "search_diagnostics": prev.get("search_diagnostics", []),
        "reports": prev.get("reports", []),
        "augmented_reports": [],
        "routing_signals": {},
        "memory_hits": prev.get("memory_hits", []),
        "evidence_table": prev.get("evidence_table", []),
        "deep_analysis": prev.get("deep_analysis", ""),
        "draft": prev.get("draft", ""),
        "verification_report": prev.get("verification_report", ""),
        "critique_technical": prev.get("critique_technical", ""),
        "critique_product": prev.get("critique_product", ""),
        "reviews": prev.get("reviews", []),
        "reasoning_chain": [],
        "chain_check_result": prev.get("chain_check_result", {}),
        "_draft_retries": 0,
        "_draft_feedback": "",
        "final_plan": prev.get("final_plan"),
        "final_markdown": prev.get("final_markdown", ""),
    }

    try:
        start_idx = _RESUME_STAGE_ORDER.index(from_node)
    except ValueError:
        print(f"Error: Unknown node '{from_node}'. Valid: {_RESUME_STAGE_ORDER}")
        return

    stages_to_run = set(_RESUME_STAGE_ORDER[start_idx:])
    skipped = _RESUME_STAGE_ORDER[:start_idx]

    print(f"\n{SEP}")
    print(f"  Resume Pipeline — {logger.run_id}")
    print(f"  Source run: {run_id}")
    print(f"  From: {from_node}")
    if skipped:
        print(f"  Skipping: {', '.join(skipped)}")
    print(f"  Reports: {len(state['reports'])}, Evidence: {len(state['evidence_table'])}")
    print(f"{SEP}\n")

    def _update(result: dict) -> None:
        state.update(result)
        _save_stage_output(logger, "", result)

    try:
        # All nodes use unified config — same as graph runtime
        if "report_depth_gate" in stages_to_run:
            MAX_AUGMENT_ROUNDS = 2
            for augment_round in range(MAX_AUGMENT_ROUNDS + 1):
                result = await report_depth_gate_node(state, config)
                _update(result)
                print(f"  [OK] Report Depth Gate (round {augment_round})")
                route = depth_gate_router(state)
                if route == "memory":
                    break
                result = await report_augment_node(state, config)
                _update(result)
                print(f"  [OK] Report Augment (round {augment_round})")
            else:
                print("  [WARN] Max augment rounds reached")

        if "memory" in stages_to_run:
            result = await memory_node(state, config)
            _update(result)
            print("  [OK] Memory")

        if "deep_analysis" in stages_to_run:
            result = await deep_analysis_node(state, config)
            _update(result)
            print("  [OK] Deep Analysis")

        if "draft" in stages_to_run:
            result = await draft_node(state, config)
            _update(result)
            print("  [OK] Draft Plan")

        if "self_refine" in stages_to_run:
            result = await self_refine_node(state, config)
            _update(result)
            print("  [OK] Self-Refine")

        if "verify" in stages_to_run:
            result = await verify_node(state, config)
            _update(result)
            print("  [OK] Verification")

        if "chain_check" in stages_to_run:
            result = chain_check_node(state, config)
            _update(result)
            print("  [OK] Chain Check")

        if "reviews" in stages_to_run:
            # Resume bypasses graph — call workers directly with asyncio.gather.
            # Send-based retry is only available through full graph execution.
            import asyncio
            review_angles = state.get("review_angles", [
                {"name": "Technical Review", "focus": "evidence strength", "provider": "gpt"},
                {"name": "Completeness Review", "focus": "citation quality", "provider": "gpt"},
            ])
            review_shared = {
                "topic": state["topic"],
                "draft": state.get("draft", ""),
                "verification_report": state.get("verification_report", ""),
                "evidence_table": state.get("evidence_table", []),
            }
            review_states = [
                {**review_shared, "review_angle": a} for a in review_angles
            ]
            results = await asyncio.gather(
                *[run_review_node(rs, config) for rs in review_states]
            )
            all_reviews = []
            for r in results:
                all_reviews.extend(r.get("reviews", []))
            state["reviews"] = all_reviews
            # Populate legacy critique fields for finalizer
            state["critique_technical"] = all_reviews[0]["text"] if len(all_reviews) >= 1 else ""
            state["critique_product"] = all_reviews[1]["text"] if len(all_reviews) >= 2 else ""
            _save_stage_output(logger, "reviews", {"reviews": all_reviews})
            print(f"  [OK] Reviews ({len(all_reviews)} angles)")

        if "finalize" in stages_to_run:
            result = await finalize_node(state, config)
            _update(result)
            print("  [OK] Finalize")

        if "coverage_audit" in stages_to_run:
            result = await coverage_audit_node(state, config)
            _update(result)
            print("  [OK] Coverage Audit")

        if "markdown" in stages_to_run:
            result = await markdown_node(state, config)
            _update(result)
            print("  [OK] Markdown")

        plan = state.get("final_plan")
        if plan is None:
            raise RuntimeError("Resume completed without a final plan.")
        _save_outputs(logger, plan, state.get("final_markdown"), logger.run_id)
        _record_experience(logger.run_id, state, success=True)

    except Exception as ex:
        logger.log_event("resume", "error", error=f"{type(ex).__name__}: {ex}")
        _record_experience(logger.run_id, state, success=False,
                           error=f"{type(ex).__name__}: {ex}")
        raise


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

async def main() -> None:
    logger = RunLogger()
    run_id = logger.run_id
    logger.log_event("pipeline", "start", run_id=run_id)

    # Set global logger for model selection logging
    from src.context import set_current_run_logger
    set_current_run_logger(logger)

    direction_cfg = get_research_direction_config(os.getenv("RESEARCH_DIRECTION"))
    direction_context = build_direction_context(direction_cfg)
    logger.log_event("research_direction", "ok", **direction_cfg)

    from src.agents.providers import build_providers
    from src.container import build as build_container
    providers = build_providers()
    container = build_container("default")

    graph = build_graph()
    config = {
        "configurable": {
            "thread_id": run_id,
            "providers": providers,
            "logger": logger,
            "memory": container.memory,
            "experience": container.experience,
        },
        "recursion_limit": 50,
    }

    initial_state = {
        "topic": DEFAULT_RESEARCH_TOPIC,
        "constraints": DEFAULT_RESEARCH_CONSTRAINTS,
        "direction_context": direction_context,
        # Meta-planner (populated at runtime)
        "perspectives": [],
        "review_angles": [],
        # Send workers populate via add reducer
        "queries": [],
        "reports": [],
        "reviews": [],
        # Search
        "sources": [],
        "search_diagnostics": [],
        # Pipeline
        "augmented_reports": [],
        "routing_signals": {},
        "memory_hits": [],
        "evidence_table": [],
        "deep_analysis": "",
        "draft": "",
        "verification_report": "",
        "critique_technical": "",
        "critique_product": "",
        "reasoning_chain": [],
        "chain_check_result": {},
        "_draft_retries": 0,
        "_draft_feedback": "",
        "final_plan": None,
        "final_markdown": "",
    }

    try:
        print(f"\n{SEP}")
        print(f"  Research Pipeline — {run_id}")
        print(f"{SEP}\n")

        result = dict(initial_state)
        async for chunk in graph.astream(
            initial_state, config=config, stream_mode="updates",
        ):
            for node_name, update in chunk.items():
                if node_name.startswith("__"):
                    continue
                if update:
                    result.update(update)
                label = _NODE_LABELS.get(node_name, node_name)
                print(f"  [OK] {label}")
                logger.log_event("node_complete", "ok", node=node_name)
                if update:
                    _save_stage_output(logger, node_name, update)

        plan = result.get("final_plan")
        if plan is None:
            raise RuntimeError("Pipeline completed without a final plan.")
        _save_outputs(logger, plan, result.get("final_markdown"), run_id)
        _record_experience(run_id, result, success=True, container=container)

    except Exception as ex:
        logger.log_event("pipeline", "error", error=f"{type(ex).__name__}: {ex}")
        _record_experience(run_id, result, success=False,
                           error=f"{type(ex).__name__}: {ex}",
                           container=container)
        raise


def _record_experience(
    run_id: str, state: dict, success: bool, error: str = "",
    container=None,
) -> None:
    """Record run outcome and print trace analysis suggestions."""
    try:
        if container is None:
            from src.container import build as build_container
            container = build_container("default")
        exp = container.experience
        exp.record_run(
            run_id=run_id,
            perspectives=state.get("perspectives", []),
            reports=state.get("reports", []),
            evidence_count=len(state.get("evidence_table", [])),
            success=success,
            error=error,
        )
        for r in state.get("reports", []):
            if r.get("is_thin"):
                exp.record_thin_report(
                    perspective=r.get("perspective", ""),
                    provider=next(
                        (p.get("provider", "gpt")
                         for p in state.get("perspectives", [])
                         if p.get("name") == r.get("perspective")),
                        "gpt",
                    ),
                    evidence_count=len(state.get("evidence_table", [])),
                )
        # Trace analysis: compare against historical runs
        suggestions = exp.analyze_run(run_id)
        if suggestions:
            print(f"\n{SEP}")
            print("  Trace Analysis — Improvement Suggestions")
            print(f"{SEP}")
            for s in suggestions:
                print(f"  - {s}")
            print()
    except Exception:
        pass  # experience recording is best-effort, never block pipeline


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

_TEXT_KEYS = {
    "deep_analysis", "draft", "verification_report",
    "critique_technical", "critique_product", "final_markdown",
}


def _save_stage_output(
    logger: RunLogger, node_name: str, update: dict,
) -> None:
    """Save node outputs for debugging and resume support."""
    for key, value in update.items():
        if key in _TEXT_KEYS and isinstance(value, str) and value:
            logger.save_text(f"{key}.txt", value)
        elif key == "final_plan" and isinstance(value, dict):
            logger.save_json("final_plan.json", value)
        elif key == "perspectives" and isinstance(value, list):
            logger.save_json("perspectives.json", value)
        elif key == "review_angles" and isinstance(value, list):
            logger.save_json("review_angles.json", value)
        elif key == "queries" and isinstance(value, list):
            logger.save_json("queries.json", value)
        elif key == "reports" and isinstance(value, list):
            # Save both JSON (for resume) and individual txt (for reading)
            logger.save_json("reports.json", value)
            for r in value:
                if isinstance(r, dict) and r.get("text"):
                    name = r.get("perspective", "report").replace(" ", "_")
                    logger.save_text(f"report_{name}.txt", r["text"])
        elif key == "reviews" and isinstance(value, list):
            logger.save_json("reviews.json", value)
            for r in value:
                if isinstance(r, dict) and r.get("text"):
                    name = r.get("angle", "review").replace(" ", "_")
                    logger.save_text(f"review_{name}.txt", r["text"])


def _save_outputs(
    logger: RunLogger, plan: dict, markdown: str | None, run_id: str,
) -> None:
    logger.save_json("final_plan.json", plan)

    md = markdown or plan_to_markdown_fallback(plan)
    logger.save_text("final_plan.md", md)
    Path("final_plan.md").write_text(md, encoding="utf-8")

    source_count = len(plan.get("sources", []))
    logger.log_event("pipeline", "ok", final_source_count=source_count)

    print(f"\n{SEP}")
    print(f"  Pipeline complete — {source_count} sources")
    print(f"  Output: final_plan.md, runs/{run_id}/")
    print(f"{SEP}\n")
    print(json.dumps(plan, ensure_ascii=True, indent=2))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-agent research pipeline")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="__latest__",
        metavar="RUN_ID",
        help="Resume pipeline from a previous run (default: latest run)",
    )
    parser.add_argument(
        "--from",
        dest="from_node",
        metavar="NODE",
        default="report_depth_gate",
        help=(
            "Node to start from when using --resume "
            f"(choices: {', '.join(_RESUME_STAGE_ORDER)}, default: report_depth_gate)"
        ),
    )
    args = parser.parse_args()

    if args.resume:
        rid = args.resume
        if rid == "__latest__":
            rid = _find_latest_run()
            if rid is None:
                parser.error("No previous runs found to resume from")
        if args.from_node not in _RESUME_STAGE_ORDER:
            parser.error(
                f"Unknown --from node: '{args.from_node}'. "
                f"Valid: {', '.join(_RESUME_STAGE_ORDER)}"
            )
        print(f"Resuming from run: {rid}, starting at: {args.from_node}")
        asyncio.run(resume_pipeline(rid, from_node=args.from_node))
    else:
        asyncio.run(main())
