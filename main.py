import argparse
import asyncio
import json
import os
from pathlib import Path

from src.config import (
    DEFAULT_RESEARCH_CONSTRAINTS,
    DEFAULT_RESEARCH_TOPIC,
    build_direction_context,
    get_research_direction_config,
)
from src.graph import build_graph
from src.logger import RunLogger
from src.output import plan_to_markdown_fallback
from src.reasoning_chain import ReasoningChain

_NODE_LABELS = {
    "engineering_query": "Engineering Query",
    "product_query": "Product Query",
    "trend_query": "Trend Query",
    "risk_query": "Risk Query",
    "search": "Search",
    "url_verify": "URL Verify",
    "engineering_report": "Engineering Report",
    "product_report": "Product Report",
    "trend_report": "Trend Report",
    "risk_report": "Risk Report",
    "report_depth_gate": "Report Depth Gate",
    "memory": "Memory",
    "deep_analysis": "Deep Analysis",
    "draft": "Draft Plan",
    "self_refine": "Self-Refine",
    "verify": "Verification",
    "chain_check": "Chain Check",
    "coverage_audit": "Coverage Audit",
    "review_technical": "Technical Review",
    "review_product": "Product Review",
    "finalize": "Finalize",
    "markdown": "Markdown",
}

# Nodes eligible for selective rerun
_RERUNNABLE_NODES = {
    "engineering_report", "product_report", "trend_report", "risk_report",
}

SEP = "=" * 60


def _load_previous_state(run_dir: Path) -> dict | None:
    """Load state from a previous run for selective rerun."""
    if not run_dir.exists():
        return None
    state = {}
    # Load text outputs
    for txt_file in run_dir.glob("*.txt"):
        key = txt_file.stem
        state[key] = txt_file.read_text(encoding="utf-8")
    # Load JSON outputs
    for name, key in [
        ("evidence_table.json", "evidence_table"),
        ("memory_hits.json", "memory_hits"),
    ]:
        json_path = run_dir / name
        if json_path.exists():
            state[key] = json.loads(json_path.read_text(encoding="utf-8"))
    return state


def _find_latest_run() -> str | None:
    """Find the most recent run ID in the run log directory."""
    from src.config import DEFAULT_RUN_LOG_DIR
    if not DEFAULT_RUN_LOG_DIR.exists():
        return None
    runs = sorted(
        (d.name for d in DEFAULT_RUN_LOG_DIR.iterdir() if d.is_dir() and d.name.startswith("run-")),
        reverse=True,
    )
    return runs[0] if runs else None


def _load_resume_state(run_dir: Path) -> dict | None:
    """Load full state from a previous run for pipeline resumption.

    Loads all txt outputs, all JSON artifacts, and reconstructs sources
    from url_verify.json if available.
    """
    if not run_dir.exists():
        return None

    state: dict = {}

    # Load all text outputs (queries, reports, draft, critiques, etc.)
    for txt_file in run_dir.glob("*.txt"):
        state[txt_file.stem] = txt_file.read_text(encoding="utf-8")

    # Load all JSON artifacts
    _JSON_MAP = {
        "evidence_table.json": "evidence_table",
        "memory_hits.json": "memory_hits",
        "search_diagnostics.json": "search_diagnostics",
        "chain_check.json": "chain_check_result",
        "report_depth_gate.json": "routing_signals_raw",
    }
    for filename, key in _JSON_MAP.items():
        path = run_dir / filename
        if path.exists():
            state[key] = json.loads(path.read_text(encoding="utf-8"))

    # Reconstruct sources from url_verify.json (enriched evidence entries)
    verify_path = run_dir / "url_verify.json"
    if verify_path.exists():
        verified = json.loads(verify_path.read_text(encoding="utf-8"))
        state["evidence_table"] = verified
        state["sources"] = [
            {"url": e.get("url", ""), "title": e.get("title", ""), "snippet": e.get("snippet", "")}
            for e in verified if e.get("url")
        ]

    return state


async def rerun_reports(
    run_id: str,
    reports: list[str],
) -> None:
    """Selectively rerun specific report nodes using saved state from a previous run."""
    from functools import partial

    from src.agents.providers import build_providers
    from src.agents.researcher import (
        engineering_report_node,
        product_report_node,
        risk_report_node,
        trend_report_node,
    )

    report_fns = {
        "engineering_report": engineering_report_node,
        "product_report": product_report_node,
        "trend_report": trend_report_node,
        "risk_report": risk_report_node,
    }

    logger = RunLogger()
    logger.log_event("rerun", "start", source_run=run_id, reports=reports)

    # Find previous run directory
    from src.config import DEFAULT_RUN_LOG_DIR
    run_dir = DEFAULT_RUN_LOG_DIR / run_id
    prev_state = _load_previous_state(run_dir)
    if prev_state is None:
        print(f"Error: Run '{run_id}' not found in {DEFAULT_RUN_LOG_DIR}")
        return

    providers = build_providers()
    direction_cfg = get_research_direction_config(os.getenv("RESEARCH_DIRECTION"))
    direction_context = build_direction_context(direction_cfg)

    # Build minimal state needed for report nodes
    state = {
        "topic": DEFAULT_RESEARCH_TOPIC,
        "constraints": DEFAULT_RESEARCH_CONSTRAINTS,
        "direction_context": direction_context,
        "sources": prev_state.get("sources", []),
        "evidence_table": prev_state.get("evidence_table", []),
        "reasoning_chain": ReasoningChain(),
        # Carry forward existing reports
        "engineering_report": prev_state.get("engineering_report", ""),
        "product_report": prev_state.get("product_report", ""),
        "trend_report": prev_state.get("trend_report", ""),
        "risk_report": prev_state.get("risk_report", ""),
    }

    print(f"\n{SEP}")
    print(f"  Selective Rerun — {logger.run_id}")
    print(f"  Source run: {run_id}")
    print(f"  Reports: {', '.join(reports)}")
    print(f"{SEP}\n")

    for report_key in reports:
        if report_key not in report_fns:
            print(f"  [SKIP] Unknown report: {report_key}")
            continue
        fn = report_fns[report_key]
        label = _NODE_LABELS.get(report_key, report_key)
        print(f"  [RUNNING] {label}...")
        result = await fn(state, providers)
        state.update(result)
        new_text = result.get(report_key, "")
        logger.save_text(f"{report_key}.txt", new_text)
        word_count = len(new_text.split())
        print(f"  [OK] {label} ({word_count} words)")
        logger.log_event("rerun_node", "ok", node=report_key, words=word_count)

    print(f"\n{SEP}")
    print(f"  Rerun complete — output in runs/{logger.run_id}/")
    print(f"{SEP}\n")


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
    """Resume pipeline from a specified node onward using saved state.

    Args:
        run_id: Source run directory to load state from.
        from_node: Node name to start from (default: report_depth_gate).
    """
    from src.agents.analyst import deep_analysis_node
    from src.agents.finalizer import finalize_node
    from src.agents.planner import draft_node
    from src.agents.providers import build_providers
    from src.agents.refiner import self_refine_node
    from src.agents.reviewer import review_product_node, review_technical_node
    from src.agents.verifier import verify_node
    from src.chain_checker import check_chain
    from src.nodes.coverage_audit import coverage_audit_node
    from src.nodes.depth_gate import (
        depth_gate_router,
        report_augment_node,
        report_depth_gate_node,
    )
    from src.nodes.memory import memory_node
    from src.output import markdown_node

    from src.config import DEFAULT_RUN_LOG_DIR

    run_dir = DEFAULT_RUN_LOG_DIR / run_id
    prev = _load_resume_state(run_dir)
    if prev is None:
        print(f"Error: Run '{run_id}' not found in {DEFAULT_RUN_LOG_DIR}")
        return

    logger = RunLogger()
    logger.log_event("resume", "start",
                     source_run=run_id, new_run=logger.run_id, from_node=from_node)

    providers = build_providers()
    direction_cfg = get_research_direction_config(os.getenv("RESEARCH_DIRECTION"))
    direction_context = build_direction_context(direction_cfg)

    # Build state: use previous run outputs for everything already completed
    state: dict = {
        "topic": DEFAULT_RESEARCH_TOPIC,
        "constraints": DEFAULT_RESEARCH_CONSTRAINTS,
        "direction_context": direction_context,
        "engineering_query": prev.get("engineering_query", ""),
        "product_query": prev.get("product_query", ""),
        "trend_query": prev.get("trend_query", ""),
        "risk_query": prev.get("risk_query", ""),
        "sources": prev.get("sources", []),
        "search_diagnostics": prev.get("search_diagnostics", []),
        "engineering_report": prev.get("engineering_report", ""),
        "product_report": prev.get("product_report", ""),
        "trend_report": prev.get("trend_report", ""),
        "risk_report": prev.get("risk_report", ""),
        "augmented_reports": [],
        "routing_signals": {},
        "memory_hits": prev.get("memory_hits", []),
        "evidence_table": prev.get("evidence_table", []),
        "deep_analysis": prev.get("deep_analysis", ""),
        "draft": prev.get("draft", ""),
        "verification_report": prev.get("verification_report", ""),
        "critique_technical": prev.get("critique_technical", ""),
        "critique_product": prev.get("critique_product", ""),
        "reasoning_chain": ReasoningChain(),
        "chain_check_result": prev.get("chain_check_result", {}),
        "final_plan": None,
        "final_markdown": "",
    }

    # Determine which stages to run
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
        print(f"  Skipping: {', '.join(skipped)} (loaded from previous run)")
    print(f"  Sources: {len(state['sources'])}, Evidence: {len(state['evidence_table'])}")
    print(f"{SEP}\n")

    def _update(result: dict) -> None:
        state.update(result)
        for key, value in result.items():
            if key in _TEXT_KEYS and isinstance(value, str) and value:
                logger.save_text(f"{key}.txt", value)

    try:
        # --- Report Depth Gate + Augment loop ---
        if "report_depth_gate" in stages_to_run:
            MAX_AUGMENT_ROUNDS = 2
            for augment_round in range(MAX_AUGMENT_ROUNDS + 1):
                result = await report_depth_gate_node(state, logger)
                _update(result)
                print(f"  [OK] Report Depth Gate (round {augment_round})")

                route = depth_gate_router(state)
                if route == "memory":
                    break
                result = await report_augment_node(state, providers, logger)
                _update(result)
                print(f"  [OK] Report Augment (round {augment_round})")
            else:
                print("  [WARN] Max augment rounds reached, proceeding")

        # --- Memory ---
        if "memory" in stages_to_run:
            result = await memory_node(state, logger)
            _update(result)
            print("  [OK] Memory")

        # --- Deep Analysis ---
        if "deep_analysis" in stages_to_run:
            result = await deep_analysis_node(state, providers)
            _update(result)
            print("  [OK] Deep Analysis")

        # --- Draft ---
        if "draft" in stages_to_run:
            result = await draft_node(state, providers)
            _update(result)
            print("  [OK] Draft Plan")

        # --- Self-Refine ---
        if "self_refine" in stages_to_run:
            result = await self_refine_node(state, providers)
            _update(result)
            print("  [OK] Self-Refine")

        # --- Verify ---
        if "verify" in stages_to_run:
            result = await verify_node(state, providers)
            _update(result)
            print("  [OK] Verification")

        # --- Chain Check ---
        if "chain_check" in stages_to_run:
            chain = state.get("reasoning_chain")
            if chain is None:
                chain = ReasoningChain()
            cc_result = check_chain(
                chain,
                evidence_table=state.get("evidence_table", []),
                draft=state.get("draft", ""),
            )
            logger.log_event("chain_check", "ok", **cc_result.to_dict())
            logger.save_json("chain_check.json", cc_result.to_dict())
            chain.save(str(logger.run_dir / "reasoning_chain.json"))
            state["chain_check_result"] = cc_result.to_dict()
            print("  [OK] Chain Check")

        # --- Reviews (parallel) ---
        if "reviews" in stages_to_run:
            review_tech, review_prod = await asyncio.gather(
                review_technical_node(state, providers),
                review_product_node(state, providers),
            )
            _update(review_tech)
            _update(review_prod)
            print("  [OK] Technical Review")
            print("  [OK] Product Review")

        # --- Finalize ---
        if "finalize" in stages_to_run:
            result = await finalize_node(state, providers, logger)
            _update(result)
            print("  [OK] Finalize")

        # --- Coverage Audit ---
        if "coverage_audit" in stages_to_run:
            result = await coverage_audit_node(state, logger)
            _update(result)
            print("  [OK] Coverage Audit")

        # --- Markdown ---
        if "markdown" in stages_to_run:
            result = await markdown_node(state, providers)
            _update(result)
            print("  [OK] Markdown")

        # --- Save final outputs ---
        plan = state.get("final_plan")
        if plan is None:
            raise RuntimeError("Resume completed without a final plan.")

        _save_outputs(logger, plan, state.get("final_markdown"), logger.run_id)

    except Exception as ex:
        logger.log_event("resume", "error", error=f"{type(ex).__name__}: {ex}")
        raise


async def main() -> None:
    logger = RunLogger()
    run_id = logger.run_id
    logger.log_event("pipeline", "start", run_id=run_id)

    direction_cfg = get_research_direction_config(os.getenv("RESEARCH_DIRECTION"))
    direction_context = build_direction_context(direction_cfg)
    logger.log_event("research_direction", "ok", **direction_cfg)

    graph = build_graph(logger)
    config = {"configurable": {"thread_id": run_id}}

    initial_state = {
        "topic": DEFAULT_RESEARCH_TOPIC,
        "constraints": DEFAULT_RESEARCH_CONSTRAINTS,
        "direction_context": direction_context,
        "engineering_query": "",
        "product_query": "",
        "trend_query": "",
        "risk_query": "",
        "sources": [],
        "search_diagnostics": [],
        "engineering_report": "",
        "product_report": "",
        "trend_report": "",
        "risk_report": "",
        "memory_hits": [],
        "evidence_table": [],
        "deep_analysis": "",
        "draft": "",
        "verification_report": "",
        "critique_technical": "",
        "critique_product": "",
        "reasoning_chain": ReasoningChain(),
        "chain_check_result": {},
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

    except Exception as ex:
        logger.log_event("pipeline", "error", error=f"{type(ex).__name__}: {ex}")
        raise


_TEXT_KEYS = {
    "engineering_query", "product_query", "trend_query", "risk_query",
    "engineering_report", "product_report", "trend_report", "risk_report",
    "deep_analysis", "draft", "verification_report",
    "critique_technical", "critique_product", "final_markdown",
}


def _save_stage_output(
    logger: RunLogger, node_name: str, update: dict,
) -> None:
    """Save each node's text output to a separate file for debugging."""
    for key, value in update.items():
        if key in _TEXT_KEYS and isinstance(value, str) and value:
            logger.save_text(f"{key}.txt", value)
        elif key == "final_plan" and isinstance(value, dict):
            pass  # saved separately by _save_outputs
        elif key in ("sources", "search_diagnostics", "evidence_table", "memory_hits"):
            pass  # saved by their respective nodes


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-agent research pipeline")
    parser.add_argument(
        "--rerun",
        nargs="+",
        metavar="REPORT",
        help="Selectively rerun specific reports (e.g., engineering_report product_report)",
    )
    parser.add_argument(
        "--from-run",
        metavar="RUN_ID",
        help="Source run ID to load state from (required with --rerun)",
    )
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
    elif args.rerun:
        if not args.from_run:
            parser.error("--rerun requires --from-run <run_id>")
        invalid = [r for r in args.rerun if r not in _RERUNNABLE_NODES]
        if invalid:
            parser.error(
                f"Invalid report names: {invalid}. "
                f"Valid: {sorted(_RERUNNABLE_NODES)}"
            )
        asyncio.run(rerun_reports(args.from_run, args.rerun))
    else:
        asyncio.run(main())
