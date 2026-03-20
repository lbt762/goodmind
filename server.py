"""FastAPI server — HTTP + WebSocket wrapper around the research pipeline.

Usage:
    python server.py                  # start on 0.0.0.0:8000
    python server.py --port 9000      # custom port
    python server.py --host 127.0.0.1 # localhost only

CLI mode (python main.py) remains fully functional and independent.
"""

from __future__ import annotations

import asyncio
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.logger import RunLogger
from src.reasoning_chain import ReasoningChain

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Multi-Agent Research Pipeline",
    description="Orchestrates GPT, Gemini, Claude, and Grok to produce structured research plans.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Node labels
# ---------------------------------------------------------------------------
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

_RERUNNABLE_NODES = {
    "engineering_report", "product_report", "trend_report", "risk_report",
}

_TEXT_KEYS = {
    "engineering_query", "product_query", "trend_query", "risk_query",
    "engineering_report", "product_report", "trend_report", "risk_report",
    "deep_analysis", "draft", "verification_report",
    "critique_technical", "critique_product", "final_markdown",
}

# ---------------------------------------------------------------------------
# In-memory task registry
# ---------------------------------------------------------------------------
_tasks: dict[str, dict[str, Any]] = {}
_subscribers: dict[str, list[asyncio.Queue]] = {}


def _broadcast(run_id: str, event: dict[str, Any]) -> None:
    for queue in _subscribers.get(run_id, []):
        queue.put_nowait(event)


def _get_run_log_dir() -> Path:
    """Get run log dir with lazy import to avoid startup crash."""
    try:
        from src.config import DEFAULT_RUN_LOG_DIR
        return DEFAULT_RUN_LOG_DIR
    except Exception:
        return Path("runs")


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------
class ResearchRequest(BaseModel):
    topic: str | None = None
    constraints: str | None = None
    direction: str | None = None


class RerunRequest(BaseModel):
    from_run: str
    reports: list[str] = Field(min_length=1)


class IngestTextRequest(BaseModel):
    text: str = Field(min_length=1)
    collection: str = "user"


class IngestFileRequest(BaseModel):
    path: str
    collection: str = "user"


class IngestSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = 10
    collection: str = "user"


class MemoryQueryRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = 5
    collection: str = "user"
    scope: str | None = None


# ---------------------------------------------------------------------------
# Pipeline execution (background task)
# ---------------------------------------------------------------------------
async def _run_pipeline(run_id: str, topic: str, constraints: str, direction: str | None) -> None:
    """Execute the full pipeline as a background task."""
    from src.config import build_direction_context, get_research_direction_config
    from src.graph import build_graph
    from src.output import plan_to_markdown_fallback

    task = _tasks[run_id]
    task["status"] = "running"
    _broadcast(run_id, {"type": "status", "status": "running"})

    logger = RunLogger(run_id=run_id)
    logger.log_event("pipeline", "start", run_id=run_id)

    direction_cfg = get_research_direction_config(direction or os.getenv("RESEARCH_DIRECTION"))
    direction_context = build_direction_context(direction_cfg)

    try:
        graph = build_graph(logger)
        config = {"configurable": {"thread_id": run_id}}

        initial_state = {
            "topic": topic,
            "constraints": constraints,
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

        result = dict(initial_state)
        completed_nodes: list[str] = []

        async for chunk in graph.astream(
            initial_state, config=config, stream_mode="updates",
        ):
            for node_name, update in chunk.items():
                if node_name.startswith("__"):
                    continue
                if update:
                    result.update(update)
                label = _NODE_LABELS.get(node_name, node_name)
                completed_nodes.append(node_name)
                logger.log_event("node_complete", "ok", node=node_name)

                for key, value in (update or {}).items():
                    if key in _TEXT_KEYS and isinstance(value, str) and value:
                        logger.save_text(f"{key}.txt", value)

                _broadcast(run_id, {
                    "type": "node_complete",
                    "node": node_name,
                    "label": label,
                    "completed": len(completed_nodes),
                    "total": len(_NODE_LABELS),
                })

        plan = result.get("final_plan")
        if plan is None:
            raise RuntimeError("Pipeline completed without a final plan.")

        logger.save_json("final_plan.json", plan)
        md = result.get("final_markdown") or plan_to_markdown_fallback(plan)
        logger.save_text("final_plan.md", md)

        source_count = len(plan.get("sources", []))
        logger.log_event("pipeline", "ok", final_source_count=source_count)

        task["status"] = "completed"
        task["result"] = {
            "plan": plan,
            "markdown": md,
            "source_count": source_count,
        }
        _broadcast(run_id, {"type": "status", "status": "completed"})

    except Exception as ex:
        error_msg = f"{type(ex).__name__}: {ex}"
        logger.log_event("pipeline", "error", error=error_msg)
        task["status"] = "failed"
        task["error"] = error_msg
        _broadcast(run_id, {"type": "status", "status": "failed", "error": error_msg})


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

@app.post("/api/research")
async def start_research(req: ResearchRequest):
    """Submit a new research task. Returns run_id for polling/WebSocket."""
    from src.config import DEFAULT_RESEARCH_CONSTRAINTS, DEFAULT_RESEARCH_TOPIC

    logger = RunLogger()
    run_id = logger.run_id

    topic = req.topic or DEFAULT_RESEARCH_TOPIC
    constraints = req.constraints or DEFAULT_RESEARCH_CONSTRAINTS

    _tasks[run_id] = {
        "run_id": run_id,
        "status": "queued",
        "topic": topic,
        "constraints": constraints,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "result": None,
        "error": None,
    }

    asyncio.create_task(_run_pipeline(run_id, topic, constraints, req.direction))
    return {"run_id": run_id, "status": "queued"}


@app.get("/api/research/{run_id}")
async def get_research(run_id: str):
    """Get task status and result."""
    if run_id in _tasks:
        task = _tasks[run_id]
        resp: dict[str, Any] = {
            "run_id": run_id,
            "status": task["status"],
            "topic": task.get("topic", ""),
            "created_at": task.get("created_at", ""),
        }
        if task["status"] == "completed" and task["result"]:
            resp["result"] = task["result"]
        if task["error"]:
            resp["error"] = task["error"]
        return resp

    run_dir = _get_run_log_dir() / run_id
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    result: dict[str, Any] = {"run_id": run_id, "status": "completed"}
    plan_path = run_dir / "final_plan.json"
    md_path = run_dir / "final_plan.md"
    if plan_path.exists():
        result["result"] = {
            "plan": json.loads(plan_path.read_text(encoding="utf-8")),
            "markdown": md_path.read_text(encoding="utf-8") if md_path.exists() else "",
        }
    return result


@app.delete("/api/research/{run_id}")
async def delete_research(run_id: str):
    """Delete a run's data."""
    _tasks.pop(run_id, None)
    run_dir = _get_run_log_dir() / run_id
    if run_dir.exists():
        import shutil
        shutil.rmtree(run_dir)
        return {"deleted": run_id}
    raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")


@app.get("/api/history")
async def list_history(limit: int = 20):
    """List recent runs from disk."""
    run_log_dir = _get_run_log_dir()
    if not run_log_dir.exists():
        return {"runs": []}

    runs: list[dict[str, Any]] = []
    for run_dir in sorted(run_log_dir.iterdir(), reverse=True):
        if not run_dir.is_dir() or not run_dir.name.startswith("run-"):
            continue
        entry: dict[str, Any] = {"run_id": run_dir.name}

        events_path = run_dir / "events.jsonl"
        if events_path.exists():
            lines = events_path.read_text(encoding="utf-8").strip().splitlines()
            if lines:
                first = json.loads(lines[0])
                entry["created_at"] = first.get("ts", "")
                last = json.loads(lines[-1])
                entry["status"] = last.get("status", "unknown")

        entry["has_plan"] = (run_dir / "final_plan.json").exists()
        entry["has_markdown"] = (run_dir / "final_plan.md").exists()

        runs.append(entry)
        if len(runs) >= limit:
            break

    return {"runs": runs}


@app.post("/api/rerun")
async def rerun(req: RerunRequest):
    """Selectively rerun specific report nodes from a previous run."""
    invalid = [r for r in req.reports if r not in _RERUNNABLE_NODES]
    if invalid:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid report names: {invalid}. Valid: {sorted(_RERUNNABLE_NODES)}",
        )

    run_log_dir = _get_run_log_dir()
    source_dir = run_log_dir / req.from_run
    if not source_dir.exists():
        raise HTTPException(status_code=404, detail=f"Source run '{req.from_run}' not found")

    logger = RunLogger()
    run_id = logger.run_id

    _tasks[run_id] = {
        "run_id": run_id,
        "status": "running",
        "topic": "rerun",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "result": None,
        "error": None,
    }

    asyncio.create_task(_run_rerun(run_id, req.from_run, req.reports, logger))
    return {"run_id": run_id, "status": "running", "source_run": req.from_run}


async def _run_rerun(run_id: str, from_run: str, reports: list[str], logger: RunLogger) -> None:
    from src.agents.providers import build_providers
    from src.agents.researcher import (
        engineering_report_node,
        product_report_node,
        risk_report_node,
        trend_report_node,
    )
    from src.config import (
        DEFAULT_RESEARCH_CONSTRAINTS,
        DEFAULT_RESEARCH_TOPIC,
        build_direction_context,
        get_research_direction_config,
    )

    report_fns = {
        "engineering_report": engineering_report_node,
        "product_report": product_report_node,
        "trend_report": trend_report_node,
        "risk_report": risk_report_node,
    }

    task = _tasks[run_id]

    try:
        logger.log_event("rerun", "start", source_run=from_run, reports=reports)

        run_log_dir = _get_run_log_dir()
        source_dir = run_log_dir / from_run
        prev_state: dict[str, Any] = {}
        for txt_file in source_dir.glob("*.txt"):
            prev_state[txt_file.stem] = txt_file.read_text(encoding="utf-8")
        for name, key in [("evidence_table.json", "evidence_table"), ("memory_hits.json", "memory_hits")]:
            json_path = source_dir / name
            if json_path.exists():
                prev_state[key] = json.loads(json_path.read_text(encoding="utf-8"))

        providers = build_providers()
        direction_cfg = get_research_direction_config(os.getenv("RESEARCH_DIRECTION"))
        direction_context = build_direction_context(direction_cfg)

        state = {
            "topic": DEFAULT_RESEARCH_TOPIC,
            "constraints": DEFAULT_RESEARCH_CONSTRAINTS,
            "direction_context": direction_context,
            "sources": prev_state.get("sources", []),
            "evidence_table": prev_state.get("evidence_table", []),
            "reasoning_chain": ReasoningChain(),
            "engineering_report": prev_state.get("engineering_report", ""),
            "product_report": prev_state.get("product_report", ""),
            "trend_report": prev_state.get("trend_report", ""),
            "risk_report": prev_state.get("risk_report", ""),
        }

        results: dict[str, int] = {}
        for report_key in reports:
            fn = report_fns[report_key]
            _broadcast(run_id, {"type": "node_start", "node": report_key})
            result = await fn(state, providers)
            state.update(result)
            text = result.get(report_key, "")
            logger.save_text(f"{report_key}.txt", text)
            word_count = len(text.split())
            results[report_key] = word_count
            logger.log_event("rerun_node", "ok", node=report_key, words=word_count)
            _broadcast(run_id, {"type": "node_complete", "node": report_key, "words": word_count})

        task["status"] = "completed"
        task["result"] = {"rerun_results": results}
        _broadcast(run_id, {"type": "status", "status": "completed"})

    except Exception as ex:
        error_msg = f"{type(ex).__name__}: {ex}"
        logger.log_event("rerun", "error", error=error_msg)
        task["status"] = "failed"
        task["error"] = error_msg
        _broadcast(run_id, {"type": "status", "status": "failed", "error": error_msg})


# --- Knowledge Base (RAG) ---

@app.post("/api/ingest/text")
async def ingest_text_endpoint(req: IngestTextRequest):
    from ingest import ingest_text
    from src.memory import get_memory

    memory = get_memory(req.collection)
    count = ingest_text(memory, req.text)
    return {"chunks": count, "collection": req.collection}


@app.post("/api/ingest/file")
async def ingest_file_endpoint(req: IngestFileRequest):
    from ingest import ingest_file
    from src.memory import get_memory

    path = Path(req.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {path}")

    memory = get_memory(req.collection)
    count = ingest_file(memory, path)
    return {"chunks": count, "file": str(path), "collection": req.collection}


@app.post("/api/ingest/search")
async def ingest_search_endpoint(req: IngestSearchRequest):
    from ingest import search_and_ingest
    from src.memory import get_memory

    memory = get_memory(req.collection)
    count = await search_and_ingest(memory, req.query, req.top_k)
    return {"ingested": count, "query": req.query, "collection": req.collection}


@app.post("/api/memory/query")
async def memory_query_endpoint(req: MemoryQueryRequest):
    from src.memory import memory_query, get_memory

    if req.collection == "user":
        memory = get_memory("user")
        hits = memory.query(req.query, req.top_k, scope=req.scope)
    else:
        hits = memory_query(req.query, top_k=req.top_k, scope=req.scope)
    return {"hits": hits, "count": len(hits)}


@app.get("/api/memory/stats")
async def memory_stats_endpoint():
    try:
        from src.memory import get_memory
    except ImportError as e:
        raise HTTPException(status_code=503, detail=f"Memory backend unavailable: {e}")

    stats: dict[str, int] = {}
    for name in ("pipeline", "user"):
        memory = get_memory(name)
        stats[name] = memory.count()
    return {"collections": stats, "total": sum(stats.values())}


# --- WebSocket ---

@app.websocket("/api/research/{run_id}/ws")
async def research_websocket(websocket: WebSocket, run_id: str):
    await websocket.accept()

    queue: asyncio.Queue = asyncio.Queue()
    if run_id not in _subscribers:
        _subscribers[run_id] = []
    _subscribers[run_id].append(queue)

    if run_id in _tasks:
        await websocket.send_json({
            "type": "status",
            "status": _tasks[run_id]["status"],
        })

    try:
        while True:
            event = await queue.get()
            await websocket.send_json(event)
            if event.get("type") == "status" and event.get("status") in ("completed", "failed"):
                break
    except WebSocketDisconnect:
        pass
    finally:
        _subscribers[run_id].remove(queue)
        if not _subscribers[run_id]:
            del _subscribers[run_id]


# --- Health ---

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "active_tasks": sum(1 for t in _tasks.values() if t["status"] == "running"),
        "total_tasks": len(_tasks),
    }


# ---------------------------------------------------------------------------
# Run with uvicorn
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Research pipeline API server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Auto-reload on code changes")
    args = parser.parse_args()

    uvicorn.run(
        "server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
