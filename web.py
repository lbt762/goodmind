"""Local web entry point for the GoodMind research workspace."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock, Thread
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from main import _is_publishable_result, build_initial_state, run_workspace
from src.context import set_current_run_logger
from src.logger import RunLogger
from src.security import sanitize_error

_DIST = Path(__file__).resolve().parent / "frontend" / "dist"
_LOG = logging.getLogger(__name__)
_RunStatus = Literal["running", "completed", "candidate", "failed"]


class ResearchQuestion(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)]


class RunSummary(BaseModel):
    id: str
    question: str
    status: _RunStatus
    completed_nodes: list[str]
    last_node: str | None


class ProgressLogger(RunLogger):
    """Forward public node-completion events while retaining the normal run log."""

    def __init__(self) -> None:
        super().__init__()
        self.progress_lock = Lock()
        self.completed_nodes: set[str] = set()
        self.last_node: str | None = None

    def log_event(self, event_stage=None, event_status=None, **payload) -> None:
        super().log_event(event_stage, event_status, **payload)
        if event_stage == "node_complete" and isinstance(node := payload.get("node"), str):
            with self.progress_lock:
                self.completed_nodes.add(node)
                self.last_node = node


@dataclass
class ResearchRun:
    question: str
    logger: ProgressLogger = field(default_factory=ProgressLogger)
    status: _RunStatus = "running"

    @property
    def report_path(self) -> Path:
        return self.logger.run_dir / "final_plan.md"

    def summary(self) -> RunSummary:
        with self.logger.progress_lock:
            return RunSummary(
                id=self.logger.run_id,
                question=self.question,
                status=self.status,
                completed_nodes=sorted(self.logger.completed_nodes),
                last_node=self.logger.last_node,
            )


class ResearchWorkspace:
    # The pipeline uses a process-wide run logger and shared local storage.
    # Keep one active run and let it finish independently of browser requests.
    def __init__(self) -> None:
        self._lock = Lock()
        self._current: ResearchRun | None = None

    def start(self, question: str) -> RunSummary:
        with self._lock:
            previous = self._current
            if previous and previous.status == "running":
                raise HTTPException(409, "已有研究正在运行")
            run = ResearchRun(question)
            self._current = run
            try:
                Thread(target=self._execute, args=(run,), daemon=True, name="goodmind-research").start()
            except RuntimeError:
                self._current = previous
                raise
            return run.summary()

    def summary(self) -> RunSummary | None:
        with self._lock:
            return self._current.summary() if self._current else None

    def report_path(self, run_id: str) -> Path:
        with self._lock:
            run = self._current
            if run and run.logger.run_id == run_id and run.status in {"completed", "candidate"}:
                if run.report_path.is_file():
                    return run.report_path
        raise HTTPException(404, "该运行的报告不可用")

    def _execute(self, run: ResearchRun) -> None:
        status: _RunStatus = "failed"
        try:
            state = build_initial_state(run_id=run.logger.run_id, topic=run.question)
            result = asyncio.run(run_workspace(initial_state=state, logger=run.logger))
            if run.report_path.is_file():
                status = "completed" if _is_publishable_result(result) else "candidate"
        except Exception as exc:
            message = sanitize_error(exc)
            run.logger.log_event("web", "error", error_type=type(exc).__name__, message=message)
            _LOG.error("Research run %s failed: %s", run.logger.run_id, message)
        finally:
            set_current_run_logger(None)
            with self._lock:
                run.status = status


workspace = ResearchWorkspace()
app = FastAPI(title="GoodMind", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"])


@app.get("/api/run")
def get_run() -> RunSummary | None:
    return workspace.summary()


@app.post("/api/run", status_code=202)
def start_run(body: ResearchQuestion) -> RunSummary:
    return workspace.start(body.question)


@app.get("/api/run/{run_id}/report", response_class=FileResponse)
def read_report(run_id: str) -> FileResponse:
    return FileResponse(
        workspace.report_path(run_id),
        media_type="text/markdown",
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


if (_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=_DIST / "assets"), name="assets")


@app.get("/", response_model=None)
def index() -> FileResponse | PlainTextResponse:
    path = _DIST / "index.html"
    if not path.is_file():
        return PlainTextResponse("请先运行 npm --prefix frontend run build。", status_code=503)
    return FileResponse(path, headers={"Cache-Control": "no-cache"})
