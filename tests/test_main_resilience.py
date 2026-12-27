"""Offline regression checks for CLI failure/recovery boundaries."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main
from src.logger import RunLogger
from src.utils import await_with_hard_timeout
from src.workspace.state import create_initial_workspace


def test_snapshot_normalization_repairs_partial_values() -> None:
    state = main._normalize_workspace_snapshot(
        {
            "run": {"status": {"broken": True}, "iteration": "nan"},
            "quality": {"coverage_pct": "nan", "blockers": "bad"},
            "configuration": {"patch_history": "bad", "diagnostics": 4},
            "messages": ["bad", {"role": "ok"}],
        },
        run_id="run-resilience",
    )
    assert state is not None
    assert state["run"]["run_id"] == "run-resilience"
    assert state["run"]["status"] == "initialized"
    assert state["run"]["iteration"] == 0
    assert state["quality"]["coverage_pct"] == 0.0
    assert state["quality"]["blockers"] == []
    assert state["configuration"]["patch_history"] == []
    assert state["messages"] == [{"role": "ok"}]


def test_logger_accepts_reserved_keyword_payload(tmp_path: Path) -> None:
    logger = RunLogger(run_id="run-log-resilience", base_dir=tmp_path)
    logger.log_event("node", "error", stage="nested-stage", status="nested-status")
    # Event logs are append-only; read the record just written even when the
    # test directory is reused between script invocations.
    lines = logger.events_path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[-1])
    assert record["stage"] == "node"
    assert record["status"] == "error"
    assert record["stage_name"] == "nested-stage"
    assert record["status_name"] == "nested-status"


def test_hard_timeout_cancels_heartbeat_stream() -> None:
    async def _heartbeat() -> None:
        while True:
            await asyncio.sleep(0.01)

    async def _run() -> None:
        try:
            await await_with_hard_timeout(
                _heartbeat(),
                0.04,
                operation="resilience heartbeat",
                cancel_grace_seconds=0.01,
            )
        except TimeoutError:
            return
        raise AssertionError("heartbeat was not bounded")

    asyncio.run(_run())


def test_runtime_timeout_rejects_nonfinite_values() -> None:
    old = os.environ.get("TEST_RESILIENCE_TIMEOUT")
    try:
        os.environ["TEST_RESILIENCE_TIMEOUT"] = "nan"
        value = main._runtime_timeout(
            "TEST_RESILIENCE_TIMEOUT",
            3.0,
            "TEST_RESILIENCE_CAP",
            5.0,
        )
        assert math.isfinite(value)
        assert value == 3.0
    finally:
        if old is None:
            os.environ.pop("TEST_RESILIENCE_TIMEOUT", None)
        else:
            os.environ["TEST_RESILIENCE_TIMEOUT"] = old


def test_resume_reopens_failed_checkpoint_without_reusing_terminal_guard() -> None:
    state = create_initial_workspace(
        run_id="run-resume-reopen",
        topic="resume test",
        constraints="retry safely",
        max_iterations=2,
    )
    state["run"].update({
        "status": "failed",
        "iteration": 4,
        "error": "TimeoutError: previous graph step timed out",
    })
    state["control"].update({
        "last_action": "verify_draft",
        "next_action": "fail",
        "stop_reason": "review_budget_exhausted",
        "decision_history": [
            {"iteration": 1, "action": "draft", "rationale": "normal"},
            {"iteration": 2, "action": "review", "rationale": "terminal review pass"},
        ],
    })

    resumed = main._reopen_failed_resume(state)

    assert resumed["run"]["status"] == "running"
    assert resumed["run"]["iteration"] == 1
    assert "error" not in resumed["run"]
    assert resumed["run"]["previous_error"].startswith("TimeoutError")
    assert resumed["control"]["next_action"] == "controller"
    assert resumed["control"]["stop_reason"] == ""
    assert resumed["control"]["resume_attempts"] == 1
    assert all(
        not (
            isinstance(item, dict)
            and item.get("action") == "review"
            and item.get("iteration", -1) >= 2
        )
        for item in resumed["control"]["decision_history"]
    )


def test_snapshot_numbering_continues_across_resume(tmp_path: Path) -> None:
    logger = RunLogger(run_id="run-snapshot-numbering", base_dir=tmp_path)
    logger.save_snapshot(0, "initial", {"run": {"status": "running"}})
    logger.save_snapshot(7, "controller", {"run": {"status": "running"}})
    assert main._next_snapshot_index(logger) == 8


if __name__ == "__main__":
    test_snapshot_normalization_repairs_partial_values()
    test_logger_accepts_reserved_keyword_payload(Path(".tmp-test-main-resilience"))
    test_hard_timeout_cancels_heartbeat_stream()
    test_runtime_timeout_rejects_nonfinite_values()
    test_resume_reopens_failed_checkpoint_without_reusing_terminal_guard()
    test_snapshot_numbering_continues_across_resume(Path(".tmp-test-main-resilience"))
    print("main resilience tests passed")
