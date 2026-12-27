"""Regression checks for task merging, bounded snapshots, and resume audit history."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main
from scripts.archive_workspace_run import archive_run
from src.adapters.file.workspace_store import SQLiteWorkspaceStore
from src.logger import RunLogger
from src.workspace.commit import commit_patches, sync_runtime_update
from src.workspace.state import PATCH_HISTORY_LIMIT, create_initial_workspace


def work_patch(number: int, *, status: str = "queued") -> dict:
    return {
        "patch_id": f"patch-{number}",
        "author": "review",
        "ops": [{"op": "create_work_item", "value": {
            "id": "work-review-1", "status": status, "objective": f"Check finding {number}",
        }}],
    }


async def test_work_items_and_history_in_memory() -> None:
    original = create_initial_workspace(run_id="memory", topic="Test maintenance", constraints="")
    original["work_items"] = [
        {"id": "work-review-1", "status": "completed"},
        {"id": "work-review-1", "status": "queued"},
    ]
    original["patch_history"] = [{"patch_id": f"old-{number}"} for number in range(PATCH_HISTORY_LIMIT + 1)]
    restored = main._normalize_workspace_snapshot(original, run_id="memory")
    assert len(restored["work_items"]) == 1
    assert restored["patch_history"][0]["patch_id"] == "old-1"

    committed = await commit_patches(restored, {}, [work_patch(1), work_patch(2, status="running")])
    update = await sync_runtime_update(committed, {}, {"control": {}})
    streamed = main._merge_stream_update(restored, update)
    assert streamed["work_items"] == [{
        "id": "work-review-1", "status": "completed", "objective": "Check finding 2",
    }]
    assert len(streamed["patch_history"]) == PATCH_HISTORY_LIMIT
    assert [item["patch_id"] for item in streamed["patch_history"][-2:]] == ["patch-1", "patch-2"]


async def test_sqlite_resume_keeps_audit_and_reopens_scope() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory)
        store = SQLiteWorkspaceStore(user_id="test", base_dir=path)
        run_id = "resume-audit"
        original = create_initial_workspace(run_id=run_id, topic="Audit history", constraints="")
        await store.init_run(run_id, "test", original)
        completed = await store.begin_session(run_id, stage="review", agent="review", lock_scope="review-a")
        result = await store.apply_session_patch(
            run_id, completed["session_id"], {**work_patch(0, status="completed"), "sequence": 1},
        )
        assert result["status"] == "applied"
        await store.end_session(run_id, completed["session_id"])
        checkpoint = await store.get_snapshot(run_id)
        remaining = PATCH_HISTORY_LIMIT + 2
        for number in range(1, remaining + 1):
            assert (await store.apply_patch(run_id, work_patch(number)))["status"] == "applied"
        interrupted = await store.begin_session(run_id, stage="review", agent="review", lock_scope="review-a")
        saved = await store.get_snapshot(run_id)
        old_events = await store.list_events(run_id)
        assert len(old_events) == remaining + 1
        assert len(saved["patch_history"]) == PATCH_HISTORY_LIMIT
        assert len(saved["work_items"]) == 1 and saved["work_items"][0]["status"] == "completed"

        class TestGraph:
            async def astream(self, initial_state, config, **kwargs):
                assert initial_state["version"] > saved["version"]
                persisted = await store.get_snapshot(run_id)
                assert persisted["work_items"] == checkpoint["work_items"]
                assert await store.list_events(run_id) == old_events
                assert (await store.get_session(run_id, completed["session_id"]))["status"] == "completed"
                assert (await store.get_session(run_id, interrupted["session_id"]))["status"] == "cancelled"
                session = await store.begin_session(run_id, stage="review", agent="review", lock_scope="review-a")
                result = await store.apply_session_patch(
                    run_id, session["session_id"], {**work_patch(100), "sequence": 1},
                    expected_version=initial_state["version"],
                )
                assert result["status"] == "applied"
                await store.end_session(run_id, session["session_id"])
                post_commit = await store.get_snapshot(run_id)
                post_commit["run"]["status"] = "completed"
                await store.update_snapshot(run_id, post_commit)
                yield {"stop": post_commit}

        logger = RunLogger(run_id=run_id, base_dir=path / "logs")
        logger.save_snapshot(0, "review", checkpoint)
        with (
            patch("src.config.DEFAULT_RUN_LOG_DIR", path / "logs"),
            patch.object(main, "RunLogger", return_value=logger),
            patch.object(main, "build_container_async", new=async_container(store)),
            patch.object(main, "build_graph", return_value=TestGraph()),
            patch.object(main, "_save_outputs"),
            patch.object(main, "_record_experience", new=ignore_experience),
            patch("src.agents.providers.build_providers", return_value=None),
        ):
            await main.resume_pipeline(run_id)

        events = await store.list_events(run_id)
        assert events[:-1] == old_events
        assert events[-1]["patch_id"] == "patch-100" and events[-1]["version"] > old_events[-1]["version"]
        final = await store.get_snapshot(run_id)
        assert final["run"]["status"] == "completed"
        assert final["work_items"][0]["status"] == "completed"


def async_container(store):
    async def build_container(user_id):
        return SimpleNamespace(user_id="test", workspace_store=store, memory=None, experience=None)

    return build_container


async def ignore_experience(*args, **kwargs):
    pass


def test_archive_keeps_audits_and_completed_checkpoint() -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        run = root / "archive-test"
        snapshots = run / "snapshots"
        snapshots.mkdir(parents=True)
        for index in range(5):
            status = "completed" if index == 4 else "running"
            (snapshots / f"{index:03d}_node.json").write_text(json.dumps({"run": {"status": status}}), encoding="utf-8")
        (run / "events.jsonl").write_text("{}\n", encoding="utf-8")
        preview = archive_run(root, run.name)
        assert len(preview["checkpoints"]) == 3
        assert len(list(snapshots.glob("*.json"))) == 5
        applied = archive_run(root, run.name, apply=True, prune=True)
        assert Path(applied["archive"]).is_file()
        assert sorted(path.name for path in snapshots.glob("*.json")) == preview["retained"]
        assert (run / "events.jsonl").read_text(encoding="utf-8") == "{}\n"


if __name__ == "__main__":
    asyncio.run(test_work_items_and_history_in_memory())
    asyncio.run(test_sqlite_resume_keeps_audit_and_reopens_scope())
    test_archive_keeps_audits_and_completed_checkpoint()
    print("Workspace maintenance checks passed.")
