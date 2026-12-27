from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.workspace.store_common import (
    decode_session_memory,
    memory_after_patch,
    merge_patch_update,
    merge_session_memory,
    scrub_workspace_value,
)


def test_store_common_session_memory_helpers_match_store_behavior() -> None:
    memory = merge_session_memory(
        {"observations": ["a"], "custom": "kept"},
        {"observations": ["a", "b"], "next_intent": "continue"},
        task_brief="task",
    )
    assert memory["current_goal"] == "task"
    assert memory["observations"] == ["a", "b"]
    assert memory["custom"] == "kept"
    assert memory["next_intent"] == "continue"

    decoded = decode_session_memory('{"decisions": ["d"]}', task_brief="task")
    assert decoded["current_goal"] == "task"
    assert decoded["decisions"] == ["d"]


def test_store_common_patch_merge_and_memory_after_patch() -> None:
    merged = merge_patch_update(
        {"patch_history": [{"patch_id": "a"}]},
        {"patch_history": [{"patch_id": "b"}], "version": 2},
    )
    assert [item["patch_id"] for item in merged["patch_history"]] == ["a", "b"]
    assert merged["version"] == 2

    memory = memory_after_patch(
        {},
        {"patch_id": "p1", "session_update": {"observations": ["noticed"]}},
        {"applied_ops": [{"op": "create_artifact"}]},
        task_brief="task",
    )
    assert memory["observations"] == ["noticed"]
    assert memory["changes_made"] == ["p1 applied 1 ops"]
    assert memory["next_intent"]


def test_store_common_scrubs_private_content_markers() -> None:
    clean, warnings = scrub_workspace_value({"content": "<private_cot>secret</private_cot>"})
    assert "secret" not in str(clean)
    assert warnings
