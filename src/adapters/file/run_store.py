"""File-based run store — one meta.json per run directory.

user_id="default" → runs/{run_id}/meta.json (backward compat path)
Other users → runs/{user_id}/{run_id}/meta.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.error_handling import safe_read_text, safe_write_text
from src.ports.run_store import RunRecord
from src.workspace.paths import PROJECT_ROOT, user_run_log_dir


def _resolve_base_dir(user_id: str) -> Path:
    """Resolve the base runs directory for a user.

    user_id="default" uses the legacy root-level runs/ path so existing
    run artifacts remain accessible without migration.
    """
    return user_run_log_dir(user_id, root=PROJECT_ROOT)


class FileRunStore:
    """Persist run metadata in per-run meta.json files."""

    def __init__(self, user_id: str = "default") -> None:
        self._user_id = user_id
        self._base_dir = _resolve_base_dir(user_id)

    def _meta_path(self, run_id: str) -> Path:
        return self._base_dir / run_id / "meta.json"

    async def create(self, run: RunRecord) -> None:
        path = self._meta_path(run.run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(_record_to_dict(run), ensure_ascii=False)
        safe_write_text(path, content, f"run {run.run_id} meta.json")

    async def set_status(
        self,
        run_id: str,
        status: str,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        path = self._meta_path(run_id)
        if not path.exists():
            return
        content = safe_read_text(path, f"run {run_id} meta.json")
        if content is None:
            return
        data = json.loads(content)
        data["status"] = status
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        if result is not None:
            data["result"] = result
        if error is not None:
            data["error"] = error
        safe_write_text(path, json.dumps(data, ensure_ascii=False), f"run {run_id} meta.json")

    async def get(self, run_id: str) -> RunRecord | None:
        path = self._meta_path(run_id)
        if not path.exists():
            return None
        content = safe_read_text(path, f"run {run_id} meta.json")
        if content is None:
            return None
        data = json.loads(content)
        return _dict_to_record(data)

    async def list(self, limit: int = 20) -> list[RunRecord]:
        if not self._base_dir.exists():
            return []
        records: list[RunRecord] = []
        for run_dir in sorted(self._base_dir.iterdir(), reverse=True):
            if not run_dir.is_dir() or not run_dir.name.startswith("run-"):
                continue
            meta_path = run_dir / "meta.json"
            if meta_path.exists():
                content = safe_read_text(meta_path, f"run {run_dir.name} meta.json")
                if content:
                    try:
                        data = json.loads(content)
                        records.append(_dict_to_record(data))
                    except Exception:
                        continue
            if len(records) >= limit:
                break
        return records

    @property
    def base_dir(self) -> Path:
        return self._base_dir


def _record_to_dict(run: RunRecord) -> dict[str, Any]:
    return {
        "run_id": run.run_id,
        "user_id": run.user_id,
        "status": run.status,
        "topic": run.topic,
        "constraints": run.constraints,
        "created_at": run.created_at.isoformat(),
        "result": run.result,
        "error": run.error,
    }


def _dict_to_record(data: dict[str, Any]) -> RunRecord:
    created_at = data.get("created_at", "")
    try:
        dt = datetime.fromisoformat(created_at)
    except (ValueError, TypeError):
        dt = datetime.now(timezone.utc)
    return RunRecord(
        run_id=data["run_id"],
        user_id=data.get("user_id", "default"),
        status=data.get("status", "unknown"),
        topic=data.get("topic", ""),
        constraints=data.get("constraints", ""),
        created_at=dt,
        result=data.get("result"),
        error=data.get("error"),
    )
