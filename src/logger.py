import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import DEFAULT_RUN_LOG_DIR
from src.error_handling import safe_write_text
from src.security import sanitize_filename
from src.utils import json_safe, utc_now


class RunLogger:
    def __init__(
        self,
        run_id: str | None = None,
        base_dir: Path | None = None,
    ) -> None:
        if run_id is None:
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            run_id = f"run-{ts}-{uuid.uuid4().hex[:8]}"
        self.run_id = run_id
        self.base_dir = base_dir or DEFAULT_RUN_LOG_DIR
        self.run_dir = self.base_dir / self.run_id
        self.failure_dir = self.run_dir / "failures"
        self.snapshot_dir = self.run_dir / "snapshots"
        self.artifact_dir = self.run_dir / "artifacts"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.failure_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.run_dir / "events.jsonl"
        self.decisions_path = self.run_dir / "decisions.jsonl"
        self.config_patches_path = self.run_dir / "config_patches.jsonl"

    def log_event(self, stage: str, status: str, **payload: Any) -> None:
        record = {
            "ts": utc_now(),
            "run_id": self.run_id,
            "stage": stage,
            "status": status,
            **json_safe(payload),
        }
        try:
            with self.events_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as e:
            print(f"[WARN] Failed to write event log: {e}")

    def save_json(self, filename: str, obj: Any) -> Path:
        path = self.run_dir / filename
        content = json.dumps(json_safe(obj), ensure_ascii=False, indent=2)
        safe_write_text(path, content, filename)
        return path

    def save_text(self, filename: str, content: str) -> Path:
        safe_name = sanitize_filename(filename)
        path = self.run_dir / safe_name
        safe_write_text(path, content, safe_name)
        return path

    def save_failure_sample(self, stage: str, payload: dict[str, Any]) -> Path:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        filename = f"{stage}_{ts}.json"
        path = self.failure_dir / filename
        content = json.dumps(json_safe(payload), ensure_ascii=False, indent=2)
        safe_write_text(path, content, filename)
        return path

    def save_decision(self, decision: dict[str, Any]) -> None:
        record = {"ts": utc_now(), "run_id": self.run_id, **json_safe(decision)}
        try:
            with self.decisions_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as e:
            print(f"[WARN] Failed to write decision log: {e}")

    def save_snapshot(self, index: int, node_name: str, state: dict[str, Any]) -> Path:
        safe_node = sanitize_filename(node_name)
        path = self.snapshot_dir / f"{index:03d}_{safe_node}.json"
        content = json.dumps(json_safe(state), ensure_ascii=False, indent=2)
        safe_write_text(path, content, path.name)
        return path

    def save_artifacts(self, artifacts: dict[str, Any]) -> None:
        for aid, artifact in artifacts.items():
            if not isinstance(artifact, dict):
                continue
            content = artifact.get("content")
            if not content:
                continue
            ext = ".md" if artifact.get("type") in {"report", "draft", "analysis", "markdown"} else ".txt"
            safe_name = sanitize_filename(f"{aid}{ext}")
            safe_write_text(self.artifact_dir / safe_name, str(content), safe_name)

    def save_config_patch(self, patch: dict[str, Any]) -> None:
        record = {"ts": utc_now(), "run_id": self.run_id, **json_safe(patch)}
        try:
            with self.config_patches_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as e:
            print(f"[WARN] Failed to write config patch log: {e}")
