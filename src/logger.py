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
        self.private_cot_dir = self.run_dir / "private_cot"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.failure_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.private_cot_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.run_dir / "events.jsonl"
        self.decisions_path = self.run_dir / "decisions.jsonl"
        self.config_patches_path = self.run_dir / "config_patches.jsonl"
        self.model_writes_path = self.run_dir / "model_writes.jsonl"
        self.evidence_highlights_path = self.run_dir / "evidence_highlights.jsonl"
        self.attribution_audit_path = self.run_dir / "attribution_audit.jsonl"
        self.private_cot_manifest_path = self.private_cot_dir / "manifest.jsonl"

    def log_event(
        self,
        event_stage: str | None = None,
        event_status: str | None = None,
        **payload: Any,
    ) -> None:
        """Append one event without allowing diagnostic payloads to crash logging.

        Older callers use positional ``(stage, status)`` arguments while newer
        helpers sometimes pass them by keyword.  Naming the formal parameters
        ``event_stage``/``event_status`` lets both forms coexist and, more
        importantly, prevents a payload containing a reserved ``stage`` or
        ``status`` key from raising ``got multiple values`` and masking the
        original pipeline error.  When a positional event already has a
        payload with one of those keys, retain it under ``*_name`` for
        diagnostics instead of dropping it.
        """
        if event_stage is None:
            event_stage = str(payload.pop("stage", "unknown") or "unknown")
        elif "stage" in payload:
            payload.setdefault("stage_name", payload.pop("stage"))
        if event_status is None:
            event_status = str(payload.pop("status", "info") or "info")
        elif "status" in payload:
            payload.setdefault("status_name", payload.pop("status"))
        record = {
            "ts": utc_now(),
            "run_id": self.run_id,
            "stage": str(event_stage),
            "status": str(event_status),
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

    def save_private_cot(self, record: dict[str, Any]) -> Path:
        """Persist private CoT outside the shared workspace event stream."""
        safe_record = {"ts": utc_now(), "run_id": self.run_id, **json_safe(record)}
        stage = sanitize_filename(str(safe_record.get("stage") or "agent"))
        agent = sanitize_filename(str(safe_record.get("agent") or "agent"))
        digest = str(safe_record.get("input_digest") or uuid.uuid4().hex[:8])
        filename = f"{stage}_{agent}_{digest}.json"
        path = self.private_cot_dir / filename
        safe_write_text(
            path,
            json.dumps(safe_record, ensure_ascii=False, indent=2),
            filename,
        )
        manifest = {
            "ts": safe_record["ts"],
            "run_id": self.run_id,
            "stage": safe_record.get("stage", ""),
            "agent": safe_record.get("agent", ""),
            "workspace_version": safe_record.get("workspace_version", 0),
            "input_digest": safe_record.get("input_digest", ""),
            "path": str(path),
            "warnings": safe_record.get("warnings", []),
        }
        try:
            with self.private_cot_manifest_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(manifest, ensure_ascii=False) + "\n")
        except OSError as e:
            print(f"[WARN] Failed to write private CoT manifest: {e}")
        return path

    def save_model_write(self, record: dict[str, Any]) -> None:
        """Append a model-to-workspace write trace record."""
        safe_record = {"ts": utc_now(), "run_id": self.run_id, **json_safe(record)}
        try:
            with self.model_writes_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(safe_record, ensure_ascii=False) + "\n")
        except OSError as e:
            print(f"[WARN] Failed to write model write trace: {e}")

    def save_evidence_highlights(self, record: dict[str, Any]) -> None:
        """Append transient evidence-highlight selection diagnostics."""
        safe_record = {"ts": utc_now(), "run_id": self.run_id, **json_safe(record)}
        try:
            with self.evidence_highlights_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(safe_record, ensure_ascii=False) + "\n")
        except OSError as e:
            print(f"[WARN] Failed to write evidence highlight trace: {e}")

    def save_attribution_audit(self, record: dict[str, Any]) -> None:
        """Append public actor-observer attribution diagnostics."""
        safe_record = {"ts": utc_now(), "run_id": self.run_id, **json_safe(record)}
        try:
            with self.attribution_audit_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(safe_record, ensure_ascii=False) + "\n")
        except OSError as e:
            print(f"[WARN] Failed to write attribution audit trace: {e}")
