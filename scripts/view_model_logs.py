#!/usr/bin/env python3
"""View model selection logs from a run."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _score_value(score_info: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(score_info.get(key, default))
    except (TypeError, ValueError):
        return default


def view_model_logs(run_dir: Path) -> None:
    """Display model selection decisions from a run."""
    events_path = run_dir / "events.jsonl"
    if not events_path.exists():
        print(f"No events.jsonl found in {run_dir}")
        return

    print(f"\n{'=' * 80}")
    print(f"Model Selection Log: {run_dir.name}")
    print(f"{'=' * 80}\n")

    with events_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            event = json.loads(line)
            stage = str(event.get("stage", ""))

            if stage == "meta_planner_decision":
                print("[META] META-PLANNER DECISIONS")
                print(f"   Perspectives: {event.get('perspective_count', 0)}")
                print(f"   Review Angles: {event.get('review_angle_count', 0)}\n")

                for perspective in event.get("perspectives", []) or []:
                    print(f"   [PERSPECTIVE] {perspective.get('name', '')}")
                    print(f"      Requirements: {perspective.get('requirements', {})}")
                    print(f"      Model: {perspective.get('provider', '')}\n")

                for angle in event.get("review_angles", []) or []:
                    print(f"   [REVIEW] {angle.get('name', '')}")
                    print(f"      Requirements: {angle.get('requirements', {})}")
                    print(f"      Model: {angle.get('provider', '')}\n")

            elif stage == "model_selection":
                context = event.get("context", "")
                selected = event.get("selected", "")
                requirements = event.get("requirements", {})
                scores = event.get("scores", {}) or {}

                print(f"[SELECT] {context or 'Stage'}")
                print(f"   Requirements: {requirements}")
                print(f"   Selected: {selected}\n")

                sorted_models = sorted(
                    scores.items(),
                    key=lambda item: _score_value(item[1], "final_score"),
                    reverse=True,
                )[:3]

                for model, score_info in sorted_models:
                    marker = "[OK]" if model == selected else "    "
                    print(f"   {marker} {model}: {_score_value(score_info, 'final_score'):.1f}")
                    print(
                        f"      (raw: {_score_value(score_info, 'raw_score'):.1f}, "
                        f"reliability: {_score_value(score_info, 'reliability'):.2f})"
                    )

                    if model == selected:
                        breakdown = score_info.get("breakdown", {}) or {}
                        for capability, info in breakdown.items():
                            contribution = _score_value(info, "contribution")
                            if contribution > 0:
                                print(
                                    f"        {capability}: {_score_value(info, 'score'):.0f} x "
                                    f"{_score_value(info, 'weight'):.1f} = {contribution:.1f}"
                                )
                print()

            elif stage.endswith("_model"):
                stage_name = stage.replace("_model", "")
                provider = event.get("provider", "")
                print(f"[MODEL] {stage_name}: {provider}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/view_model_logs.py <run_dir>")
        print("Example: python scripts/view_model_logs.py projects/yf/runs/run-20260327T045115Z-2738f53e")
        sys.exit(1)

    run_dir = Path(sys.argv[1])
    if not run_dir.exists():
        print(f"Run directory not found: {run_dir}")
        sys.exit(1)

    view_model_logs(run_dir)
