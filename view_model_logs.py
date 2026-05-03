#!/usr/bin/env python3
"""View model selection logs from a run."""

import json
import sys
from pathlib import Path


def view_model_logs(run_dir: Path) -> None:
    """Display model selection decisions from a run."""
    events_path = run_dir / "events.jsonl"
    if not events_path.exists():
        print(f"No events.jsonl found in {run_dir}")
        return

    print(f"\n{'='*80}")
    print(f"Model Selection Log: {run_dir.name}")
    print(f"{'='*80}\n")

    with events_path.open("r", encoding="utf-8") as f:
        for line in f:
            event = json.loads(line)
            stage = event.get("stage", "")

            # Meta-planner decisions
            if stage == "meta_planner_decision":
                print("📋 META-PLANNER DECISIONS")
                print(f"   Perspectives: {event.get('perspective_count', 0)}")
                print(f"   Review Angles: {event.get('review_angle_count', 0)}\n")

                for p in event.get("perspectives", []):
                    print(f"   🔍 {p['name']}")
                    print(f"      Requirements: {p['requirements']}")
                    print(f"      → Model: {p['provider']}\n")

                for a in event.get("review_angles", []):
                    print(f"   📝 {a['name']}")
                    print(f"      Requirements: {a['requirements']}")
                    print(f"      → Model: {a['provider']}\n")

            # Model selection details
            elif stage == "model_selection":
                context = event.get("context", "")
                selected = event.get("selected", "")
                requirements = event.get("requirements", {})
                scores = event.get("scores", {})

                print(f"🎯 {context or 'Stage'}")
                print(f"   Requirements: {requirements}")
                print(f"   Selected: {selected}\n")

                # Show top 3 candidates
                sorted_models = sorted(
                    scores.items(),
                    key=lambda x: x[1]["final_score"],
                    reverse=True
                )[:3]

                for model, score_info in sorted_models:
                    marker = "✓" if model == selected else " "
                    print(f"   {marker} {model}: {score_info['final_score']:.1f}")
                    print(f"      (raw: {score_info['raw_score']:.1f}, "
                          f"reliability: {score_info['reliability']:.2f})")

                    # Show breakdown for selected model
                    if model == selected:
                        breakdown = score_info.get("breakdown", {})
                        for cap, info in breakdown.items():
                            contrib = info.get("contribution", 0)
                            if contrib > 0:
                                print(f"        {cap}: {info['score']:.0f} × "
                                      f"{info['weight']:.1f} = {contrib:.1f}")
                print()

            # Stage model usage
            elif stage.endswith("_model"):
                stage_name = stage.replace("_model", "")
                provider = event.get("provider", "")
                print(f"⚙️  {stage_name}: {provider}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python view_model_logs.py <run_dir>")
        print("Example: python view_model_logs.py projects/yf/runs/run-20260327T045115Z-2738f53e")
        sys.exit(1)

    run_dir = Path(sys.argv[1])
    if not run_dir.exists():
        print(f"Run directory not found: {run_dir}")
        sys.exit(1)

    view_model_logs(run_dir)
