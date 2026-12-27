from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adapters.experience_common import analyze_run, min_evidence_for_quality, provider_reliability


def test_shared_experience_analysis_covers_thin_and_failure_cases() -> None:
    runs = [
        {
            "run_id": "prior-1",
            "success": True,
            "evidence_count": 20,
            "report_quality": [{"is_thin": False}],
        },
        {
            "run_id": "prior-2",
            "success": True,
            "evidence_count": 30,
            "report_quality": [{"is_thin": False}],
        },
        {
            "run_id": "target",
            "success": False,
            "error": "no final_plan",
            "evidence_count": 10,
            "report_quality": [
                {
                    "is_thin": True,
                    "word_count": 120,
                    "provider": "weak",
                    "perspective": "Risk",
                }
            ],
        },
    ]

    suggestions = analyze_run(runs, run_id="target", recent_provider_failures=[])
    assert any("Evidence count" in item for item in suggestions)
    assert any("reports flagged thin" in item for item in suggestions)
    assert any("no final_plan" in item for item in suggestions)
    assert any("weak" in item and "Risk" in item for item in suggestions)


def test_shared_experience_prioritizes_max_iterations_failure() -> None:
    runs = [
        {
            "run_id": "prior-1",
            "success": True,
            "evidence_count": 80,
            "report_quality": [{"is_thin": False}],
        },
        {
            "run_id": "prior-2",
            "success": True,
            "evidence_count": 70,
            "report_quality": [{"is_thin": False}],
        },
        {
            "run_id": "target",
            "success": False,
            "error": "no final_plan:max_iterations",
            "evidence_count": 45,
            "report_quality": [{"is_thin": False}],
        },
    ]

    suggestions = analyze_run(runs, run_id="target", recent_provider_failures=[])
    assert suggestions[0].startswith("Run failed: no final_plan because max_iterations")
    assert not any(item.startswith("Evidence count") for item in suggestions)


def test_shared_experience_explains_missing_primary_source() -> None:
    runs = [
        {
            "run_id": "prior-1",
            "success": True,
            "evidence_count": 80,
            "report_quality": [],
        },
        {
            "run_id": "prior-2",
            "success": True,
            "evidence_count": 70,
            "report_quality": [],
        },
        {
            "run_id": "target",
            "success": False,
            "error": "no final_plan:missing_primary_source",
            "evidence_count": 2,
            "report_quality": [],
        },
    ]

    suggestions = analyze_run(
        runs,
        run_id="target",
        recent_provider_failures=[{"provider": "unrelated"}],
    )
    assert suggestions == [
        "Run failed: the required primary source was not ingested. Import the "
        "target document with ingest.py --file, then start a fresh run."
    ]


def test_shared_experience_explains_revision_budget_exhaustion() -> None:
    runs = [
        {
            "run_id": "prior-1",
            "success": True,
            "evidence_count": 80,
            "report_quality": [],
        },
        {
            "run_id": "prior-2",
            "success": True,
            "evidence_count": 70,
            "report_quality": [],
        },
        {
            "run_id": "target",
            "success": False,
            "error": "no final_plan:draft_revision_budget_exhausted",
            "evidence_count": 8,
            "report_quality": [],
        },
    ]

    suggestions = analyze_run(
        runs,
        run_id="target",
        recent_provider_failures=[{"provider": "unrelated"}],
    )
    assert len(suggestions) == 1
    assert "draft revision budget was exhausted" in suggestions[0]
    assert "provider" not in suggestions[0].lower()
    assert not any(item.startswith("Evidence count") for item in suggestions)


def test_shared_experience_reliability_and_evidence_rules() -> None:
    now = time.time()
    assert provider_reliability([{"provider": "p", "timestamp": now}], provider="p", now=now) < 1.0
    assert provider_reliability([{"provider": "p", "timestamp": now - 90000}], provider="p", now=now) == 1.0
    assert min_evidence_for_quality([
        {"evidence_count": 2},
        {"evidence_count": 5},
        {"evidence_count": 9},
        {"evidence_count": 12},
    ]) == 12


def test_shared_experience_uses_latest_resumed_run_record() -> None:
    runs = [
        {
            "run_id": "resumed",
            "timestamp": 10,
            "success": False,
            "error": "no final_plan:pipeline_error",
            "evidence_count": 10,
            "report_quality": [],
        },
        {
            "run_id": "prior-1",
            "timestamp": 20,
            "success": True,
            "evidence_count": 30,
            "report_quality": [],
        },
        {
            "run_id": "prior-2",
            "timestamp": 21,
            "success": True,
            "evidence_count": 30,
            "report_quality": [],
        },
        {
            "run_id": "resumed",
            "timestamp": 30,
            "success": False,
            "error": "no final_plan:review_budget_exhausted",
            "evidence_count": 10,
            "report_quality": [],
        },
    ]
    suggestions = analyze_run(runs, run_id="resumed", recent_provider_failures=[])
    assert suggestions
    assert "review_budget_exhausted" in suggestions[0]
    assert "pipeline_error" not in suggestions[0]


if __name__ == "__main__":
    test_shared_experience_analysis_covers_thin_and_failure_cases()
    test_shared_experience_prioritizes_max_iterations_failure()
    test_shared_experience_explains_missing_primary_source()
    test_shared_experience_explains_revision_budget_exhaustion()
    test_shared_experience_reliability_and_evidence_rules()
    test_shared_experience_uses_latest_resumed_run_record()
    print("Experience analysis tests passed")
