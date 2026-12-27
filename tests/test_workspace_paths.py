from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.workspace.paths import chroma_data_dir, project_config_path, run_log_dir


def test_workspace_paths_use_environment_overrides(tmp_path: Path) -> None:
    previous_project = os.environ.get("PROJECT_YAML")
    previous_runs = os.environ.get("RUN_LOG_DIR")
    try:
        os.environ["PROJECT_YAML"] = str(tmp_path / "custom-project.yaml")
        os.environ["RUN_LOG_DIR"] = str(tmp_path / "custom-runs")
        assert project_config_path(tmp_path) == tmp_path / "custom-project.yaml"
        assert run_log_dir(tmp_path) == tmp_path / "custom-runs"
    finally:
        if previous_project is None:
            os.environ.pop("PROJECT_YAML", None)
        else:
            os.environ["PROJECT_YAML"] = previous_project
        if previous_runs is None:
            os.environ.pop("RUN_LOG_DIR", None)
        else:
            os.environ["RUN_LOG_DIR"] = previous_runs


def test_workspace_paths_use_active_project_when_present(tmp_path: Path) -> None:
    project = tmp_path / "projects" / "alpha"
    project.mkdir(parents=True)
    (project / "project.yaml").write_text("topic: test\n", encoding="utf-8")
    (tmp_path / "workspace.json").write_text(
        json.dumps({"active": "alpha"}),
        encoding="utf-8",
    )

    assert project_config_path(tmp_path) == project / "project.yaml"
    assert run_log_dir(tmp_path) == project / "runs"
    assert chroma_data_dir(root=tmp_path) == project / "data" / "chromadb"
    assert chroma_data_dir("user-1", root=tmp_path) == (
        tmp_path / "data" / "users" / "user-1" / "chromadb"
    )


def test_workspace_paths_fall_back_on_invalid_state(tmp_path: Path) -> None:
    (tmp_path / "workspace.json").write_text("{bad json", encoding="utf-8")
    assert project_config_path(tmp_path) == tmp_path / "project.yaml"
    assert run_log_dir(tmp_path) == tmp_path / "runs"
    assert chroma_data_dir(root=tmp_path) == tmp_path / "data" / "chromadb"
