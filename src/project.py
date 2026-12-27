"""Loads project.yaml + prompts.yaml — full pipeline configuration."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import yaml

from src.workspace.paths import project_config_path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PROMPTS_PATH = _PROJECT_ROOT / "prompts.yaml"

_cache: dict[str, Any] | None = None
_lock = threading.Lock()

_DEFAULT_ROLE_CONFIGS: dict[str, dict[str, Any]] = {
    "deep_analyst": {
        "system": (
            "You are a senior research analyst. Cross-reference evidence and "
            "reports, identify contradictions, gaps, dependencies, and "
            "decision-critical synthesis. Cite evidence IDs when available."
        ),
        "analysis_aspects": [
            "Evidence-supported convergences across reports",
            "Contradictions, unsupported claims, and weak assumptions",
            "Cross-perspective dependencies and trade-offs",
            "Decision implications and remaining risks",
        ],
    },
    "planner": {
        "system": (
            "You are an expert research planner. Convert evidence, reports, "
            "and critiques into a detailed, well-grounded draft with inline "
            "[E###] citations for factual claims."
        ),
    },
    "verifier": {
        "system": (
            "You are a strict claim verifier. Check draft claims against the "
            "provided evidence and mark unsupported factual claims clearly."
        ),
    },
    "finalizer": {
        "system": (
            "You are a final report compiler. Convert the draft into the "
            "requested structured JSON without compressing analysis, and "
            "preserve body-native [E###] citations."
        ),
        "content_scope": (
            "Preserve the draft's full analytical scope and caveat unresolved "
            "verification issues instead of inventing support."
        ),
    },
    "markdown_writer": {
        "system": (
            "You are a professional technical editor. Render structured "
            "research output as clear, polished Markdown while preserving "
            "citations and factual caveats."
        ),
    },
    "technical_reviewer": {
        "system": (
            "You are a technical reviewer. Identify correctness, feasibility, "
            "architecture, and evidence-grounding issues."
        ),
    },
    "product_reviewer": {
        "system": (
            "You are a product reviewer. Identify user value, prioritization, "
            "adoption, risk, and operational gaps."
        ),
    },
}


def _resolve_config_path() -> Path:
    """Resolve project.yaml path: workspace project or root-level."""
    return project_config_path(_PROJECT_ROOT)


def load_project_config() -> dict[str, Any]:
    """Load and cache project.yaml + prompts.yaml merged config."""
    global _cache
    if _cache is None:
        with _lock:
            if _cache is None:
                config_path = _resolve_config_path()
                try:
                    with open(config_path, encoding="utf-8") as f:
                        loaded = yaml.safe_load(f) or {}
                        # A syntactically valid YAML document can still have
                        # a scalar/list root.  Treat that as an empty sparse
                        # project so module import and the CLI retain their
                        # deterministic fallbacks instead of failing later
                        # on ``config.get(...)``.
                        _cache = dict(loaded) if isinstance(loaded, dict) else {}
                except FileNotFoundError:
                    raise FileNotFoundError(f"project.yaml not found at {config_path}")
                except yaml.YAMLError as e:
                    raise ValueError(f"Invalid YAML in {config_path}: {e}")
                if _PROMPTS_PATH.exists():
                    try:
                        with open(_PROMPTS_PATH, encoding="utf-8") as f:
                            prompts_data = yaml.safe_load(f)
                    except yaml.YAMLError as e:
                        raise ValueError(f"Invalid YAML in {_PROMPTS_PATH}: {e}")
                    if isinstance(prompts_data, dict) and "prompts" in prompts_data:
                        prompt_values = prompts_data["prompts"]
                        if isinstance(prompt_values, dict):
                            _cache["prompts"] = prompt_values
    return _cache


def get_role_config(role: str) -> dict[str, Any]:
    """Return role config, falling back to built-in defaults for sparse projects."""
    try:
        project = load_project_config()
    except (OSError, ValueError, TypeError):
        # Role defaults are also used at module import time by graph nodes. A
        # missing/temporarily invalid project file should not prevent the CLI
        # from starting and writing diagnostics.
        project = {}
    roles = project.get("roles") or {}
    roles = roles if isinstance(roles, dict) else {}
    configured = roles.get(role) or {}
    configured = configured if isinstance(configured, dict) else {}
    defaults = _DEFAULT_ROLE_CONFIGS.get(role) or {
        "system": (
            "You are a rigorous research agent. Follow the stage prompt, use "
            "the provided evidence, and avoid unsupported factual claims."
        ),
    }
    merged = {**defaults, **configured}
    if not merged.get("system"):
        merged["system"] = defaults["system"]
    return merged


def get_prompt(name: str) -> str:
    """Load a prompt template from prompts.yaml."""
    try:
        project = load_project_config()
    except (OSError, ValueError, TypeError):
        project = {}
    prompts = project.get("prompts") or {}
    if isinstance(prompts, dict):
        value = prompts.get(name)
        if isinstance(value, str) and value.strip():
            return value
    # Keep a sparse/new project runnable even when prompts.yaml has not been
    # copied yet.  Stages still receive their structured state and can use
    # their deterministic fallback if the generic request is not sufficient.
    return (
        f"Complete the {name} research stage using the supplied workspace data. "
        "Return only the requested reader-facing result."
    )
