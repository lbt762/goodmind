import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# LLM provider defaults
# ---------------------------------------------------------------------------
DEFAULT_OPENAI_API_KEY = ""  # Must be set via environment variable
DEFAULT_OPENAI_BASE_URL = ""  # Must be set via environment variable
DEFAULT_OPENAI_MODEL = "gpt-5.3"

DEFAULT_GEMINI_MODEL = "gemini-3-pro-preview"
DEFAULT_GEMINI_FALLBACK_MODELS = ("gemini-3-pro-preview", "gemini-3-flash-preview")
GEMINI_FALLBACKS_ENV = "GEMINI_MODEL_FALLBACKS"

DEFAULT_CLAUDE_MODEL = "claude-opus-4-6"

DEFAULT_GROK_MODEL = "grok-4.20-beta"
DEFAULT_GROK_SEARCH_MODEL = "grok-4.20-beta"

# ---------------------------------------------------------------------------
# Research defaults (project.yaml is the source of truth; .env can override)
# ---------------------------------------------------------------------------
from src.project import load_project_config as _load_project  # noqa: E402

_project = _load_project()

DEFAULT_RESEARCH_TOPIC = os.getenv("RESEARCH_TOPIC", _project["topic"])
DEFAULT_RESEARCH_CONSTRAINTS = os.getenv("RESEARCH_CONSTRAINTS", _project["constraints"])
DEFAULT_RESEARCH_DIRECTION = os.getenv(
    "RESEARCH_DIRECTION", _project.get("default_direction", ""),
)

RESEARCH_DIRECTION_CATALOG: dict[str, dict[str, str]] = _project.get("directions", {})

# ---------------------------------------------------------------------------
# Paths & tuning
# ---------------------------------------------------------------------------
def _resolve_run_log_dir() -> Path:
    env = os.getenv("RUN_LOG_DIR")
    if env:
        return Path(env)
    import json
    state_file = Path("workspace.json")
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
            active = state.get("active")
            if active:
                return Path("projects") / active / "runs"
        except (json.JSONDecodeError, OSError):
            pass
    return Path("runs")


DEFAULT_RUN_LOG_DIR = _resolve_run_log_dir()
URL_CHECK_TIMEOUT_SECONDS = float(os.getenv("URL_CHECK_TIMEOUT_SECONDS", "8"))
URL_CHECK_PROBE_MULTIPLIER = int(os.getenv("URL_CHECK_PROBE_MULTIPLIER", "3"))


# ---------------------------------------------------------------------------
# Direction helpers
# ---------------------------------------------------------------------------
def get_research_direction_config(direction: str | None = None) -> dict[str, str]:
    key = (direction or DEFAULT_RESEARCH_DIRECTION).strip().lower()
    if key not in RESEARCH_DIRECTION_CATALOG:
        key = _project.get("default_direction", "")
    return {"key": key, **RESEARCH_DIRECTION_CATALOG[key]}


def build_direction_context(direction_cfg: dict[str, str]) -> str:
    return (
        f"Direction key: {direction_cfg['key']}\n"
        f"Direction title: {direction_cfg['title']}\n"
        f"Primary objective: {direction_cfg['objective']}\n"
        f"Interference factors: {direction_cfg['factors']}\n"
        f"Core hypotheses: {direction_cfg['hypotheses']}\n"
        f"Key metrics: {direction_cfg['metrics']}"
    )
