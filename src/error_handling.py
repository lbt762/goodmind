"""Standardized error handling utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def safe_json_loads(text: str, context: str) -> dict[str, Any]:
    """Parse JSON with standardized error handling.

    Args:
        text: JSON string to parse
        context: Context description for error message (e.g. "finalizer", "planner")

    Raises:
        ValueError: If JSON parsing fails, with context and preview
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"{context} returned invalid JSON: {e}, content: {text[:500]}"
        ) from e


def safe_write_text(path: Path, content: str, context: str) -> None:
    """Write text file with standardized error handling.

    Args:
        path: File path to write
        content: Text content
        context: Context description for warning message
    """
    try:
        path.write_text(content, encoding="utf-8")
    except OSError as e:
        print(f"[WARN] Failed to save {context}: {e}")


def safe_read_text(path: Path, context: str) -> str | None:
    """Read text file with standardized error handling.

    Args:
        path: File path to read
        context: Context description for warning message

    Returns:
        File content or None if read fails
    """
    try:
        return path.read_text(encoding="utf-8")
    except OSError as e:
        print(f"[WARN] Failed to read {context}: {e}")
        return None
