"""Optional local Tesseract OCR for image text."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess

logger = logging.getLogger(__name__)


def ocr_image(image: bytes, *, sparse: bool = False) -> str:
    executable = shutil.which("tesseract")
    if not executable:
        return ""
    languages = os.getenv("DOCUMENT_OCR_LANGUAGES", "eng")
    try:
        result = subprocess.run(
            [executable, "stdin", "stdout", "-l", languages, "--psm", "11" if sparse else "3"],
            input=image, capture_output=True, timeout=20, check=True,
        )
        return result.stdout.decode("utf-8", errors="replace").strip()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Document OCR failed: %s", exc)
        return ""
