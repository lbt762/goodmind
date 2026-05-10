"""Download embedding models to local cache."""

from __future__ import annotations

import logging

from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODELS = [
    "BAAI/bge-m3",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
]

for model_name in MODELS:
    logger.info("Downloading %s...", model_name)
    try:
        SentenceTransformer(model_name)
        logger.info("[OK] %s cached successfully", model_name)
    except Exception as exc:
        logger.error("[FAIL] Failed to download %s: %s", model_name, exc)
