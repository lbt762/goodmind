"""Download embedding models to local cache."""
import logging
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODELS = [
    "BAAI/bge-m3",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
]

for model_name in MODELS:
    logger.info(f"Downloading {model_name}...")
    try:
        model = SentenceTransformer(model_name)
        logger.info(f"✓ {model_name} cached successfully")
    except Exception as e:
        logger.error(f"✗ Failed to download {model_name}: {e}")
