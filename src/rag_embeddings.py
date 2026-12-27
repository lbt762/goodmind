"""Shared BGE-M3 encoder for dense, sparse, and ColBERT retrieval."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from src.constants import EMBEDDING_MODEL

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer
    from torch import Tensor

logger = logging.getLogger(__name__)

_model: SentenceTransformer | None = None
_model_source: str | None = None
_model_lock = threading.Lock()
_COLBERT_HEAD = "colbert_linear.pt"
_COLBERT_TOKEN_LIMIT = 512
_COLBERT_BATCH_SIZE = 8
_COLBERT_CACHE_SIZE = 256


def get_embedding_model() -> SentenceTransformer:
    global _model, _model_source
    with _model_lock:
        if _model is None:
            from huggingface_hub import snapshot_download
            from huggingface_hub.constants import HF_HUB_OFFLINE
            from sentence_transformers import SentenceTransformer

            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            logger.info("Loading RAG embedding model %s", EMBEDDING_MODEL)
            source = EMBEDDING_MODEL
            if HF_HUB_OFFLINE and not Path(source).is_dir():
                source = snapshot_download(source, local_files_only=True)
            _model = SentenceTransformer(source)
            _model_source = source
        return _model


def embed_dense(texts: list[str]) -> list[list[float]]:
    return get_embedding_model().encode(texts, normalize_embeddings=True).tolist()


def _checkpoint_revision(model: SentenceTransformer) -> str | None:
    from huggingface_hub import try_to_load_from_cache

    revision = getattr(model[0].auto_model.config, "_commit_hash", None)
    source = _model_source or EMBEDDING_MODEL
    if revision or Path(source).is_dir():
        return revision or Path(source).name
    config = try_to_load_from_cache(source, "config.json")
    return Path(config).parent.name if isinstance(config, str) else None


def _load_projection(model: SentenceTransformer, filename: str):
    import torch
    from huggingface_hub import hf_hub_download

    encoder = model[0].auto_model
    model_path = Path(_model_source or EMBEDDING_MODEL)
    weights = model_path / filename if model_path.is_dir() else hf_hub_download(
        EMBEDDING_MODEL, filename, revision=_checkpoint_revision(model),
    )
    state = torch.load(weights, map_location="cpu", weights_only=True)
    output_size, input_size = state["weight"].shape
    layer = torch.nn.Linear(input_size, output_size).to(device=model.device, dtype=encoder.dtype)
    layer.load_state_dict(state)
    return layer.eval()


_SPARSE_TOKEN_LIMIT = 512
_SPARSE_BATCH_SIZE = 8


def sparse_revision() -> str:
    revision = _checkpoint_revision(get_embedding_model()) or EMBEDDING_MODEL
    return f"bge-m3/{revision}/sparse/{_SPARSE_TOKEN_LIMIT}"


@lru_cache(maxsize=1)
def _sparse_projection(revision: str):
    return _load_projection(get_embedding_model(), "sparse_linear.pt")


def embed_sparse(texts: list[str]) -> list[dict[int, float]]:
    """Apply BGE-M3's learned lexical head and keep the largest weight per token."""
    import torch

    model = get_embedding_model()
    encoder = model[0].auto_model
    tokenizer = model.tokenizer
    projection = _sparse_projection(sparse_revision())
    special = {tokenizer.cls_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id, tokenizer.unk_token_id}
    results = []
    with torch.inference_mode():
        for start in range(0, len(texts), _SPARSE_BATCH_SIZE):
            inputs = tokenizer(
                texts[start:start + _SPARSE_BATCH_SIZE], padding=True,
                truncation=True, max_length=_SPARSE_TOKEN_LIMIT, return_tensors="pt",
            ).to(model.device)
            hidden = encoder(**inputs).last_hidden_state
            weights = torch.relu(projection(hidden)).squeeze(-1).tolist()
            for tokens, row in zip(inputs["input_ids"].tolist(), weights, strict=True):
                entries: dict[int, float] = {}
                for token, weight in zip(tokens, row, strict=True):
                    if token not in special and weight > entries.get(token, 0):
                        entries[token] = weight
                results.append(entries)
    return results


class ColBERTReranker:
    """Score query tokens against cached passage tokens with BGE-M3 MaxSim."""

    def __init__(self) -> None:
        model = get_embedding_model()
        self._encoder = model[0].auto_model
        self._tokenizer = model.tokenizer
        self._device = model.device
        self._projection = _load_projection(model, _COLBERT_HEAD)
        self._cache: OrderedDict[bytes, Tensor] = OrderedDict()
        self._lock = threading.Lock()

    def _encode(self, texts: list[str]) -> list[Tensor]:
        from torch.nn.functional import normalize

        vectors = []
        for start in range(0, len(texts), _COLBERT_BATCH_SIZE):
            inputs = self._tokenizer(
                texts[start:start + _COLBERT_BATCH_SIZE], padding=True,
                truncation=True, max_length=_COLBERT_TOKEN_LIMIT, return_tensors="pt",
            ).to(self._device)
            hidden = self._encoder(**inputs).last_hidden_state
            # The BGE-M3 projection excludes CLS and scores only non-padding tokens.
            projected = normalize(self._projection(hidden[:, 1:]), dim=-1)
            masks = inputs["attention_mask"][:, 1:].bool()
            vectors.extend(row[mask] for row, mask in zip(projected, masks, strict=True))
        return vectors

    def score(self, query: str, passages: list[str]) -> list[float]:
        import torch

        if not passages:
            return []
        keys = [hashlib.sha256(text.encode("utf-8")).digest() for text in passages]
        with self._lock, torch.inference_mode():
            missing = {key: text for key, text in zip(keys, passages, strict=True) if key not in self._cache}
            vectors = {key: self._cache[key] for key in keys if key in self._cache}
            if missing:
                encoded = self._encode(list(missing.values()))
                for key, vector in zip(missing, encoded, strict=True):
                    vectors[key] = vector.to(device="cpu", dtype=torch.float16)
            for key, vector in vectors.items():
                self._cache[key] = vector
                self._cache.move_to_end(key)
            while len(self._cache) > _COLBERT_CACHE_SIZE:
                self._cache.popitem(last=False)

            query_vectors = self._encode([query])[0].float()
            similarities = [
                (query_vectors @ vectors[key].to(device=self._device, dtype=torch.float32).T)
                .amax(dim=-1).mean()
                for key in keys
            ]
            return torch.stack(similarities).tolist()
