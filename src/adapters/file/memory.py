"""File-based memory adapter — ChromaDB + BGE-M3 embeddings.

Backed by a local ChromaDB PersistentClient. Each user gets their own
subdirectory under the base data dir to prevent cross-user contamination.
For user_id="default", uses the legacy root-level path for backward compat.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.adapters.base import BaseMemory

logger = logging.getLogger(__name__)

_MODEL_NAME = "BAAI/bge-m3"


class _EmbeddingFn:
    """Lazy-loaded BGE-M3 embedding wrapper compatible with ChromaDB's EmbeddingFunction."""

    def __init__(self) -> None:
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model %s (first call only)...", _MODEL_NAME)
        self._model = SentenceTransformer(_MODEL_NAME)

    def __call__(self, input: list[str]) -> list[list[float]]:
        self._load()
        return self._model.encode(input, normalize_embeddings=True).tolist()


# One embedding model instance shared across all FileMemory instances
# (model loading takes ~2s and uses ~500MB; we never need more than one).
_shared_embedding_fn = _EmbeddingFn()


def _resolve_data_dir(user_id: str) -> Path:
    """Resolve ChromaDB storage path for a given user.

    user_id="default" → legacy root-level path (backward compat with existing data).
    Any other user_id → data/users/{user_id}/chromadb/
    """
    import json
    project_root = Path(__file__).resolve().parents[3]

    if user_id == "default":
        # Check workspace.json for project-scoped path (legacy single-user behavior)
        state_file = project_root / "workspace.json"
        if state_file.exists():
            state = json.loads(state_file.read_text(encoding="utf-8"))
            active = state.get("active")
            if active:
                return project_root / "projects" / active / "data" / "chromadb"
        return project_root / "data" / "chromadb"

    return project_root / "data" / "users" / user_id / "chromadb"


class FileMemory(BaseMemory):
    """ChromaDB-backed vector memory with user-level directory isolation."""

    def __init__(
        self,
        user_id: str = "default",
        collection: str = "pipeline",
    ) -> None:
        import chromadb
        data_dir = _resolve_data_dir(user_id)
        data_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(data_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )
        self._user_id = user_id
        self._collection_name = collection

    async def upsert(self, items: list[dict[str, Any]]) -> None:
        if not items:
            return
        ids, documents, metadatas = [], [], []
        for item in items:
            item_id = str(item.get("id", ""))
            text = str(item.get("text", ""))
            if not item_id or not text.strip():
                continue
            ids.append(item_id)
            documents.append(text)
            meta = dict(item.get("metadata") or {})
            # ChromaDB metadata values must be str/int/float/bool
            for k, v in list(meta.items()):
                if not isinstance(v, (str, int, float, bool)):
                    meta[k] = str(v)
            metadatas.append(meta)

        if not ids:
            return
        embeddings = _shared_embedding_fn(documents)
        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    async def query(
        self,
        query: str,
        top_k: int,
        scope: str | None = None,
    ) -> list[dict[str, Any]]:
        count = self._collection.count()
        if count == 0:
            return []
        top_k = min(top_k, count)
        embeddings = _shared_embedding_fn([query])
        where = {"scope": scope} if scope else None
        results = self._collection.query(
            query_embeddings=embeddings,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
            where=where,
        )
        hits: list[dict[str, Any]] = []
        for i in range(len(results["ids"][0])):
            hits.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "score": round(1.0 - results["distances"][0][i], 6),
            })
        return hits

    def count(self) -> int:
        return self._collection.count()

    def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        if not ids:
            return []
        try:
            result = self._collection.get(ids=ids, include=["documents", "metadatas"])
            return [
                {
                    "id": doc_id,
                    "text": result["documents"][i],
                    "metadata": result["metadatas"][i] if result["metadatas"] else {},
                }
                for i, doc_id in enumerate(result["ids"])
            ]
        except Exception:
            return []

    def delete(self, ids: list[str]) -> None:
        if ids:
            self._collection.delete(ids=ids)


class DualFileMemory(BaseMemory):
    """Combines pipeline + user collections for query, writes to pipeline only.

    Used by nodes that need to search across both collections but only
    upsert into the pipeline collection.
    """

    def __init__(self, user_id: str = "default") -> None:
        self._pipeline = FileMemory(user_id=user_id, collection="pipeline")
        self._user = FileMemory(user_id=user_id, collection="user")

    async def upsert(self, items: list[dict[str, Any]]) -> None:
        await self._pipeline.upsert(items)

    async def query(
        self,
        query: str,
        top_k: int,
        scope: str | None = None,
    ) -> list[dict[str, Any]]:
        # Over-fetch from both collections, merge, then trim to top_k
        fetch_k = top_k * 2
        pipeline_hits = await self._pipeline.query(query, fetch_k, scope=scope)
        user_hits = await self._user.query(query, fetch_k, scope=scope)
        merged = pipeline_hits + user_hits
        merged.sort(key=lambda x: x["score"], reverse=True)
        return merged[:top_k]

    def count(self) -> int:
        return self._pipeline.count() + self._user.count()

    def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        return self._pipeline.get_by_ids(ids)

    def pipeline(self) -> FileMemory:
        return self._pipeline

    def user(self) -> FileMemory:
        return self._user
