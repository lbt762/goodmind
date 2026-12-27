"""File-based memory adapter — ChromaDB + BGE-M3 embeddings.

Backed by a local ChromaDB PersistentClient. Each user gets their own
subdirectory under the base data dir to prevent cross-user contamination.
For user_id="default", uses the legacy root-level path for backward compat.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from src.adapters.base import BaseMemory, normalize_upsert_items
from src.chunk_neighbors import (
    chunk_position, legacy_neighbor_sources, match_collection_hits, select_neighbors, structured_neighbor_ids,
)
from src.document_fingerprints import chroma_document_fingerprints
from src.rag_embeddings import embed_dense as _shared_embedding_fn
from src.rag_hybrid import HybridIndex
from src.utils import rrf_fusion
from src.workspace.paths import PROJECT_ROOT, chroma_data_dir

logger = logging.getLogger(__name__)


def _resolve_data_dir(user_id: str) -> Path:
    """Resolve ChromaDB storage path for a given user.

    user_id="default" → legacy root-level path (backward compat with existing data).
    Any other user_id → data/users/{user_id}/chromadb/
    """
    return chroma_data_dir(user_id, root=PROJECT_ROOT)


class FileMemory(BaseMemory):
    """ChromaDB-backed vector memory with user-level directory isolation."""

    def __init__(
        self,
        user_id: str = "default",
        collection: str = "pipeline",
        *,
        data_dir: Path | None = None,
    ) -> None:
        import chromadb
        data_dir = data_dir or _resolve_data_dir(user_id)
        data_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(data_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )
        self._user_id = user_id
        self._collection_name = collection
        self._unhealthy = False
        self._health_error = ""

    async def upsert(self, items: list[dict[str, Any]]) -> None:
        if self._unhealthy:
            return
        items = normalize_upsert_items(items)
        if not items:
            return
        ids, documents, metadatas = [], [], []
        for item in items:
            item_id = item["id"]
            text = item["text"]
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
        try:
            embeddings = _shared_embedding_fn(documents)
            self._collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        except Exception as exc:
            self._mark_unhealthy(exc)

    async def query(
        self,
        query: str,
        top_k: int,
        scope: str | None = None,
    ) -> list[dict[str, Any]]:
        where = {"scope": scope} if scope else None
        return await self._query_where(query, top_k, where=where)

    async def query_user_imports(
        self,
        query: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Query only documents explicitly imported by the user."""
        return await self._query_where(
            query,
            top_k,
            where={"kind": "user_import"},
        )

    async def _query_where(
        self,
        query: str,
        top_k: int,
        *,
        where: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        if self._unhealthy:
            return []
        try:
            top_k = max(1, int(top_k))
        except (TypeError, ValueError):
            top_k = 5
        try:
            count = self._collection.count()
            if count == 0:
                return []
            top_k = min(top_k, count)
            embeddings = _shared_embedding_fn([query])
            results = self._collection.query(
                query_embeddings=embeddings,
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
                where=where,
            )
        except Exception as exc:
            # A partially written HNSW index (or a locked/corrupt local
            # collection) should disable this optional memory instance for the
            # remainder of the run, rather than failing every report worker.
            self._mark_unhealthy(exc)
            return []
        try:
            ids = results.get("ids") or [[]]
            documents = results.get("documents") or [[]]
            metadatas = results.get("metadatas") or [[]]
            distances = results.get("distances") or [[]]
            row_ids = ids[0] if ids else []
            row_docs = documents[0] if documents else []
            row_meta = metadatas[0] if metadatas else []
            row_dist = distances[0] if distances else []
            hits: list[dict[str, Any]] = []
            for i in range(len(row_ids)):
                try:
                    distance = float(row_dist[i] if i < len(row_dist) else 1.0)
                except (TypeError, ValueError):
                    distance = 1.0
                hits.append({
                    "id": str(row_ids[i] or ""),
                    "text": str(row_docs[i] if i < len(row_docs) else "" or ""),
                    "metadata": (
                        row_meta[i]
                        if i < len(row_meta) and isinstance(row_meta[i], dict)
                        else {}
                    ),
                    "score": round(1.0 - distance, 6),
                })
            return hits
        except Exception as exc:
            self._mark_unhealthy(exc)
            return []

    def count(self) -> int:
        if self._unhealthy:
            return 0
        try:
            return self._collection.count()
        except Exception as exc:
            self._mark_unhealthy(exc)
            return 0

    def document_fingerprints(self, group: str) -> list[str]:
        if self._unhealthy:
            return []
        return chroma_document_fingerprints(self._collection, group)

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

    def list_documents(self) -> list[dict[str, Any]]:
        return _chroma_documents(self._collection.get(include=["documents", "metadatas"]))

    async def get_adjacent_chunks(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return await asyncio.to_thread(chroma_adjacent_chunks, self._collection, hits)

    def delete(self, ids: list[str]) -> None:
        if ids and not self._unhealthy:
            try:
                self._collection.delete(ids=ids)
            except Exception as exc:
                self._mark_unhealthy(exc)

    def _mark_unhealthy(self, exc: Exception) -> None:
        if self._unhealthy:
            return
        self._unhealthy = True
        self._health_error = f"{type(exc).__name__}: {exc}"[:500]
        logger.warning(
            "Disabling Chroma collection %s for this process after error: %s",
            self._collection_name,
            self._health_error,
        )


def _chroma_documents(result) -> list[dict[str, Any]]:
    metadatas = result["metadatas"] or [{} for _ in result["ids"]]
    return [
        {"id": chunk_id, "text": text, "metadata": metadata or {}}
        for chunk_id, text, metadata in zip(result["ids"], result["documents"], metadatas, strict=True)
        if isinstance(text, str) and text.strip()
    ]


def chroma_adjacent_chunks(collection, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ids = structured_neighbor_ids(hits)
    sources = legacy_neighbor_sources(hits)
    include = ["documents", "metadatas"]
    candidates = _chroma_documents(collection.get(ids=ids, include=include)) if ids else []
    if sources:
        legacy = collection.get(
            where={"$and": [{"kind": "user_import"}, {"source": {"$in": sources}}]},
            include=include,
        )
        candidates.extend(_chroma_documents(legacy))
    return select_neighbors(hits, candidates)


def adjacent_chunks_across_chroma_collections(collections, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seeds = [hit for hit in hits if hit.get("id") and chunk_position(hit) is not None]
    if not seeds:
        return []
    ids = list(dict.fromkeys(hit["id"] for hit in seeds))
    stored = [
        _chroma_documents(collection.get(ids=ids, include=["documents", "metadatas"]))
        for collection in collections
    ]
    grouped = match_collection_hits(seeds, stored)
    return [
        neighbor for collection, matches in zip(collections, grouped, strict=True)
        for neighbor in chroma_adjacent_chunks(collection, matches)
    ]


class DualFileMemory(BaseMemory):
    """Combines pipeline + user collections for query, writes to pipeline only.

    Used by nodes that need to search across both collections but only
    upsert into the pipeline collection.
    """

    def __init__(self, user_id: str = "default") -> None:
        data_dir = _resolve_data_dir(user_id)
        self._pipeline = FileMemory(user_id=user_id, collection="pipeline", data_dir=data_dir)
        self._user = FileMemory(user_id=user_id, collection="user", data_dir=data_dir)
        self._hybrid = HybridIndex(data_dir)

    async def upsert(self, items: list[dict[str, Any]]) -> None:
        await self._pipeline.upsert(items)

    def embed_document_units(self, texts: list[str]) -> list[list[float]]:
        return _shared_embedding_fn(texts)

    async def document_fingerprints(self, group: str) -> list[str]:
        return self._pipeline.document_fingerprints(group) + self._user.document_fingerprints(group)

    async def query(
        self,
        query: str,
        top_k: int,
        scope: str | None = None,
    ) -> list[dict[str, Any]]:
        try:
            top_k = max(1, int(top_k))
        except (TypeError, ValueError):
            top_k = 5
        # Over-fetch from both collections, merge, then trim to top_k
        fetch_k = top_k * 2
        pipeline_hits = await self._pipeline.query(query, fetch_k, scope=scope)
        user_hits = await self._user.query(query, fetch_k, scope=scope)
        merged = [
            item for item in [*(pipeline_hits or []), *(user_hits or [])]
            if isinstance(item, dict)
        ]
        def _score(item: dict[str, Any]) -> float:
            try:
                value = float(item.get("score", 0) or 0)
                return value if value == value else 0.0
            except (TypeError, ValueError):
                return 0.0
        merged.sort(key=_score, reverse=True)
        return merged[:top_k]

    def _hybrid_documents(self) -> dict[tuple[str, str], dict[str, Any]]:
        return {
            (collection, hit["id"]): hit
            for collection, memory in (("pipeline", self._pipeline), ("user", self._user))
            for hit in memory.list_documents()
        }

    def prepare_hybrid_index(self) -> int:
        return self._hybrid.prepare(self._hybrid_documents())

    def _lexical_candidates(self, queries: list[str], limit: int) -> list[list[dict[str, Any]]]:
        return self._hybrid.search(self._hybrid_documents(), queries, limit)

    async def query_candidates(self, queries: list[str], limit_per_query: int) -> list[dict[str, Any]]:
        dense = [await self.query(query, limit_per_query) for query in queries]
        try:
            lexical = await asyncio.to_thread(self._lexical_candidates, queries, limit_per_query)
        except Exception as exc:
            logger.warning("RAG lexical indexes unavailable; retaining dense candidates: %s", exc)
            lexical = []
        if not any(lexical):
            return [hit for ranked in dense for hit in ranked]

        # Each route contributes at most one vote per chunk. Keep the original reranking budget.
        rankings = []
        for ranked in [*dense, *lexical]:
            unique = {}
            for hit in ranked:
                unique.setdefault(hit["id"], hit)
            rankings.append(list(unique.values()))
        fused = rrf_fusion(rankings, key="id")[:limit_per_query * len(queries)]
        for hit in fused:
            hit["score"] = hit.pop("rrf_score")
        return fused

    def count(self) -> int:
        return self._pipeline.count() + self._user.count()

    def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        return self._pipeline.get_by_ids(ids)

    async def get_adjacent_chunks(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        collections = [self._pipeline._collection, self._user._collection]
        return await asyncio.to_thread(adjacent_chunks_across_chroma_collections, collections, hits)

    def pipeline(self) -> FileMemory:
        return self._pipeline

    def user(self) -> FileMemory:
        return self._user

    async def query_user_imports(
        self,
        query: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        return await self._user.query_user_imports(query, top_k)


class UnavailableMemory(BaseMemory):
    """No-op memory used when the optional local vector store is unavailable.

    Chroma is an enhancement layer for the research pipeline, not the source
    of truth for a run.  A missing package or a damaged HNSW index should
    therefore degrade retrieval to an empty result set instead of preventing
    the CLI from starting (or turning every downstream node into an error).
    """

    def __init__(self, reason: str = "") -> None:
        self.reason = str(reason or "vector memory unavailable")[:500]

    async def upsert(self, items: list[dict[str, Any]]) -> None:
        return None

    async def query(
        self,
        query: str,
        top_k: int,
        scope: str | None = None,
    ) -> list[dict[str, Any]]:
        return []

    async def query_user_imports(
        self,
        query: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        return []

    async def query_enhanced(
        self,
        query: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        # Do not invoke optional HyDE/expansion LLM helpers when the backing
        # store is already known to be unavailable.
        return []

    def count(self) -> int:
        return 0

    def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        return []
