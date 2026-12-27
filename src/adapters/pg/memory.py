"""pgvector memory adapter — stores embeddings in PostgreSQL.

Each user's vectors are row-level isolated by user_id.
Embedding model is the same BGE-M3 used by the file adapter.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine
from typing import Any

from src.adapters.base import BaseMemory, normalize_upsert_items
from src.chunk_neighbors import (
    chunk_position, legacy_neighbor_sources, match_collection_hits, select_neighbors, structured_neighbor_ids,
)
from src.rag_embeddings import embed_dense as _embed


def _run_sync(coro: Coroutine[Any, Any, Any]) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    raise RuntimeError(
        "PgMemory sync methods cannot run inside an active event loop; "
        "use the async query/upsert API instead."
    )


class PgMemory(BaseMemory):
    """pgvector-backed vector memory with user-level row isolation."""

    def __init__(self, pool, user_id: str, collection: str = "pipeline") -> None:
        self._pool = pool
        self._user_id = user_id
        self._collection = collection

    async def upsert(self, items: list[dict[str, Any]]) -> None:
        items = normalize_upsert_items(items)
        if not items:
            return

        rows = []
        texts_to_embed = []
        valid_items = []

        for item in items:
            text = item["text"]
            valid_items.append(item)
            texts_to_embed.append(text)

        if not valid_items:
            return

        embeddings = _embed(texts_to_embed)

        for item, embedding in zip(valid_items, embeddings):
            meta = dict(item.get("metadata") or {})
            rows.append((
                str(item["id"]),
                self._user_id,
                self._collection,
                str(item["text"]),
                embedding,
                json.dumps(meta, ensure_ascii=False),
                meta.get("scope", "cross_run"),
            ))

        async with self._pool.acquire() as conn:
            await conn.executemany(
                """
                INSERT INTO memory_items
                    (id, user_id, collection, text, embedding, metadata, scope)
                VALUES ($1, $2, $3, $4, $5::vector, $6::jsonb, $7)
                ON CONFLICT (id, user_id, collection)
                DO UPDATE SET
                    text = EXCLUDED.text,
                    embedding = EXCLUDED.embedding,
                    metadata = EXCLUDED.metadata,
                    scope = EXCLUDED.scope
                """,
                rows,
            )

    async def query(
        self,
        query: str,
        top_k: int,
        scope: str | None = None,
    ) -> list[dict[str, Any]]:
        embedding = _embed([query])[0]

        if scope:
            params_final = [self._user_id, self._collection, embedding, scope, top_k]
            sql = """
                SELECT id, text, metadata,
                       1 - (embedding <=> $3::vector) AS score
                FROM memory_items
                WHERE user_id = $1 AND collection = $2 AND scope = $4
                ORDER BY embedding <=> $3::vector
                LIMIT $5
            """
        else:
            params_final = [self._user_id, self._collection, embedding, top_k]
            sql = """
                SELECT id, text, metadata,
                       1 - (embedding <=> $3::vector) AS score
                FROM memory_items
                WHERE user_id = $1 AND collection = $2
                ORDER BY embedding <=> $3::vector
                LIMIT $4
            """

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, *params_final)

        return [
            {
                "id": row["id"],
                "text": row["text"],
                "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
                "score": round(float(row["score"]), 6),
            }
            for row in rows
        ]

    async def document_fingerprints(self, group: str) -> list[str]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT metadata->>'document_fingerprint' AS fingerprint FROM memory_items "
                "WHERE user_id=$1 AND collection=$2 AND metadata->>'document_group'=$3",
                self._user_id, self._collection, group,
            )
        return [row["fingerprint"] for row in rows if row["fingerprint"]]

    def count(self) -> int:
        # Sync wrapper — used in non-async contexts (e.g. health endpoint)
        async def _count():
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT COUNT(*) FROM memory_items WHERE user_id=$1 AND collection=$2",
                    self._user_id, self._collection,
                )
                return row[0]
        return _run_sync(_count())

    def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        return _run_sync(self._fetch_chunks(ids, []))

    async def _fetch_chunks(self, ids: list[str], sources: list[str]) -> list[dict[str, Any]]:
        if not ids and not sources:
            return []
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT id, text, metadata FROM memory_items
                WHERE user_id = $1 AND collection = $2
                  AND (id = ANY($3::text[]) OR
                       (metadata->>'kind' = 'user_import' AND metadata->>'source' = ANY($4::text[])))""",
                self._user_id, self._collection, ids, sources,
            )
        return [
            {
                "id": row["id"],
                "text": row["text"],
                "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
            }
            for row in rows
        ]

    async def get_adjacent_chunks(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        candidates = await self._fetch_chunks(structured_neighbor_ids(hits), legacy_neighbor_sources(hits))
        return select_neighbors(hits, candidates)


class DualPgMemory(BaseMemory):
    """Combines pipeline + user collections; writes only to pipeline."""

    def __init__(self, pool, user_id: str) -> None:
        self._pipeline = PgMemory(pool, user_id, collection="pipeline")
        self._user = PgMemory(pool, user_id, collection="user")

    async def upsert(self, items: list[dict[str, Any]]) -> None:
        await self._pipeline.upsert(items)

    def embed_document_units(self, texts: list[str]) -> list[list[float]]:
        return _embed(texts)

    async def document_fingerprints(self, group: str) -> list[str]:
        pipeline, user = await asyncio.gather(
            self._pipeline.document_fingerprints(group), self._user.document_fingerprints(group),
        )
        return pipeline + user

    async def query(
        self,
        query: str,
        top_k: int,
        scope: str | None = None,
    ) -> list[dict[str, Any]]:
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

    async def get_adjacent_chunks(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seeds = [hit for hit in hits if hit.get("id") and chunk_position(hit) is not None]
        if not seeds:
            return []
        ids = list(dict.fromkeys(hit["id"] for hit in seeds))
        stores = (self._pipeline, self._user)
        stored = await asyncio.gather(*(store._fetch_chunks(ids, []) for store in stores))
        grouped = match_collection_hits(seeds, stored)
        neighbors = await asyncio.gather(*(
            store.get_adjacent_chunks(group) for store, group in zip(stores, grouped, strict=True)
        ))
        return [hit for group in neighbors for hit in group]

    def pipeline(self) -> PgMemory:
        return self._pipeline

    def user(self) -> PgMemory:
        return self._user
