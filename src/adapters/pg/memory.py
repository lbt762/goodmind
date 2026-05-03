"""pgvector memory adapter — stores embeddings in PostgreSQL.

Each user's vectors are row-level isolated by user_id.
Embedding model is the same BGE-M3 used by the file adapter.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from src.adapters.base import BaseMemory

logger = logging.getLogger(__name__)

_MODEL_NAME = "BAAI/bge-m3"
_embedding_model = None


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model %s...", _MODEL_NAME)
        _embedding_model = SentenceTransformer(_MODEL_NAME)
    return _embedding_model


def _embed(texts: list[str]) -> list[list[float]]:
    model = _get_embedding_model()
    return model.encode(texts, normalize_embeddings=True).tolist()


class PgMemory(BaseMemory):
    """pgvector-backed vector memory with user-level row isolation."""

    def __init__(self, pool, user_id: str, collection: str = "pipeline") -> None:
        self._pool = pool
        self._user_id = user_id
        self._collection = collection

    async def upsert(self, items: list[dict[str, Any]]) -> None:
        if not items:
            return

        rows = []
        texts_to_embed = []
        valid_items = []

        for item in items:
            item_id = str(item.get("id", ""))
            text = str(item.get("text", ""))
            if not item_id or not text.strip():
                continue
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

    def count(self) -> int:
        import asyncio
        # Sync wrapper — used in non-async contexts (e.g. health endpoint)
        async def _count():
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT COUNT(*) FROM memory_items WHERE user_id=$1 AND collection=$2",
                    self._user_id, self._collection,
                )
                return row[0]
        return asyncio.get_event_loop().run_until_complete(_count())

    def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        import asyncio

        async def _fetch():
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT id, text, metadata FROM memory_items "
                    "WHERE user_id=$1 AND collection=$2 AND id = ANY($3)",
                    self._user_id, self._collection, ids,
                )
            return [
                {
                    "id": row["id"],
                    "text": row["text"],
                    "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
                }
                for row in rows
            ]
        return asyncio.get_event_loop().run_until_complete(_fetch())


class DualPgMemory(BaseMemory):
    """Combines pipeline + user collections; writes only to pipeline."""

    def __init__(self, pool, user_id: str) -> None:
        self._pipeline = PgMemory(pool, user_id, collection="pipeline")
        self._user = PgMemory(pool, user_id, collection="user")

    async def upsert(self, items: list[dict[str, Any]]) -> None:
        await self._pipeline.upsert(items)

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

    def pipeline(self) -> PgMemory:
        return self._pipeline

    def user(self) -> PgMemory:
        return self._user
