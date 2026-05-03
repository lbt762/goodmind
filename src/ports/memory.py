"""MemoryPort — abstract interface for vector memory storage.

Pipeline nodes depend only on this protocol, never on a concrete backend.
Inject implementations via config["configurable"]["memory"].
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class MemoryPort(Protocol):
    async def upsert(self, items: list[dict[str, Any]]) -> None:
        """Embed and upsert items. Existing IDs are updated (not duplicated)."""
        ...

    async def query(
        self,
        query: str,
        top_k: int,
        scope: str | None = None,
    ) -> list[dict[str, Any]]:
        """Vector similarity search. Returns [{id, text, metadata, score}]."""
        ...

    async def query_enhanced(
        self,
        query: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """HyDE + expansion + rerank + compress retrieval pipeline.

        Builds on query() with LLM-assisted query reformulation and
        cross-encoder reranking for higher precision.
        """
        ...

    def count(self) -> int:
        """Return total number of stored items."""
        ...

    def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Fetch specific items by ID. Returns [{id, text, metadata}]."""
        ...
