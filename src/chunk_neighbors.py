"""Resolve adjacent chunks from current and legacy RAG provenance."""

from __future__ import annotations

from typing import Any

Hit = dict[str, Any]
ChunkGroup = tuple[str, str, str]


def chunk_position(hit: Hit) -> tuple[ChunkGroup, int] | None:
    metadata = hit.get("metadata")
    if not isinstance(metadata, dict):
        return None
    index = metadata.get("chunk_index")
    if type(index) is not int or index < 0:
        return None
    scope = str(metadata.get("scope") or "")
    document = metadata.get("document_id") or metadata.get("source_id")
    if isinstance(document, str) and document.strip():
        return ("document", document, scope), index
    prefix, separator, suffix = str(hit.get("id") or "").rpartition("_chunk_")
    if prefix and separator and suffix == str(index):
        return ("document", prefix, scope), index
    source = metadata.get("source")
    if (
        metadata.get("kind") == "user_import" and isinstance(source, str)
        and source.strip() and source.strip().casefold() not in {"manual", "cli-text"}
    ):
        return ("source", source, scope), index
    return None


def neighbor_positions(hits: list[Hit]) -> list[tuple[ChunkGroup, int]]:
    positions = [position for hit in hits if (position := chunk_position(hit)) is not None]
    return list(dict.fromkeys(
        (group, other) for group, index in positions for other in (index - 1, index + 1) if other >= 0
    ))


def structured_neighbor_ids(hits: list[Hit]) -> list[str]:
    return list(dict.fromkeys(
        f"{document}_chunk_{index}" for (field, document, _), index in neighbor_positions(hits)
        if field == "document"
    ))


def legacy_neighbor_sources(hits: list[Hit]) -> list[str]:
    return sorted({group[1] for group, _ in neighbor_positions(hits) if group[0] == "source"})


def select_neighbors(hits: list[Hit], stored: list[Hit]) -> list[Hit]:
    by_position: dict[tuple[ChunkGroup, int], Hit] = {}
    ambiguous_positions = set()
    ambiguous_sources = set()
    for item in stored:
        position = chunk_position(item)
        if position is None:
            continue
        previous = by_position.get(position)
        if previous is not None and previous["id"] != item["id"]:
            ambiguous_positions.add(position)
            group, _ = position
            if group[0] == "source":
                # An old filename may have been imported more than once.
                ambiguous_sources.add(group)
        by_position[position] = item
    return [
        by_position[position] for position in neighbor_positions(hits)
        if position in by_position and position not in ambiguous_positions and position[0] not in ambiguous_sources
    ]


def match_collection_hits(hits: list[Hit], collections: list[list[Hit]]) -> list[list[Hit]]:
    """Partition hits by the collection that actually contains their stored record."""
    grouped: list[list[Hit]] = [[] for _ in collections]
    catalogs = [{item["id"]: item for item in items} for items in collections]
    for hit in hits:
        owners = []
        for index, catalog in enumerate(catalogs):
            stored = catalog.get(hit.get("id"))
            if stored and stored["text"] == hit.get("text") and (stored["metadata"] or {}) == hit.get("metadata"):
                owners.append(index)
        if len(owners) == 1:
            grouped[owners[0]].append(hit)
    return grouped
