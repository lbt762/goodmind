"""CLI tool for importing data into the RAG knowledge base.

Usage:
    python ingest.py --seed                                # auto-seed from project.yaml
    python ingest.py --seed --top-k 15                     # more results per query
    python ingest.py --text "some knowledge to store"
    python ingest.py --file notes.txt
    python ingest.py --dir ./papers/
    python ingest.py --search "multi-agent LLM research"   # search & ingest
    python ingest.py --search "topic" --top-k 20           # more results
    python ingest.py --query "search terms" --top-k 5      # query knowledge base
    python ingest.py --stats
    python ingest.py --clear              # clear user collection
    python ingest.py --clear --collection pipeline  # clear pipeline collection
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.memory import ChromaMemory, get_memory
from src.utils import stable_hash

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".yaml", ".yml"}

_HEADING_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?。！？])\s+")


def _split_sections(text: str) -> list[str]:
    """Split text by markdown headings. Each section includes its heading."""
    positions = [m.start() for m in _HEADING_RE.finditer(text)]
    if not positions:
        return [text]
    sections: list[str] = []
    if positions[0] > 0:
        preamble = text[:positions[0]].strip()
        if preamble:
            sections.append(preamble)
    for i, pos in enumerate(positions):
        end = positions[i + 1] if i + 1 < len(positions) else len(text)
        section = text[pos:end].strip()
        if section:
            sections.append(section)
    return sections


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping short ones together."""
    parts = _SENTENCE_END_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def _chunk_section(section: str, source: str, start_idx: int) -> list[dict]:
    """Chunk a single section using sentence boundaries."""
    if len(section) <= CHUNK_SIZE:
        return [_make_chunk(section, source, start_idx)]

    sentences = _split_sentences(section)
    chunks: list[dict] = []
    current = ""
    for sent in sentences:
        if len(current) + len(sent) > CHUNK_SIZE and current:
            chunks.append(_make_chunk(current, source, start_idx + len(chunks)))
            # Overlap: keep last few sentences
            overlap_words = current.split()
            overlap_size = 0
            overlap_parts: list[str] = []
            for w in reversed(overlap_words):
                overlap_size += len(w) + 1
                if overlap_size > CHUNK_OVERLAP:
                    break
                overlap_parts.insert(0, w)
            current = " ".join(overlap_parts) + " " + sent if overlap_parts else sent
        else:
            current = (current + " " + sent).strip() if current else sent
    if current.strip():
        chunks.append(_make_chunk(current, source, start_idx + len(chunks)))
    return chunks


_MIN_SECTION_CHARS = 50


def _chunk_text(text: str, source: str = "") -> list[dict]:
    """Split text into overlapping chunks with structure awareness.

    1. Split by markdown headings (hard boundaries)
    2. Merge tiny sections into the next one
    3. Within each section, split at sentence boundaries
    4. Maintain overlap between chunks
    """
    raw_sections = _split_sections(text)
    # Merge tiny sections (e.g. heading-only) into the next
    sections: list[str] = []
    carry = ""
    for sec in raw_sections:
        combined = (carry + "\n\n" + sec).strip() if carry else sec
        if len(combined) < _MIN_SECTION_CHARS:
            carry = combined
        else:
            sections.append(combined)
            carry = ""
    if carry:
        if sections:
            sections[-1] = sections[-1] + "\n\n" + carry
        else:
            sections.append(carry)

    chunks: list[dict] = []
    for section in sections:
        section_chunks = _chunk_section(section, source, len(chunks))
        chunks.extend(section_chunks)
    return chunks


def _make_chunk(text: str, source: str, idx: int) -> dict:
    return {
        "id": f"user-{stable_hash(text)}",
        "text": text,
        "metadata": {
            "source": source or "manual",
            "chunk_index": idx,
            "ingested_at": datetime.now(timezone.utc).isoformat(),
            "kind": "user_import",
        },
    }


def ingest_text(memory: ChromaMemory, text: str) -> int:
    """Ingest a single text string."""
    chunks = _chunk_text(text, source="cli-text")
    memory.upsert(chunks)
    return len(chunks)


def ingest_file(memory: ChromaMemory, path: Path) -> int:
    """Ingest a single file."""
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        print(f"  Skipped (unsupported type): {path}")
        return 0
    text = path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        print(f"  Skipped (empty): {path}")
        return 0
    chunks = _chunk_text(text, source=str(path.name))
    memory.upsert(chunks)
    return len(chunks)


def ingest_dir(memory: ChromaMemory, dir_path: Path) -> int:
    """Ingest all supported files in a directory."""
    total = 0
    files = sorted(
        f for f in dir_path.rglob("*")
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        print(f"No supported files found in {dir_path}")
        return 0
    for f in files:
        count = ingest_file(memory, f)
        if count > 0:
            print(f"  {f.name}: {count} chunks")
        total += count
    return total


async def _search_raw(query: str, top_k: int) -> list[dict[str, Any]]:
    """Search via adapters and return raw deduplicated results (no verify/ingest)."""
    from dotenv import load_dotenv
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(env_path)

    from src.search.adapters import build_search_adapters
    try:
        adapters = build_search_adapters()
    except RuntimeError as e:
        print(f"  Error: {e}")
        return []

    results: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    import httpx
    async with httpx.AsyncClient(timeout=30) as client:
        for adapter in adapters:
            try:
                hits = await adapter.search(query, top_k, client)
                for r in hits:
                    url = r.get("url", "")
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        results.append(r)
            except Exception as e:
                print(f"  [{adapter.name}] Error: {e}")
    return results


async def _verify_and_build_items(
    results: list[dict[str, Any]],
    query: str,
) -> list[dict[str, Any]]:
    """Verify URLs, extract content, and build memory items (no summarize/upsert)."""
    from src.agents.url_verify import _check_url
    verified: list[dict[str, Any]] = []
    import httpx
    async with httpx.AsyncClient(
        timeout=15,
        headers={"User-Agent": "ResearchPlanner/2.0 (+verify)"},
    ) as vc:
        for r in results:
            item = {
                "url": r.get("url", ""),
                "title": r.get("title", ""),
                "snippet": r.get("snippet", ""),
            }
            result = await _check_url(item, vc)
            verified.append(result)
            status = "[OK]" if result.get("url_verified") else "[FAIL]"
            tier = result.get("source_tier", "other")
            extracted_len = len(result.get("extracted_text", ""))
            print(f"    {status} [{tier}] {item['title'][:55]}", end="")
            if extracted_len:
                print(f"  ({extracted_len} chars extracted)")
            else:
                print()

    now = datetime.now(timezone.utc).isoformat()
    reachable = 0
    items: list[dict[str, Any]] = []
    for r in verified:
        title = r.get("title", "")
        url = r.get("url", "")
        extracted = r.get("extracted_text", "")
        snippet = r.get("snippet", "")
        body = extracted if extracted else snippet
        text = f"{title}\n{body}"
        if url:
            text += f"\nURL: {url}"
        if r.get("url_verified"):
            reachable += 1
        items.append({
            "id": f"search-{stable_hash(url or text)}",
            "text": text,
            "metadata": {
                "source": f"search:{query[:50]}",
                "url": url,
                "title": title,
                "source_tier": r.get("source_tier", "other"),
                "url_verified": r.get("url_verified", False),
                "content_type": r.get("content_type", ""),
                "ingested_at": now,
                "kind": "search_import",
            },
        })
    print(f"  Verified: {reachable}/{len(verified)} reachable")
    return items


async def search_and_ingest(memory: ChromaMemory, query: str, top_k: int) -> int:
    """Search via adapters, then ingest results into knowledge base."""
    from dotenv import load_dotenv
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(env_path)

    from src.search.adapters import build_search_adapters
    try:
        adapters = build_search_adapters()
    except RuntimeError as e:
        print(f"  Error: {e}")
        print("  Check .env file for GROK_API_KEY, BING_API_KEY, or SEARCH_ENDPOINT.")
        return 0

    print(f"  Adapters: {', '.join(a.name for a in adapters)}")
    raw = await _search_raw(query, top_k)
    if not raw:
        print("No search results found.")
        return 0

    print(f"\n  Verifying {len(raw)} URLs...")
    items = await _verify_and_build_items(raw, query)

    print(f"  Summarizing {len(items)} items for RAG...")
    from src.rag_enhance import summarize_rag_items
    items = await summarize_rag_items(items)

    memory.upsert(items)
    return len(items)


def _build_seed_queries() -> list[str]:
    """Extract seed search queries from project.yaml configuration."""
    from src.project import load_project_config

    cfg = load_project_config()
    topic = cfg.get("topic", "")
    if not topic:
        print("Error: project.yaml has no topic configured. Run `python configure.py` first.")
        sys.exit(1)

    queries: list[str] = []

    # 1. Topic itself (always first)
    queries.append(topic[:200])

    # 2. Query guidance keywords as a search
    guidance = cfg.get("query_guidance", "")
    if guidance:
        queries.append(guidance[:200])

    # 3. Enrichment queries from search config
    enrichment = cfg.get("search", {}).get("enrichment_queries", [])
    for tmpl in enrichment:
        q = tmpl.replace("{topic}", topic[:100]) if "{topic}" in tmpl else tmpl
        queries.append(q)

    # 4. Each researcher's query_perspective + topic → targeted seed
    roles = cfg.get("roles", {})
    for role_key in ("engineering_researcher", "product_researcher",
                     "trend_researcher", "risk_researcher"):
        role_cfg = roles.get(role_key, {})
        perspective = role_cfg.get("query_perspective", "")
        if perspective:
            queries.append(f"{perspective} {topic[:80]}")

    # 5. Each researcher's brief_focus → additional angle
    for role_key in ("engineering_researcher", "product_researcher",
                     "trend_researcher", "risk_researcher"):
        role_cfg = roles.get(role_key, {})
        focus = role_cfg.get("brief_focus", "")
        if focus and len(focus) > 15:
            queries.append(focus[:200])

    # 6. Direction-specific terms
    directions = cfg.get("directions", {})
    default_dir = cfg.get("default_direction", "")
    dir_cfg = directions.get(default_dir, {})
    objective = dir_cfg.get("objective", "")
    if objective:
        queries.append(f"{objective[:150]}")

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for q in queries:
        q = q.strip()
        if q and q not in seen:
            seen.add(q)
            unique.append(q)
    return unique


async def _generate_foundation_queries(topic: str, constraints: str) -> list[str]:
    """Use GPT to generate foundational knowledge queries for the topic.

    These queries target surveys, tutorials, overviews and core concepts —
    the kind of background knowledge that should exist in the RAG before
    any actual research run begins.
    """
    import os
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, SystemMessage
    from src.config import DEFAULT_OPENAI_API_KEY, DEFAULT_OPENAI_BASE_URL, DEFAULT_OPENAI_MODEL
    from src.utils import normalize_openai_base_url

    _CLEAN_HEADERS = {
        "User-Agent": "ResearchPlanner/2.0",
        "X-Stainless-Lang": "", "X-Stainless-Package-Version": "",
        "X-Stainless-OS": "", "X-Stainless-Arch": "",
        "X-Stainless-Runtime": "", "X-Stainless-Runtime-Version": "",
    }

    api_key = os.getenv("RAG_API_KEY") or os.getenv("OPENAI_API_KEY", DEFAULT_OPENAI_API_KEY)
    base_url = os.getenv("RAG_BASE_URL") or os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
    model = os.getenv("RAG_MODEL_ID") or os.getenv("OPENAI_CHAT_MODEL_ID", DEFAULT_OPENAI_MODEL)

    llm = ChatOpenAI(
        api_key=api_key,
        base_url=normalize_openai_base_url(base_url),
        model=model,
        temperature=0,
        max_tokens=1024,
        default_headers=_CLEAN_HEADERS,
    )

    system = (
        "You are a research knowledge base builder. Given a research topic, "
        "generate search queries that will retrieve FOUNDATIONAL background knowledge: "
        "surveys, tutorials, overviews, key concepts, core methods, seminal papers, "
        "datasets, benchmarks, and major research groups. "
        "Cover the topic broadly — think of all the sub-fields, related techniques, "
        "historical context, and adjacent domains a researcher needs to understand. "
        "Generate as many queries as needed for comprehensive coverage (typically 15-30). "
        "Output one query per line. No numbering, no explanation."
    )
    user = f"Topic: {topic}\nConstraints: {constraints}"

    try:
        resp = await llm.ainvoke([
            SystemMessage(content=system),
            HumanMessage(content=user),
        ])
        content = resp.content if isinstance(resp.content, str) else str(resp.content)
        lines = [
            ln.strip().lstrip("0123456789.-) ")
            for ln in content.splitlines()
            if ln.strip() and len(ln.strip()) >= 8
        ]
        return lines
    except Exception as e:
        print(f"  [WARN] Foundation query generation failed: {e}")
        return []


async def seed_knowledge_base(top_k: int) -> int:
    """Auto-seed knowledge base from project.yaml configuration.

    Uses GPT to generate comprehensive foundation queries, then:
    1. Fires all searches in parallel
    2. Deduplicates results globally by URL
    3. Verifies, summarizes, and ingests in one batch
    """
    from src.project import load_project_config
    cfg = load_project_config()
    topic = cfg.get("topic", "")
    if not topic:
        print("Error: project.yaml has no topic configured. Run `python configure.py` first.")
        sys.exit(1)
    constraints = cfg.get("constraints", "")

    print("Generating foundation knowledge queries...")
    queries = await _generate_foundation_queries(topic, constraints)
    if not queries:
        print("  [WARN] No foundation queries generated, falling back to config queries.")
        queries = _build_seed_queries()

    print(f"\nFoundation queries ({len(queries)}):")
    for i, q in enumerate(queries, 1):
        print(f"  {i}. {q[:90]}{'...' if len(q) > 90 else ''}")
    print()

    # Phase 1: Fire all searches in parallel
    print(f"Searching all {len(queries)} queries in parallel...")
    search_tasks = [_search_raw(q, top_k) for q in queries]
    raw_batches = await asyncio.gather(*search_tasks, return_exceptions=True)

    # Phase 2: Global URL dedup across all query results
    seen_urls: set[str] = set()
    all_raw: list[dict[str, Any]] = []
    for i, batch in enumerate(raw_batches):
        if isinstance(batch, Exception):
            print(f"  [WARN] Query {i+1} failed: {batch}")
            continue
        for r in batch:
            url = r.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                all_raw.append(r)

    print(f"Total unique results: {len(all_raw)} (from {len(queries)} queries)\n")

    if not all_raw:
        print("No results found.")
        return 0

    # Phase 3: Verify + build items
    print(f"Verifying {len(all_raw)} URLs...")
    # Use topic as the query label for metadata since results span all queries
    items = await _verify_and_build_items(all_raw, topic[:50])

    # Phase 4: Summarize + upsert in one batch
    print(f"\nSummarizing {len(items)} items for RAG...")
    from src.rag_enhance import summarize_rag_items
    items = await summarize_rag_items(items)

    memory = get_memory("user")
    memory.upsert(items)
    return len(items)


def query_memory(query: str, top_k: int, collection: str) -> None:
    """Query the knowledge base and display results."""
    memory = get_memory(collection)
    hits = memory.query(query, top_k)
    if not hits:
        print("No results found.")
        return
    for i, hit in enumerate(hits, 1):
        meta = hit.get("metadata", {})
        source = meta.get("source", "?")
        score = hit.get("score", 0)
        text_preview = hit["text"][:200].replace("\n", " ")
        print(f"\n[{i}] score={score:.4f}  source={source}")
        print(f"    {text_preview}...")


def show_stats() -> None:
    """Show knowledge base statistics."""
    for name in ("pipeline", "user"):
        memory = get_memory(name)
        count = memory.count()
        print(f"  {name}: {count} items")


def clear_collection(collection: str) -> None:
    """Clear all items in a collection."""
    import chromadb
    from src.memory import _resolve_data_dir
    data_dir = _resolve_data_dir()
    if not data_dir.exists():
        print("No data directory found.")
        return
    client = chromadb.PersistentClient(path=str(data_dir))
    try:
        client.delete_collection(collection)
        print(f"Cleared collection: {collection}")
    except ValueError:
        print(f"Collection '{collection}' does not exist.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Import data into RAG knowledge base")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed", action="store_true",
                       help="Auto-seed knowledge base from project.yaml config")
    group.add_argument("--text", type=str, help="Import a text string")
    group.add_argument("--file", type=str, help="Import a text file")
    group.add_argument("--dir", type=str, help="Import all files in a directory")
    group.add_argument("--search", type=str, help="Search web & ingest results")
    group.add_argument("--query", type=str, help="Query the knowledge base")
    group.add_argument("--stats", action="store_true", help="Show knowledge base stats")
    group.add_argument("--clear", action="store_true", help="Clear a collection")

    parser.add_argument("--top-k", type=int, default=10, help="Number of results (default: 10)")
    parser.add_argument("--collection", type=str, default="user",
                        help="Target collection (default: user)")
    args = parser.parse_args()

    if args.stats:
        print("Knowledge base statistics:")
        show_stats()
        return

    if args.clear:
        clear_collection(args.collection)
        return

    if args.query:
        query_memory(args.query, args.top_k, args.collection)
        return

    # Import operations
    start = time.time()

    if args.seed:
        print("=== Knowledge Base Seed (from project.yaml) ===\n")
        total = asyncio.run(seed_knowledge_base(args.top_k))
        print(f"\nSeed complete: {total} total items ingested.")
        elapsed = time.time() - start
        print(f"Done in {elapsed:.1f}s.")
        return

    memory = get_memory(args.collection)

    if args.search:
        print(f"Searching: {args.search}")
        count = asyncio.run(search_and_ingest(memory, args.search, args.top_k))
        print(f"Ingested {count} results into knowledge base.")

    elif args.text:
        count = ingest_text(memory, args.text)
        print(f"Imported {count} chunks from text input.")

    elif args.file:
        path = Path(args.file)
        if not path.exists():
            print(f"File not found: {path}")
            sys.exit(1)
        count = ingest_file(memory, path)
        print(f"Imported {count} chunks from {path.name}.")

    elif args.dir:
        dir_path = Path(args.dir)
        if not dir_path.is_dir():
            print(f"Directory not found: {dir_path}")
            sys.exit(1)
        count = ingest_dir(memory, dir_path)
        print(f"Imported {count} total chunks.")

    elapsed = time.time() - start
    print(f"Done in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
