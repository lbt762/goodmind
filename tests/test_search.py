"""Test search adapters."""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.search.adapters import build_search_adapters

async def test():
    adapters = build_search_adapters()
    print(f"Loaded {len(adapters)} adapters: {[a.name for a in adapters]}")

    for adapter in adapters:
        print(f"\nTesting {adapter.name}...")
        try:
            results = await adapter.search("Python programming", 3)
            print(f"  [OK] Got {len(results)} results")
            if results:
                print(f"  First: {results[0]['title'][:50]}")
        except Exception as e:
            print(f"  [FAIL] {e}")

asyncio.run(test())
