"""Run the LangGraph research stage against a small offline source."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.messages import AIMessage

from src.adapters.file.workspace_store import SQLiteWorkspaceStore
from src.graph import build_graph
from src.workspace.state import create_initial_workspace


SOURCE = Path(__file__).with_name("field-notes.md")
QUESTION = "How did Saturday pickups change during the library pilot?"
FACT = "28 Saturday pickups in the first weekend and 43 in the fourth weekend"


class ScriptedModel:
    """Supply deterministic model responses while the Agent executes real tools."""

    def __init__(self) -> None:
        self.turn = 0

    async def ainvoke(self, messages, **_options) -> AIMessage:
        context = messages[1].content
        self.turn += 1
        if self.turn == 1 and FACT not in context:
            name = "search_blackboard"
            args = {"query": "library pickup pilot", "kind": "evidence"}
        elif self.turn == 2:
            name = "inspect_source"
            args = {"ref": "E001", "focus": "Saturday pickups fourth weekend"}
        elif self.turn == 3 and FACT in context:
            name = "finish"
            args = {
                "findings": "Saturday pickups rose from 28 in week one to 43 in week four [E001].",
                "evidence_refs": ["E001"],
                "open_questions": [
                    "Did unique visitors increase? The pilot did not measure this."
                ],
            }
        else:
            raise RuntimeError(f"Unexpected evidence context on turn {self.turn}")
        return AIMessage(content=json.dumps({"calls": [{"name": name, "args": args}]}))


async def run_example() -> str:
    run_id = "library-pilot"
    state = create_initial_workspace(
        run_id=run_id,
        topic=QUESTION,
        constraints="Use only the bundled library pilot notes.",
        project_config={
            "research_react": {"enabled": True, "allow_public_network": False}
        },
    )
    state["plan"]["perspectives"] = [
        {"name": "Pilot results", "focus": "Library pickups"}
    ]
    state["evidence"]["table"] = [
        {
            "eid": "E001",
            "title": "Library pickup pilot notes",
            "url": SOURCE.as_uri(),
            "extracted_text": SOURCE.read_text(encoding="utf-8"),
            "url_verified": True,
            "title_match": True,
            "citable": True,
        }
    ]

    with TemporaryDirectory() as directory:
        store = SQLiteWorkspaceStore(user_id="example", base_dir=Path(directory))
        await store.init_run(run_id, "example", state)
        config = {"configurable": {"thread_id": run_id, "workspace_store": store}}
        model = ScriptedModel()
        with patch(
            "src.agents.react_research._providers",
            return_value=[("example", model, 12000)],
        ):
            stream = build_graph().astream(state, config, stream_mode="updates")
            try:
                async for update in stream:
                    if "research" in update:
                        break
            finally:
                await stream.aclose()
        snapshot = await store.get_snapshot(run_id)
        results = [
            item
            for item in snapshot["artifacts"].values()
            if item.get("type") == "research_result"
        ]
        if (
            model.turn != 3
            or len(results) != 1
            or results[0].get("evidence_ids") != ["E001"]
        ):
            raise RuntimeError(
                "The research stage did not persist the expected cited result."
            )
        return f"# {QUESTION}\n\n{results[0]['content']}\n\n[E001]: {SOURCE.as_uri()}\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Write the Markdown result to this path."
    )
    output = parser.parse_args().output
    report = asyncio.run(run_example())
    if output is None:
        print(report, end="")
    else:
        output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
