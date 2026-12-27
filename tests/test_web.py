"""Offline smoke test for the optional local research web entry point."""

import asyncio
import sys
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import web
from src.workspace.state import create_initial_workspace


class WebWorkspaceTest(unittest.TestCase):
    def test_question_progress_and_run_local_report(self) -> None:
        progress = Event()
        finish = Event()
        markdown = "# 检索评估\n\n" + ("证据应与回答对应。\n\n" * 20000)

        def initial_state(*, run_id, topic):
            return create_initial_workspace(run_id=run_id, topic=topic, constraints="")

        async def run_workspace(*, initial_state, logger):
            self.assertEqual(initial_state["goal"]["topic"], "检索评估")
            logger.log_event("node_complete", "ok", node="search")
            progress.set()
            await asyncio.to_thread(finish.wait, 3)
            logger.save_text("final_plan.md", markdown)
            return {
                **initial_state,
                "run": {"status": "completed"},
                "quality": {"blockers": ["verification_failed"]},
                "artifacts": {
                    "final": {"type": "final_plan", "metadata": {"plan": {"topic": "检索评估"}}}
                },
            }

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("src.logger.DEFAULT_RUN_LOG_DIR", Path(directory)),
            patch.object(web, "workspace", web.ResearchWorkspace()),
            patch.object(web, "build_initial_state", initial_state),
            patch.object(web, "run_workspace", run_workspace),
            TestClient(web.app, base_url="http://127.0.0.1") as client,
        ):
            self.assertIsNone(client.get("/api/run").json())
            self.assertEqual(client.post("/api/run", json={"question": "  "}).status_code, 422)
            response = client.post("/api/run", json={"question": " 检索评估 "})
            self.assertEqual(response.status_code, 202)
            run = response.json()
            self.assertEqual(run["question"], "检索评估")
            report = f"/api/run/{run['id']}/report"
            try:
                self.assertTrue(progress.wait(3))
                current = client.get("/api/run").json()
                self.assertEqual(current["id"], run["id"])
                self.assertEqual(current["status"], "running")
                self.assertEqual(current["completed_nodes"], ["search"])
                self.assertEqual(client.get(report).status_code, 404)
                self.assertEqual(client.post("/api/run", json={"question": "第二个问题"}).status_code, 409)
            finally:
                finish.set()
                for _ in range(150):
                    current = client.get("/api/run").json()
                    if current["status"] != "running":
                        break
                    time.sleep(0.02)
            self.assertEqual(current["status"], "candidate")
            response = client.get(report)
            self.assertEqual(response.text.replace("\r\n", "\n"), markdown)
            self.assertEqual(response.content, (Path(directory) / run["id"] / "final_plan.md").read_bytes())
            self.assertEqual(client.get("/api/run/other/report").status_code, 404)


if __name__ == "__main__":
    unittest.main()
