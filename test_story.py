import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from validation_mcp import mcp_server


class StoryLookupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.suite = Path(temp.name) / "suite"
        self.repo = self.suite / "validation-mcp"
        self.repo.mkdir(parents=True)
        paths = patch.multiple(mcp_server, REPO_ROOT=self.suite)
        paths.start()
        self.addCleanup(paths.stop)
        with patch.dict("os.environ", {"VALIDATION_EVENTS_FILE": str(self.repo / "events")}):
            self.server = mcp_server.ValidationServer()
        self.server.kanban_available = False

    def seed(self, directory):
        directory.mkdir(exist_ok=True)
        db = sqlite3.connect(directory / "story_goals.db")
        try:
            db.execute("CREATE TABLE stories (id TEXT PRIMARY KEY, acceptance_criteria TEXT)")
            db.execute("INSERT INTO stories VALUES (?, ?)", ("s1", json.dumps(["save", "reload"])))
            db.commit()
        finally:
            db.close()

    def check_story(self, **kwargs):
        result = self.server.handle_call("validate_story", {
            "user_key": "dev", "external_id": "s1", "evidence_map": {"save": True, "reload": True},
            **kwargs,
        })
        return json.loads(result["content"][0]["text"])

    def test_sibling_criteria_are_required_and_checked(self):
        self.seed(self.suite / "story-goal-mcp")
        result = self.check_story()
        self.assertEqual(result["details"]["checked"], 2)
        self.assertTrue(result["passed"])
        self.assertFalse(self.check_story(evidence_map={"save": True})["passed"])

    def test_embedded_fallback(self):
        self.seed(self.suite)
        self.assertTrue(self.check_story()["passed"])

    def test_no_database_is_created_when_missing(self):
        self.assertFalse(self.check_story()["passed"])
        self.assertEqual(list(self.suite.rglob("*.db")), [])

    def test_explicit_criteria_take_priority(self):
        self.seed(self.suite / "story-goal-mcp")
        self.assertFalse(self.check_story(criteria=["publish"])["passed"])
