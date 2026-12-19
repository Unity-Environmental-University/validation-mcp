import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class ProtocolTests(unittest.TestCase):
    def test_stdio_session(self):
        messages = [
            {"id": 0, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"method": "notifications/initialized"},
            {"id": 1, "method": "ping"},
            {"id": 2, "method": "tools/list"},
            {"id": 3, "method": "tools/call", "params": {
                "name": "validation_handshake", "arguments": {"user_key": "fixture"},
            }},
        ]
        payload = "".join(json.dumps({"jsonrpc": "2.0", **m}) + "\n" for m in messages)
        with TemporaryDirectory() as root:
            proc = subprocess.run(
                [sys.executable, str((Path(__file__).parent / "validation_mcp/mcp_server.py").resolve())],
                cwd=root, env={"VALIDATION_EVENTS_FILE": str(Path(root) / "fixture.db")},
                input=payload, text=True, capture_output=True, check=True, timeout=30,
            )

        replies = [json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual([r["id"] for r in replies], [0, 1, 2, 3])
        init, ping, listing, call = [r["result"] for r in replies]
        self.assertEqual(init["protocolVersion"], "2024-11-05")
        self.assertIn("tools", init["capabilities"])
        self.assertEqual(ping, {})
        self.assertIn("validation_handshake", [tool["name"] for tool in listing["tools"]])
        self.assertTrue(json.loads(call["content"][0]["text"]))
