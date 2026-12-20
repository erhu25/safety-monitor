"""The page's HTTP API: token, host check, start gating, state shape."""

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from app import make_handler
from preview import Preview
from robot_commands import Config
from session import Session

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "configs" / "live_capture.json"


class AppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        config = Config.load(ROOT / "config.example.json")
        self.session = Session(config, mode="rehearse", run_root=Path(self.tmp.name),
                               live_config=LIVE)
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", self.port),
            make_handler(self.session, Preview(LIVE), "secret-token", self.port))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.port}"

    def call(self, path, *, body=None, token="secret-token", host=None):
        headers = {"X-Token": token, "Content-Type": "application/json"}
        if host:
            headers["Host"] = host
        request = urllib.request.Request(self.base + path, None if body is None else
                                         json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=5) as reply:
                return reply.status, reply.read()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read()

    def test_page_carries_the_token_and_the_documented_controls(self):
        status, page = self.call("/")
        text = page.decode()
        self.assertEqual(status, 200)
        self.assertIn('TOKEN="secret-token"', text)
        for needle in ("夾爪已確認為空", "開始", "停止", "T1–T5 目前步驟", "連續清空倒數",
                       "本輪資料夾", "逐步紀錄", "雙手機畫面"):
            self.assertIn(needle, text)
        self.assertNotIn("EMPTY", text)

    def test_post_needs_token_and_a_local_host_name(self):
        for kwargs in ({"token": "wrong"}, {"token": ""}, {"host": "evil.example"}):
            status, _ = self.call("/api/stop", body={}, **kwargs)
            self.assertEqual(status, 403, kwargs)
        self.assertEqual(self.call("/api/state", host="evil.example")[0], 403)

    def test_start_is_refused_until_both_checkboxes_are_ticked(self):
        for body in ({}, {"t1_ready": True}, {"gripper_empty": True},
                     {"t1_ready": "yes", "gripper_empty": True}):
            status, reply = self.call("/api/start", body=body)
            self.assertEqual(status, 400, body)
            self.assertFalse(json.loads(reply)["ok"])
        self.assertEqual(self.session.state, "idle")

    def test_both_checkboxes_cannot_start_workflow_without_t1(self):
        status, reply = self.call("/api/start", body={"t1_ready": True, "gripper_empty": True})
        self.assertEqual(status, 400)
        self.assertIn("T1", json.loads(reply)["error"])
        self.assertEqual(self.session.state, "idle")

    def test_t1_stop_requires_explicit_confirmation(self):
        status, reply = self.call("/api/t1/stop", body={"confirmed": "yes"})
        self.assertEqual(status, 400)
        self.assertIn("確認", json.loads(reply)["error"])

    def test_gripper_button_is_refused_while_nothing_waits(self):
        self.assertEqual(self.call("/api/confirm-gripper", body={})[0], 400)

    def test_state_lists_t2_to_t5_the_events_and_detection_fields(self):
        status, reply = self.call("/api/state")
        state = json.loads(reply)
        self.assertEqual(status, 200)
        self.assertEqual([step["id"] for step in state["steps"]], ["T2", "T3", "T4", "T5"])
        for key in ("state", "mode", "alert", "person", "t1", "flow", "events", "detection"):
            self.assertIn(key, state)


if __name__ == "__main__":
    unittest.main()
