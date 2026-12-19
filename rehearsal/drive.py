#!/usr/bin/env python3
"""Press the page's buttons through its HTTP API, so a rehearsal can be repeated exactly.

    python3 rehearsal/drive.py --scenario full|stop|crash|t1down [--port 8720]

It prints the event log of the session when the session ends. Exit 0 when the scenario's
expectation held, 1 otherwise.
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(os.environ.get("FAKE_ROBOT_DIR", "/tmp/safety-monitor-rehearsal"))
FINISHED = {"completed", "stopped", "refused", "fault"}


class Page:
    def __init__(self, port: int) -> None:
        self.base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(self.base + "/", timeout=5).read().decode()
        self.token = re.search(r'TOKEN="([^"]+)"', html).group(1)

    def state(self) -> dict:
        return json.load(urllib.request.urlopen(self.base + "/api/state", timeout=5))

    def post(self, path: str, body: dict | None = None) -> dict:
        request = urllib.request.Request(
            self.base + path, json.dumps(body or {}).encode(), method="POST",
            headers={"X-Token": self.token, "Content-Type": "application/json"})
        try:
            return json.load(urllib.request.urlopen(request, timeout=5))
        except urllib.error.HTTPError as exc:
            return json.load(exc)


BROWSER = None
TAKEN: set[str] = set()


def shot(page: Page, name: str) -> None:
    """Screenshot of the real page, once per name, at this moment."""
    if BROWSER is None or name in TAKEN:
        return
    TAKEN.add(name)
    time.sleep(0.5)                                   # the page polls every 0.4 s
    print("截圖", BROWSER.shot(name), flush=True)


def wait(page: Page, predicate, timeout: float, what: str) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = page.state()
        if predicate(state):
            return state
        time.sleep(0.3)
    raise SystemExit(f"逾時：{what}")


def step_state(state: dict, step: str) -> str:
    return next(s["state"] for s in state["steps"] if s["id"] == step)


def main() -> int:
    try:
        return run()
    finally:
        if BROWSER is not None:
            BROWSER.close()


def run() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=("full", "stop", "crash", "t1down"), required=True)
    parser.add_argument("--port", type=int, default=8720)
    parser.add_argument("--shots", type=Path, help="screenshot folder (needs google-chrome)")
    parser.add_argument("--timeout", type=float, default=420)
    args = parser.parse_args()
    global BROWSER
    page = Page(args.port)
    if args.shots:
        from browser import Browser
        BROWSER = Browser(page.base + "/", args.shots)
    (ROOT / "t1_down").unlink(missing_ok=True)
    print(page.post("/api/start", {"t1_ready": True, "gripper_empty": True}))
    gripper_confirmed = 0

    def pump(state: dict) -> bool:
        nonlocal gripper_confirmed
        flow = state["flow"]
        if state["state"] == "running" and state["person"] == "present" and \
                any(x["state"] == "paused" for x in state["steps"]):
            shot(page, "02-person-present-step-paused")
        if state["state"] == "running" and (flow.get("clear_remaining_s") or 0) > 0.3 and \
                "02-person-present-step-paused" in TAKEN:
            shot(page, "03-clear-countdown")
        if state["state"] == "running" and state["steps"][2]["state"] == "running":
            shot(page, "01-t4-running")
        if state["state"] == "running" and state["steps"][3]["state"] == "running":
            shot(page, "04-t5-running")
        if flow.get("awaiting_empty_gripper"):
            shot(page, "05-t5-gripper-confirm")
            time.sleep(1.0)                      # a person checks the gripper first
            print("按下「夾爪已確認為空」", page.post("/api/confirm-gripper"))
            gripper_confirmed += 1
        return False

    ok = False
    if args.scenario == "full":
        state = wait(page, lambda s: pump(s) or s["state"] in FINISHED, args.timeout, "session end")
        ok = state["state"] == "completed"
        shot(page, "06-completed-folders")
    elif args.scenario == "stop":
        wait(page, lambda s: step_state(s, "T4") == "running", args.timeout, "T4 running")
        shot(page, "10-stop-before")
        print("按下停止", page.post("/api/stop"))
        state = wait(page, lambda s: s["state"] in FINISHED, 60, "stopped")
        time.sleep(10)                            # no step may start again by itself
        after = page.state()
        shot(page, "11-stopped")
        ok = state["state"] == "stopped" and after["state"] == "stopped" and \
            after["event_total"] == state["event_total"]
    elif args.scenario == "crash":
        wait(page, lambda s: step_state(s, "T4") == "running", args.timeout, "T4 running")
        (ROOT / "crash_T4").touch()
        state = wait(page, lambda s: s["state"] in FINISHED, 60, "fault")
        time.sleep(10)
        after = page.state()
        shot(page, "20-unexpected-exit")
        ok = state["state"] == "fault" and state["alert"]["kind"] == "unexpected_exit" and \
            after["event_total"] == state["event_total"]
    else:
        wait(page, lambda s: step_state(s, "T2") == "running", args.timeout, "T2 running")
        (ROOT / "t1_down").touch()
        state = wait(page, lambda s: s["state"] in FINISHED, 60, "fault")
        shot(page, "30-t1-exit")
        ok = state["state"] == "fault" and state["alert"]["kind"] == "t1_exit"
        (ROOT / "t1_down").unlink(missing_ok=True)
    state = page.state()
    print(f"最終狀態 {state['state']}；警示 {state['alert']}；夾爪確認按鈕 {gripper_confirmed} 次")
    print(f"掃描資料夾 {state['flow'].get('scan_recording')}\n抓放資料夾 {state['flow'].get('pipeline_session')}")
    for event in state["events"]:
        print(event["t"][11:23], event["stage"] or "-", event["level"], event["text"])
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
