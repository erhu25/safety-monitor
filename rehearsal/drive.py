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


def shot(name: str) -> None:
    """Screenshot of the real page, once per name, at this moment."""
    if BROWSER is None or name in TAKEN:
        return
    TAKEN.add(name)
    time.sleep(0.5)                                   # the page polls every 0.4 s
    print("截圖", BROWSER.shot(name), flush=True)


def click(script: str) -> None:
    result = BROWSER.call("Runtime.evaluate", expression=script)
    if "exceptionDetails" in result:
        raise RuntimeError(result["exceptionDetails"])


def wait_for_t1_control() -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = BROWSER.call(
            "Runtime.evaluate",
            expression='document.getElementById("btnT1Start")?.disabled === false',
            returnByValue=True,
        )
        if result["result"].get("value") is True:
            return
        time.sleep(0.1)
    raise SystemExit("逾時：網頁尚未啟用「啟動 T1」按鈕")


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

    try:
        if BROWSER:
            wait_for_t1_control()
            click("""(() => {
                if (!document.getElementById("btnStart").disabled) throw Error("Flow start is enabled");
                document.getElementById("btnT1Start").click();
            })()""")
        elif not page.post("/api/t1/start")["ok"]:
            raise SystemExit("無法啟動 T1")
        return run_flow(page, args)
    finally:
        state = page.state()
        if state["flow_active"]:
            page.post("/api/stop")
            wait(page, lambda s: not s["flow_active"], 60, "T2–T5 結束")
        if page.state()["t1"]["active"]:
            if not page.post("/api/t1/stop", {"confirmed": True})["ok"]:
                raise SystemExit("無法關閉 T1")
            state = wait(page, lambda s: not s["t1"]["active"], 20, "T1 結束")
            if state["t1"].get("warning"):
                raise SystemExit(state["t1"]["warning"])
            shot("40-t1-stopped")


def run_flow(page: Page, args: argparse.Namespace) -> int:
    wait(page, lambda s: s["t1"]["can_start_flow"], 20, "T1 運行中")
    shot("00-t1-running")
    if BROWSER:
        click("""(() => {
            const button = document.getElementById("btnStart");
            if (!button.disabled) throw Error("Missing confirmations");
            for (const id of ["okT1", "okGrip"]) document.getElementById(id).click();
            if (button.disabled) throw Error("Flow start is disabled");
            button.click();
        })()""")
    elif not page.post("/api/start", {"t1_ready": True, "gripper_empty": True})["ok"]:
        raise SystemExit("無法啟動 T2–T5")
    gripper_confirmed = 0

    def pump(state: dict) -> bool:
        nonlocal gripper_confirmed
        flow = state["flow"]
        if state["state"] == "running" and state["person"] == "present" and \
                any(x["state"] == "paused" for x in state["steps"]):
            shot("02-person-present-step-paused")
        if state["state"] == "running" and (flow.get("clear_remaining_s") or 0) > 0.3 and \
                "02-person-present-step-paused" in TAKEN:
            shot("03-clear-countdown")
        if state["state"] == "running" and state["steps"][2]["state"] == "running":
            shot("01-t4-running")
        if state["state"] == "running" and state["steps"][3]["state"] == "running":
            shot("04-t5-running")
        if flow.get("awaiting_empty_gripper"):
            shot("05-t5-gripper-confirm")
            time.sleep(1.0)                      # a person checks the gripper first
            print("按下「夾爪已確認為空」", page.post("/api/confirm-gripper"))
            gripper_confirmed += 1
        return False

    ok = False
    if args.scenario == "full":
        state = wait(page, lambda s: pump(s) or s["state"] in FINISHED, args.timeout, "session end")
        ok = state["state"] == "completed" and state["t1"]["state"] == "running"
        shot("06-completed-folders")
    elif args.scenario == "stop":
        wait(page, lambda s: step_state(s, "T4") == "running", args.timeout, "T4 running")
        shot("10-stop-before")
        if page.post("/api/t1/stop", {"confirmed": True})["ok"]:
            raise SystemExit("T2–T5 運行時關閉 T1 應被拒絕")
        print("按下停止", page.post("/api/stop"))
        state = wait(page, lambda s: s["state"] in FINISHED and not s["flow_active"], 60,
                     "stopped and workflow cleanup")
        time.sleep(10)                            # no step may start again by itself
        after = page.state()
        shot("11-stopped")
        ok = state["state"] == "stopped" and after["state"] == "stopped" and \
            after["event_total"] == state["event_total"] and after["t1"]["state"] == "running"
    elif args.scenario == "crash":
        wait(page, lambda s: step_state(s, "T4") == "running", args.timeout, "T4 running")
        (ROOT / "crash_T4").touch()
        state = wait(page, lambda s: s["state"] in FINISHED, 60, "fault")
        time.sleep(10)
        after = page.state()
        shot("20-unexpected-exit")
        ok = state["state"] == "fault" and state["alert"]["kind"] == "unexpected_exit" and \
            after["event_total"] == state["event_total"]
    else:
        wait(page, lambda s: step_state(s, "T2") == "running", args.timeout, "T2 running")
        (ROOT / "crash_T1").touch()
        state = wait(page, lambda s: s["state"] in FINISHED and not s["flow_active"], 60,
                     "T1 fault and workflow cleanup")
        shot("30-t1-exit")
        after = page.state()
        refused = not page.post("/api/start", {"t1_ready": True, "gripper_empty": True})["ok"]
        ok = (state["state"] == "fault" and state["alert"]["kind"] == "t1_exit"
              and after["t1"]["state"] == "ended" and "請確認遙控器與控制器" in after["t1"]["warning"]
              and all(step["state"] != "running" for step in after["steps"])
              and refused)
    state = page.state()
    print(f"最終狀態 {state['state']}；警示 {state['alert']}；夾爪確認按鈕 {gripper_confirmed} 次")
    print(f"掃描資料夾 {state['flow'].get('scan_recording')}\n抓放資料夾 {state['flow'].get('pipeline_session')}")
    for event in state["events"]:
        print(event["t"][11:23], event["stage"] or "-", event["level"], event["text"])
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
