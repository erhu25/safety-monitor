#!/usr/bin/env python3
"""Stand-in for `ssh` in the rehearsal and in the tests: no network, no arm host.

It logs every command it receives (JSON lines, FAKE_ROBOT_DIR/ssh-commands.jsonl), then runs the
real process supervisor locally with the step replaced by rehearsal/fake_robot.py. The step is
chosen by the documented command text, so a wrong command shows up as an unknown step.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import sys

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("FAKE_ROBOT_DIR", "/tmp/safety-monitor-rehearsal"))
STEPS = (("start_robot.sh", "T1"), ("live_mapping.launch.py", "T2"),
         ("record_scan_pick_place.py", "T3"), ("tm20s_direct_scan.py", "T4"),
         ("run_pipe_pick_place.py", "T5"))


def log(entry: dict) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    entry = {"t": datetime.now(timezone.utc).isoformat(), **entry}
    with (ROOT / "ssh-commands.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main() -> int:
    argv = sys.argv[1:]
    remote, host, options = argv[-1], argv[-2], argv[:-2]
    if remote.startswith("pgrep "):                      # T1 startup probe (read-only)
        down = not (ROOT / "t1_ready").exists()
        log({"kind": "probe", "host": host, "options": options, "command": remote, "exit": int(down)})
        return 1 if down else 0
    parts = shlex.split(remote)
    if len(parts) == 3 and parts[:2] == ["bash", "-c"] and "start_robot.sh" in parts[2] and "-tt" in options:
        log({"kind": "step", "step": "T1", "host": host, "options": options, "command": parts[2],
             "terminal": True})
        os.execv(sys.executable, [sys.executable, str(HERE / "fake_robot.py"), "T1", parts[2]])
    if len(parts) != 6 or parts[1] != "-c":
        log({"kind": "unknown", "host": host, "options": options, "command": remote})
        return 2
    _, _, code, nonce, command, lease = parts
    inner = shlex.split(command)[-1]                     # the `cd … && source … && … args` line
    step = next((name for key, name in STEPS if key in inner), None)
    log({"kind": "step", "step": step, "host": host, "options": options, "command": inner,
         "terminal": "-tt" in options})
    if step is None:
        return 2
    robot = f"exec {shlex.quote(sys.executable)} {shlex.quote(str(HERE / 'fake_robot.py'))} " \
            f"{step} {shlex.quote(inner)}"
    os.execv(sys.executable, [sys.executable, "-c", code, nonce, f"bash -c {shlex.quote(robot)}", lease])


if __name__ == "__main__":
    raise SystemExit(main())
