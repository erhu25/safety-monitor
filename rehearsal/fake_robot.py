#!/usr/bin/env python3
"""Simulated T2-T5 output for the rehearsal. It moves nothing and talks to nothing.

Usage (called by fake_ssh.py): fake_robot.py STEP "<documented command line>"
Timing (seconds) comes from FAKE_T4_S and FAKE_T5_S. A file FAKE_ROBOT_DIR/crash_<STEP> makes that
step exit with code 1 at its next tick, once (an unexpected exit).
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import select
import signal
import sys
import time

ROOT = Path(os.environ.get("FAKE_ROBOT_DIR", "/tmp/safety-monitor-rehearsal"))
WORK = ROOT / "tm20s_ws" / "scan_data"
signal.signal(signal.SIGINT, lambda *_: os._exit(130))     # quiet stop, like a process that handles Ctrl-C
step, command = sys.argv[1], sys.argv[2]
words = shlex.split(command.split("PYTHONNOUSERSITE=1", 1)[-1])


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def argument(name: str) -> str:
    return words[words.index(name) + 1]


def maybe_crash() -> None:
    marker = ROOT / f"crash_{step}"
    if marker.exists():
        marker.unlink()
        print(f"[ERROR] {step} simulated controller error", flush=True)
        sys.exit(1)


def progress(label: str, seconds: float) -> None:
    ticks = max(1, int(seconds / 0.5))
    for i in range(1, ticks + 1):
        print(f"{label} {i}/{ticks}", flush=True)
        time.sleep(0.5)
        maybe_crash()


if step == "T1":
    ready = ROOT / "t1_ready"
    ready.touch()
    try:
        print("[INFO] T1 simulated driver running", flush=True)
        while True:
            maybe_crash()
            readable, _, _ = select.select([sys.stdin], [], [], 0.2)
            if readable:
                data = os.read(sys.stdin.fileno(), 4096)
                if not data or b"\x03" in data:
                    sys.exit(130)
    finally:
        ready.unlink(missing_ok=True)
elif step == "T2":
    print("[INFO] [launch]: process started with pid [4242]", flush=True)
    while True:
        maybe_crash()
        time.sleep(0.5)
elif step == "T3":
    marker = ROOT / "scan-done"
    marker.unlink(missing_ok=True)
    anchor = argument("--anchor-session")
    folder = WORK / "pipe_scan_rgbd" / f"scan_{stamp()}_{anchor[-8:]}"
    folder.mkdir(parents=True)
    (folder / "anchor.txt").write_text(anchor + "\n")
    print("SCAN_RGBD_WAITING", flush=True)
    while not marker.exists():
        maybe_crash()
        time.sleep(0.2)
    print(f"SCAN_RGBD_COMPLETE: {folder}", flush=True)
elif step == "T4":
    progress("SCAN point", float(os.environ.get("FAKE_T4_S", "12")))
    print("COMPLETE", flush=True)
    (ROOT / "scan-done").touch()
elif step == "T5":
    recording = Path(argument("--scan-recording"))
    folder = WORK / "pipe_pick_place_pipeline" / f"pipeline_{stamp()}"
    (folder / "overlays").mkdir(parents=True)
    (folder / "scan_recording.txt").write_text(f"{recording}\n")
    for name in ("grasp_grounded_sam.png", "place_apriltag.png"):
        (folder / "overlays" / name).write_bytes(b"")
    print(f"PIPELINE_SESSION: {folder}", flush=True)
    if not recording.is_dir():
        print(f"[ERROR] scan recording not found: {recording}", flush=True)
        sys.exit(3)
    progress("PICK_PLACE", float(os.environ.get("FAKE_T5_S", "10")))
    print('PIPELINE_RESULT: {"status": "PICK_PLACE_COMMANDS_COMPLETE"}', flush=True)
else:
    sys.exit(2)
