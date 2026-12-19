#!/usr/bin/env python3
"""Compare the commands the fake ssh captured with the operator document (jacob-test.md).

    python3 rehearsal/compare_commands.py DOC.md FAKE_ROBOT_DIR/ssh-commands.jsonl WORKSPACE [CONFIG]

The document uses ~/tm20s_ws, ~/sensor_bringup, "$(date ...)" and $scan_recording. They are
replaced by the configured workspace and by the values seen in the capture before comparing,
so everything else (cd, source, export, flags, order) has to match word for word.
Exit 0 = every step matches. Prints one line per step and a short summary.
"""

import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

HEADING = re.compile(r"^(\d)．TM20S｜")
ENV = "export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=0"


def documented(path: Path) -> dict[str, list[str]]:
    """T1..T5 -> command lines of the code blocks, continuation lines joined."""
    steps: dict[str, list[str]] = {}
    current = None
    pending = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        heading = raw.strip().replace("**", "")
        match = HEADING.match(heading)
        if match:
            current = f"T{match.group(1)}"
            steps[current] = []
            continue
        if re.match(r"^\d+．", heading):
            current = None
        line = raw.strip()
        if current is None or not line:
            continue
        if line.endswith("\\"):
            pending += line[:-1].strip() + " "
            continue
        line = (pending + line).strip()
        pending = ""
        if re.match(r"^(cd|source|export|PYTHONNOUSERSITE|scan_recording=)", line):
            steps[current].append(line)
    return steps


def normalise(lines: list[str], workspace: str, home: str, recording: str | None) -> str:
    out = []
    for line in lines:
        if line.startswith("scan_recording="):
            continue
        line = line.replace("~/tm20s_ws", workspace).replace("~/tm_ws", f"{home}/tm_ws")
        line = line.replace("~/sensor_bringup", f"{home}/sensor_bringup")
        line = line.replace('"$scan_recording"', recording or "$scan_recording")
        out.append(line)
    return " && ".join(out)


def main() -> int:
    doc, log, workspace = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].rstrip("/")
    config = sys.argv[4] if len(sys.argv) > 4 else str(Path(__file__).with_name("config.rehearsal.json"))
    home = workspace.rsplit("/", 1)[0]
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    captured: dict[str, list[dict]] = {}
    for row in rows:
        if row["kind"] == "step":
            captured.setdefault(row["step"], []).append(row)
    steps = documented(doc)
    failures = 0
    for name in ("T1", "T2", "T3", "T4", "T5"):
        lines = steps.get(name, [])
        if name == "T5":      # the document says "沿用 T3": the same terminal, so T3's cd / source / export lines apply
            lines = [line for line in steps.get("T3", []) if not line.startswith("PYTHONNOUSERSITE")] + lines
        if name == "T1":
            # T1 is the operator's own terminal. Its command is what `robot_workflow.py --driver-only` prints.
            printed = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1] / "robot_workflow.py"),
                 "--config", config, "--driver-only"], capture_output=True, text=True, check=True).stdout
            invocation = shlex.split(printed.split("  ", 1)[1])
            actual = shlex.split(invocation[-1])[-1]
            expected = normalise(lines, workspace, home, None)
            same = " ".join(shlex.split(expected)) == " ".join(shlex.split(actual))
            failures += not same
            print(f"T1 {'相同' if same else '不同'}（操作者終端，取自 robot_workflow.py --driver-only）")
            if not same:
                print(f"  文件：{expected}\n  輸出：{actual}")
            continue
        for index, row in enumerate(captured.get(name, []), 1):
            recording = None
            if name == "T5":
                recording = row["command"].split("--scan-recording ")[1].split()[0]
            expected = normalise(lines, workspace, home, recording)
            if name == "T3":
                expected = expected.replace(
                    '"pipe_chair_$(date +%Y%m%d_%H%M%S)"',
                    re.search(r"--anchor-session (\S+)", row["command"]).group(1))
            actual = row["command"]
            if name == "T5":
                actual = actual.replace(" --empty-gripper-confirmed --execute --auto",
                                        " --empty-gripper-confirmed --execute --auto")
            same = " ".join(shlex.split(expected)) == " ".join(shlex.split(actual))
            failures += not same
            print(f"{name}#{index} {'相同' if same else '不同'}")
            if not same:
                print(f"  文件：{expected}\n  捕捉：{actual}")
    print("PASS" if not failures else f"FAIL（{failures} 筆不同）")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
