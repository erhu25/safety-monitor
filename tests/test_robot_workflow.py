import json
import os
import pty
import re
import select
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from test_dry_run import heartbeat


ROOT = Path(__file__).resolve().parents[1]


class RobotWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.result = subprocess.run(
            [sys.executable, str(ROOT / "robot_workflow.py")],
            cwd=ROOT, capture_output=True, text=True, timeout=5,
        )

    def test_default_only_prints_all_five_commands(self):
        self.assertEqual(self.result.returncode, 0, self.result.stderr)
        output = self.result.stdout
        self.assertEqual([line[:2] for line in output.splitlines()],
                         ["T1", "T2", "T3", "T4", "T5"])
        self.assertIn("start_robot.sh", output)
        self.assertIn("live_mapping.launch.py", output)
        self.assertIn("--record-only", output)
        self.assertIn("--return-from-current", output)
        self.assertIn("SCAN_RGBD_COMPLETE", output)


    def test_operator_confirmation_requires_fresh_complete_terminal_input(self):
        from robot_workflow import operator_confirmed_empty_gripper

        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        with os.fdopen(slave) as terminal, patch("sys.stdin", terminal):
            os.write(master, b"EMPTY\n")
            self.assertTrue(select.select([terminal], [], [], 1)[0])
            self.assertFalse(operator_confirmed_empty_gripper(prompt=True))
            os.write(master, b"EMPTY\x04")
            self.assertTrue(select.select([terminal], [], [], 1)[0])
            self.assertFalse(operator_confirmed_empty_gripper(prompt=False))
            os.write(master, b"EMPTY\n")
            self.assertTrue(select.select([terminal], [], [], 1)[0])
            self.assertTrue(operator_confirmed_empty_gripper(prompt=False))


class FakeProcess:
    def __init__(self, step, args, events):
        self.step = step
        self.args = args
        self.events = events
        self.output = []
        self.returncode = None
        self.may_have_started = True

    def read(self):
        output, self.output = self.output, []
        return output, self.returncode

    def keepalive(self):
        pass

    def stop(self):
        self.events.append(("stop", self.step))
        self.returncode = 125
        return [], self.returncode, True


class SequencingTests(unittest.TestCase):
    def setUp(self):
        from robot_workflow import Workflow
        from robot_commands import Config

        self.events = []
        self.processes = {}
        self.config = Config.load(ROOT / "config.example.json")
        self.workflow = Workflow(self.config, self.start)
        self.seq = 0
        self.t = -0.5

    def start(self, step, args):
        process = FakeProcess(step, args, self.events)
        self.processes[step] = process
        self.events.append(("start", step))
        return process

    def tick(self, *, occupied=False):
        self.seq += 1
        self.t += 0.5
        self.workflow.tick(
            heartbeat(self.seq, self.seq + 3, human=occupied), self.t,
        )

    def clear_for_three_seconds(self):
        for _ in range(6):
            self.tick()

    def start_recording(self):
        self.tick()
        self.tick()
        self.clear_for_three_seconds()
        self.processes["T2"].output = ["[INFO] [node]: process started with pid [1]"]
        self.tick()

    def start_scan(self):
        self.start_recording()
        self.processes["T3"].output = ["SCAN_RGBD_WAITING"]
        self.tick()

    def finish_scan(self, name):
        path = f"{self.config.workspace}/scan_data/pipe_scan_rgbd/{name}"
        self.processes["T3"].output = [f"SCAN_RGBD_COMPLETE: {path}"]
        self.processes["T3"].returncode = 0
        self.processes["T4"].output = ["COMPLETE"]
        self.processes["T4"].returncode = 0
        self.tick()
        return path

    def test_t2_interruption_restarts_map_after_clear(self):
        self.tick()
        self.tick()
        self.clear_for_three_seconds()
        self.tick(occupied=True)
        self.assertEqual(self.events, [("start", "T2"), ("stop", "T2")])
        self.tick()
        self.clear_for_three_seconds()
        self.assertEqual(self.events[-1], ("start", "T2"))

    def test_t3_interruption_restarts_recorder_with_new_anchor(self):
        self.start_recording()
        old = self.processes["T3"].args
        self.tick(occupied=True)
        self.assertEqual(self.events[-1], ("stop", "T3"))
        self.tick()
        self.clear_for_three_seconds()
        self.assertNotEqual(self.processes["T3"].args, old)
        self.assertEqual(self.events.count(("start", "T2")), 1)

    def test_scan_restarts_with_fresh_recording_after_three_clear_seconds(self):
        self.start_scan()
        old = self.processes["T3"].args
        self.tick(occupied=True)
        self.assertEqual(self.events[-2:], [("stop", "T4"), ("stop", "T3")])
        self.tick()
        for _ in range(5):
            self.tick()
        self.assertEqual(self.events[-1], ("stop", "T3"))
        self.tick()
        self.assertNotEqual(self.processes["T3"].args, old)
        self.processes["T3"].output = ["SCAN_RGBD_WAITING"]
        self.tick()
        path = self.finish_scan("scan_new")
        args = self.processes["T5"].args
        self.assertEqual(args[args.index("--scan-recording") + 1], path)
        self.assertEqual(self.events.count(("start", "T2")), 1)

    def test_controller_exit_while_occupied_latches_fault(self):
        from robot_workflow import WorkflowError

        self.start_scan()
        self.processes["T4"].returncode = 0
        with self.assertRaisesRegex(WorkflowError, "遙控器"):
            self.tick(occupied=True)
        with self.assertRaises(WorkflowError):
            self.tick()
        self.assertNotIn(("start", "T5"), self.events)

    def test_pick_interruption_waits_for_operator_when_gripper_state_is_unknown(self):
        self.start_scan()
        path = self.finish_scan("scan_first")
        self.tick(occupied=True)
        self.assertEqual(self.events[-1], ("stop", "T5"))
        self.tick()
        self.clear_for_three_seconds()
        self.assertEqual(self.events.count(("start", "T5")), 1)
        self.workflow.confirm_empty_gripper()
        self.tick()
        self.assertEqual(self.events.count(("start", "T5")), 2)
        self.assertIn(path, self.processes["T5"].args)

    def test_pick_restarts_after_three_clear_seconds_if_never_started(self):
        self.start_scan()
        path = self.finish_scan("scan_first")
        self.processes["T5"].may_have_started = False
        self.tick(occupied=True)
        for _ in range(6):
            self.tick()
        self.assertEqual(self.events.count(("start", "T5")), 1)
        self.tick()
        self.assertEqual(self.events.count(("start", "T5")), 2)
        self.assertIn(path, self.processes["T5"].args)

    def test_pick_reused_pipeline_session_is_rejected(self):
        from robot_workflow import WorkflowError

        self.start_scan()
        self.finish_scan("scan_first")
        marker = (f"PIPELINE_SESSION: {self.config.workspace}/scan_data/"
                  "pipe_pick_place_pipeline/pipeline_first")
        self.processes["T5"].output = [marker]
        self.tick(occupied=True)
        self.workflow.confirm_empty_gripper()
        self.tick()
        self.clear_for_three_seconds()
        self.processes["T5"].output = [marker]
        with self.assertRaisesRegex(WorkflowError, "PIPELINE_SESSION"):
            self.tick()

    def test_pick_self_exit_during_stop_does_not_restart(self):
        from robot_workflow import WorkflowError

        self.start_scan()
        self.finish_scan("scan_first")
        pick = self.processes["T5"]
        with patch.object(pick, "stop", return_value=([], 125, False)):
            with self.assertRaisesRegex(WorkflowError, "遙控器"):
                self.tick(occupied=True)
        self.assertEqual(self.events.count(("start", "T5")), 1)

    def test_pick_that_finishes_during_stop_is_not_repeated(self):
        self.start_scan()
        self.finish_scan("scan_first")
        pick = self.processes["T5"]
        lines = [
            f"PIPELINE_SESSION: {self.config.workspace}/scan_data/pipe_pick_place_pipeline/pipeline_done",
            'PIPELINE_RESULT: {"status": "PICK_PLACE_COMMANDS_COMPLETE"}',
        ]
        with patch.object(pick, "stop", return_value=(lines, 0, False)):
            self.tick(occupied=True)
        self.tick()
        self.clear_for_three_seconds()
        self.assertTrue(self.workflow.completed)
        self.assertEqual(self.events.count(("start", "T5")), 1)

    def test_pick_completion_requires_session_result_and_clean_exit(self):
        self.start_scan()
        self.finish_scan("scan_first")
        pick = self.processes["T5"]
        pick.output = [
            f"PIPELINE_SESSION: {self.config.workspace}/scan_data/pipe_pick_place_pipeline/pipeline_test",
            'PIPELINE_RESULT: {"status": "PICK_PLACE_COMMANDS_COMPLETE"}',
        ]
        self.tick()
        self.assertFalse(self.workflow.completed)
        pick.returncode = 0
        self.tick()
        self.assertTrue(self.workflow.completed)

    def test_recording_path_outside_scan_directory_is_rejected(self):
        from robot_workflow import WorkflowError

        self.start_scan()
        self.processes["T3"].output = ["SCAN_RGBD_COMPLETE: /tmp/scan_stale"]
        self.processes["T3"].returncode = 0
        with self.assertRaises(WorkflowError):
            self.tick()
        self.assertNotIn(("start", "T5"), self.events)


FAKE_SSH = """import json
import os
from pathlib import Path
import shlex
import sys
import time

root = Path(os.environ["FAKE_SSH_DIR"])
remote = shlex.split(sys.argv[-1])
driver = remote[0] == "bash"
command = remote[-1] if driver else shlex.split(remote[-2])[-1]
with (root / "commands.jsonl").open("a") as log:
    print(json.dumps([sys.argv[-2], command]), file=log)
if driver:
    sys.exit(0)
nonce = remote[-3]
print(f"SAFETY_MONITOR_READY:{nonce}", flush=True)
assert os.read(0, 1)
workspace = "/example/remote-home/tm20s_ws"
code = 0
if "live_mapping.launch.py" in command:
    print("[INFO] process started with pid [42]", flush=True)
    sys.stdin.read()
    code = 125
elif "record_scan_pick_place.py" in command:
    print("SCAN_RGBD_WAITING", flush=True)
    deadline = time.monotonic() + 4
    while not (root / "scan-done").exists():
        if time.monotonic() > deadline:
            sys.exit(2)
        time.sleep(0.01)
    print(f"SCAN_RGBD_COMPLETE: {workspace}/scan_data/pipe_scan_rgbd/scan_round", flush=True)
elif "tm20s_direct_scan.py" in command:
    (root / "scan-done").touch()
    print("COMPLETE", flush=True)
else:
    first = not (root / "first-pick").exists()
    suffix = 1 if first else 2
    print(f"PIPELINE_SESSION: {workspace}/scan_data/pipe_pick_place_pipeline/pipeline_{suffix}",
          flush=True)
    if first:
        (root / "first-pick").touch()
        sys.stdin.read()
        code = 125
    else:
        print('PIPELINE_RESULT: {"status": "PICK_PLACE_COMMANDS_COMPLETE"}', flush=True)
marker = "INTERRUPTED" if code == 125 else "STOPPED"
print(f"SAFETY_MONITOR_{marker}:{nonce}", flush=True)
sys.exit(code)
"""


class SSHCommandTests(unittest.TestCase):
    def test_execute_sends_documented_commands_and_retries_pick_with_same_recording(self):
        from robot_workflow import main

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            config = json.loads((ROOT / "config.example.json").read_text())
            config["ssh_host"] = "configured-arm"
            config_path = folder / "config.json"
            config_path.write_text(json.dumps(config))
            transcript = folder / "commands.jsonl"
            fake_ssh = folder / "ssh"
            fake_ssh.write_text("#!" + sys.executable + "\n" + FAKE_SSH)
            fake_ssh.chmod(0o700)

            seq = 0
            interrupt_until = None
            deadline = time.monotonic() + 14

            def status(_):
                nonlocal seq, interrupt_until
                now = time.monotonic()
                if now > deadline:
                    return None
                seq += 1
                if interrupt_until is None and (folder / "first-pick").exists():
                    interrupt_until = now + 0.2
                return heartbeat(seq, seq + 3, human=(
                    interrupt_until is not None and now < interrupt_until
                ))

            argv = ["robot_workflow.py", "--config", str(config_path)]
            env = {"PATH": f'{folder}:{os.environ["PATH"]}', "FAKE_SSH_DIR": directory}
            with patch.dict(os.environ, env):
                dry = subprocess.run([sys.executable, *argv], cwd=ROOT, capture_output=True,
                                     text=True, timeout=5)
                self.assertEqual(dry.returncode, 0, dry.stderr)
                self.assertFalse(transcript.exists())
                with patch("sys.argv", argv + ["--execute", "--driver-only"]):
                    self.assertEqual(main(), 1)  # Standalone T1 exit is reported.
                with (patch("sys.argv", argv + ["--execute", "--empty-gripper-confirmed"]),
                      patch("robot_workflow.read_status", side_effect=status),
                      patch("robot_workflow.operator_confirmed_empty_gripper",
                            return_value=True),
                      self.assertLogs(level="INFO") as logs):
                    result = main()
                self.assertEqual(result, 0, "\n".join(logs.output))

            calls = [json.loads(line) for line in transcript.read_text().splitlines()]
            self.assertEqual([call[0] for call in calls], ["configured-arm"] * 6)
            commands = [call[1] for call in calls]
            ros = (
                "cd /example/remote-home/tm20s_ws && "
                "source /opt/ros/humble/setup.bash && "
                "source /example/remote-home/tm_ws/install/setup.bash && "
                "source /example/remote-home/tm20s_ws/install/setup.bash && "
                "export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=0 && "
            )
            self.assertEqual(commands[0], "export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=0 && "
                             "PYTHONNOUSERSITE=1 /example/remote-home/sensor_bringup/start_robot.sh")
            self.assertEqual(commands[1], ros + "PYTHONNOUSERSITE=1 ros2 launch "
                             "collab_mapping_ros live_mapping.launch.py start_rviz:=true")
            self.assertRegex(commands[2], "^" + re.escape(
                ros + "PYTHONNOUSERSITE=1 /usr/bin/python3 scripts/record_scan_pick_place.py "
                "--anchor-session pipe_chair_") + r"\d{8}_\d{6}_\d{6}_[a-f0-9]{8} --record-only$")
            self.assertEqual(commands[3], ros + "PYTHONNOUSERSITE=1 /usr/bin/python3 "
                             "scripts/tm20s_direct_scan.py --return-from-current "
                             "--require-project-speed 100 --execute")
            pick = (ros + "PYTHONNOUSERSITE=1 /usr/bin/python3 scripts/run_pipe_pick_place.py "
                    "--scan-recording /example/remote-home/tm20s_ws/scan_data/pipe_scan_rgbd/scan_round "
                    "--empty-gripper-confirmed --execute --auto")
            self.assertEqual(commands[4:], [pick, pick])
            sessions = [line.rsplit("/", 1)[-1] for line in logs.output
                        if "[T5] PIPELINE_SESSION:" in line]
            self.assertEqual(sessions, ["pipeline_1", "pipeline_2"])
