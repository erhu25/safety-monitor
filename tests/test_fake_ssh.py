"""The whole flow through the real SSH layer and the supervisor, with a fake `ssh` that records every command."""

import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import session as session_module
from robot_commands import Config
from session import Session
from test_dry_run import heartbeat
from test_session import FakeDetector

ROOT = Path(__file__).resolve().parents[1]
ENV = "export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=0"


class FakeSSHFlowTests(unittest.TestCase):
    def test_commands_paths_and_recovery_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = json.loads((ROOT / "rehearsal" / "config.rehearsal.json").read_text())
            data["ssh_command"] = [sys.executable, str(ROOT / "rehearsal" / "fake_ssh.py")]
            data["workspace"] = f"{root}/tm20s_ws"
            data["driver_script"] = f"{root}/sensor_bringup/start_robot.sh"
            data["ros_setup"] = ["/opt/ros/humble/setup.bash", f"{root}/tm_ws/a.bash",
                                 f"{root}/tm20s_ws/b.bash"]
            config_path = root / "config.json"
            config_path.write_text(json.dumps(data))
            config = Config.load(config_path)

            state = {"occupied": False, "seq": 0}
            env = {"FAKE_ROBOT_DIR": str(root), "FAKE_T4_S": "1.5", "FAKE_T5_S": "2.5"}
            begin = time.monotonic()
            clock = lambda: (time.monotonic() - begin) * 6        # 3 clear seconds = 0.5 s real

            def reader(_):
                state["seq"] += 1
                return heartbeat(state["seq"], state["seq"] + 3, human=state["occupied"])

            session = Session(
                config, mode="rehearse", run_root=root / "runs",
                live_config=ROOT / "configs" / "live_capture.json",
                detector_factory=lambda run, warring: FakeDetector(warring / "current.txt"),
                status_reader=reader, clock=clock)
            (root / "runs").mkdir()
            log = root / "ssh-commands.jsonl"

            def steps():
                if not log.exists():
                    return []
                rows = [json.loads(line) for line in log.read_text().splitlines()]
                return [row for row in rows if row["kind"] == "step"]

            def until(predicate, what, timeout=40):
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    if predicate():
                        return
                    time.sleep(0.02)
                self.fail(f"{what}; state={session.state}; alert={session.alert}; "
                          f"steps={[row['step'] for row in steps()]}")

            with patch.dict(os.environ, env), patch.object(session_module, "POLL_S", 0.01):
                session.start_driver()
                try:
                    until(lambda: session.view()["t1"]["can_start_flow"], "T1 running")
                    session.start(t1_ready=True, gripper_empty=True)
                    # A person walks in during the first scan, then again during the first pick.
                    until(lambda: [r["step"] for r in steps()].count("T4") == 1, "first T4")
                    state["occupied"] = True
                    until(lambda: session.workflow.step_state["T4"] == "paused", "T4 paused")
                    self.assertEqual(session.view()["t1"]["state"], "running")
                    state["occupied"] = False
                    until(lambda: [r["step"] for r in steps()].count("T5") == 1, "first T5")
                    pipelines = root / "tm20s_ws/scan_data/pipe_pick_place_pipeline"
                    until(lambda: pipelines.is_dir() and any(pipelines.iterdir()), "T5 running")
                    state["occupied"] = True
                    until(lambda: session.workflow.awaiting_empty_gripper, "gripper wait")
                    state["occupied"] = False
                    time.sleep(1.0)
                    self.assertEqual([r["step"] for r in steps()].count("T5"), 1)
                    session.confirm_gripper()
                    session.join(60)
                    self.assertEqual(session.view()["t1"]["state"], "running")
                finally:
                    session.stop()
                    session.join(15)
                    if session.view()["t1"]["active"]:
                        session.stop_driver(confirmed=True)
                        until(lambda: session.view()["t1"]["state"] == "ended", "T1 stopped")
            self.assertEqual(session.state, "completed", session.alert)

            rows = steps()
            names = [row["step"] for row in rows]
            self.assertEqual(names.count("T1"), 1, "interruptions never restart T1")
            self.assertTrue(rows[0]["terminal"])
            self.assertEqual((names.count("T2"), names.count("T3"), names.count("T4"),
                              names.count("T5")), (1, 2, 2, 2))
            ros = (f"cd {root}/tm20s_ws && source /opt/ros/humble/setup.bash && "
                   f"source {root}/tm_ws/a.bash && source {root}/tm20s_ws/b.bash && "
                   f"{ENV} && PYTHONNOUSERSITE=1 ")
            by_step = {name: [r["command"] for r in rows if r["step"] == name] for name in set(names)}
            self.assertEqual(by_step["T1"], [f"{ENV} && PYTHONNOUSERSITE=1 {root}/sensor_bringup/start_robot.sh"])
            self.assertEqual(by_step["T2"], [ros + "ros2 launch collab_mapping_ros "
                                             "live_mapping.launch.py start_rviz:=true"])
            anchors = []
            for command in by_step["T3"]:
                match = re.fullmatch(re.escape(ros + "/usr/bin/python3 scripts/record_scan_pick_place.py "
                                               "--anchor-session ") + r"(pipe_chair_\d{8}_\d{6}_\d{6}_[0-9a-f]{8}) "
                                     r"--record-only", command)
                self.assertIsNotNone(match, command)
                anchors.append(match.group(1))
            self.assertEqual(len(set(anchors)), 2, "every scan restart uses a new anchor")
            for command in by_step["T4"]:
                self.assertEqual(command, ros + "/usr/bin/python3 scripts/tm20s_direct_scan.py "
                                 "--return-from-current --require-project-speed 100 --execute")
            recordings = [(root / "tm20s_ws/scan_data/pipe_scan_rgbd" / p.name).as_posix()
                          for p in (root / "tm20s_ws/scan_data/pipe_scan_rgbd").iterdir()]
            second_scan = next(p for p in recordings
                               if (Path(p) / "anchor.txt").read_text().strip() == anchors[1])
            self.assertEqual(by_step["T5"], [
                ros + "/usr/bin/python3 scripts/run_pipe_pick_place.py --scan-recording "
                f"{second_scan} --empty-gripper-confirmed --execute --auto"] * 2)
            forbidden = re.compile(r"restart|kill|arm-session|driver_restart|--actuate", re.I)
            for row in rows:
                self.assertIsNone(forbidden.search(row["command"]), row["command"])
            self.assertTrue(all(row["host"] == "rehearsal-arm" for row in rows))
            sessions = sorted((root / "tm20s_ws/scan_data/pipe_pick_place_pipeline").iterdir())
            self.assertEqual(len(sessions), 2)
            self.assertEqual({(s / "scan_recording.txt").read_text().strip() for s in sessions},
                             {second_scan}, "both picks use the scan of this round")


if __name__ == "__main__":
    unittest.main()
