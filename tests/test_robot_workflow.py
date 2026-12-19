from pathlib import Path
import subprocess
import sys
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

    def test_missing_stale_or_uncertain_detection_counts_as_a_person(self):
        self.start_scan()
        self.assertEqual(self.events[-1], ("start", "T4"))
        for data in (None, b"Human,false\n", heartbeat(99, 99, age="1.5")):
            self.workflow.tick(data, self.t + 0.5)
            self.t += 0.5
            self.assertEqual(self.events[-2:], [("stop", "T4"), ("stop", "T3")], data)
            self.assertEqual(self.workflow.step_state["T4"], "paused")
            self.start_scan_after_clear()
            self.events.clear()

    def start_scan_after_clear(self):
        for _ in range(3):
            self.tick()
        self.clear_for_three_seconds()
        self.processes["T3"].output = ["SCAN_RGBD_WAITING"]
        self.tick()

    def test_step_states_follow_the_flow(self):
        self.start_scan()
        self.assertEqual(self.workflow.step_state,
                         {"T2": "running", "T3": "running", "T4": "running", "T5": "pending"})
        self.finish_scan("scan_first")
        self.assertEqual(self.workflow.step_state["T4"], "done")
        self.tick(occupied=True)
        self.assertEqual(self.workflow.step_state["T5"], "paused")

    def test_user_stop_stops_only_the_current_steps_and_never_restarts(self):
        self.start_scan()
        self.workflow.user_stop()
        self.assertEqual(self.events[-3:], [("stop", "T4"), ("stop", "T3"), ("stop", "T2")])
        starts = self.events.count(("start", "T5")) + self.events.count(("start", "T2"))
        for _ in range(12):
            self.tick()
        self.assertEqual(self.events.count(("start", "T2")) + self.events.count(("start", "T5")),
                         starts)
