"""Session behaviour with a fake detection and fake step processes (no ssh, no model)."""

from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import session as session_module
from robot_commands import Config
from robot_workflow import WorkflowError
from session import Session
from test_dry_run import heartbeat

ROOT = Path(__file__).resolve().parents[1]


class FakeDetector:
    """Stands in for the stage 20 detection process; `exit_code` ends it."""

    def __init__(self, status_file: Path | None, *, write_status=True, exit_code=None):
        self.exit_code = exit_code
        self.lines = ["fake detection"]
        self.stopped = False
        self.status_file, self.write_status = status_file, write_status

    def poll(self):
        return self.exit_code

    def stop(self):
        self.stopped = True
        return 0 if self.exit_code is None else self.exit_code


class FakeStep:
    def __init__(self, step, args, log):
        self.step, self.args, self.log = step, args, log
        self.output, self.returncode, self.may_have_started = [], None, True

    def read(self):
        out, self.output = self.output, []
        return out, self.returncode

    def keepalive(self):
        pass

    def stop(self):
        self.log.append(("stop", self.step))
        self.returncode = 125
        return [], 125, True


class FakeDriver:
    state = "running"

    def view(self):
        return {"state": self.state, "can_start_flow": self.state == "running"}


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = patch.object(session_module, "POLL_S", 0.002)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.log, self.steps = [], {}
        self.seq = 0
        self.occupied = False
        self.data = "fresh"          # fresh | none | stale
        self.t = 0.0
        self.driver = FakeDriver()
        self.detector = None
        self.config = Config.load(ROOT / "config.example.json")

    def starter(self, step, args):
        process = FakeStep(step, args, self.log)
        self.steps[step] = process
        self.log.append(("start", step))
        return process

    def make(self, *, detector_exit=None, mode="rehearse", **extra):
        def factory(run, warring):
            self.detector = FakeDetector(warring / "current.txt", exit_code=detector_exit)
            return self.detector

        def reader(_):
            if self.data == "none":
                return None
            self.seq += 1
            self.t += 0.5            # simulated seconds per poll
            age = "1.5" if self.data == "stale" else "0.2"
            return heartbeat(self.seq, self.seq + 3, human=self.occupied, age=age)

        return Session(self.config, mode=mode, run_root=Path(self.tmp.name),
                       live_config=ROOT / "configs" / "live_capture.json",
                       detector_factory=factory, starter=self.starter, status_reader=reader,
                       driver=self.driver, clock=lambda: self.t, **extra)

    def until(self, session, predicate, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.005)
        self.fail(f"timeout; state={session.state}; log={self.log[-6:]}; "
                  f"alert={session.alert}")

    def start(self, session):
        session.start(t1_ready=True, gripper_empty=True)

    def test_start_needs_both_operator_confirmations(self):
        session = self.make()
        for flags in ((False, True), (True, False)):
            with self.assertRaises(WorkflowError):
                session.start(t1_ready=flags[0], gripper_empty=flags[1])
        self.assertEqual(session.state, "idle")

    def test_failed_detection_or_calibration_check_refuses_and_starts_no_step(self):
        session = self.make(detector_exit=2)
        self.start(session)
        session.join(10)
        self.assertEqual(session.state, "refused")
        self.assertEqual(session.alert["kind"], "start_refused")
        self.assertEqual(self.log, [])

    def test_live_mode_without_a_calibration_to_reuse_is_refused(self):
        session = Session(self.config, mode="live", run_root=Path(self.tmp.name),
                          live_config=ROOT / "configs" / "live_capture.json",
                          starter=self.starter, reuse_calibration=None, driver=self.driver)
        self.start(session)
        session.join(10)
        self.assertEqual(session.state, "refused")
        self.assertIn("校正", session.alert["text"])
        self.assertEqual(self.log, [])

    def test_stale_missing_or_uncertain_detection_stops_the_step_and_clear_3s_resumes(self):
        session = self.make()
        self.start(session)
        self.until(session, lambda: ("start", "T2") in self.log)
        before = self.log.count(("start", "T2"))
        self.steps["T2"].output = ["[INFO] process started with pid [1]"]
        self.until(session, lambda: ("start", "T3") in self.log)
        for data in ("none", "stale"):
            self.data = data
            self.until(session, lambda: ("stop", "T3") in self.log)
            self.assertEqual(session.state, "running")
            self.assertEqual(session.view()["person"], "unknown")
            self.log.clear()
            self.data = "fresh"
            self.until(session, lambda: ("start", "T3") in self.log)
            self.steps["T2"] = self.steps["T2"]
        self.assertEqual(before, 1)
        session.stop()
        session.join(10)

    def test_manual_stop_confirms_exit_and_nothing_restarts(self):
        session = self.make()
        self.start(session)
        self.until(session, lambda: ("start", "T2") in self.log)
        session.stop()
        session.join(10)
        self.assertEqual(session.state, "stopped")
        self.assertIn(("stop", "T2"), self.log)
        starts = [entry for entry in self.log if entry[0] == "start"]
        time.sleep(0.2)
        self.assertEqual([entry for entry in self.log if entry[0] == "start"], starts)
        self.assertTrue(self.detector.stopped)

    def test_unexpected_step_exit_is_reported_and_never_retried(self):
        session = self.make()
        self.start(session)
        self.until(session, lambda: ("start", "T2") in self.log)
        self.steps["T2"].returncode = 1
        session.join(10)
        self.assertEqual(session.state, "fault")
        self.assertEqual(session.alert["kind"], "unexpected_exit")
        self.assertIn("遙控器", session.alert["text"])
        self.assertIn("控制器", session.alert["text"])
        self.assertEqual(self.log.count(("start", "T2")), 1)

    def test_detector_exit_while_running_stops_steps_and_does_not_retry(self):
        session = self.make()
        self.start(session)
        self.until(session, lambda: ("start", "T2") in self.log)
        self.detector.exit_code = 1
        session.join(10)
        self.assertEqual(session.state, "fault")
        self.assertEqual(session.alert["kind"], "detector_exit")
        self.assertIn(("stop", "T2"), self.log)
        self.assertEqual(self.log.count(("start", "T2")), 1)

    def test_t1_exit_is_reported_with_remote_controller_hint(self):
        session = self.make()
        self.start(session)
        self.until(session, lambda: ("start", "T2") in self.log)
        self.driver.state = "ended"
        session.join(10)
        self.assertEqual(session.state, "fault")
        self.assertEqual(session.alert["kind"], "t1_exit")
        self.assertIn("遙控器", session.alert["text"])
        self.assertIn("控制器", session.alert["text"])
        self.assertIn(("stop", "T2"), self.log)
        self.assertEqual(session.view()["steps"][0]["state"], "paused")

    def test_gripper_button_only_works_while_waiting(self):
        session = self.make()
        with self.assertRaises(WorkflowError):
            session.confirm_gripper()
        self.start(session)
        self.until(session, lambda: ("start", "T2") in self.log)
        with self.assertRaises(WorkflowError):
            session.confirm_gripper()
        session.stop()
        session.join(10)

    def test_full_round_with_pick_interruption_reuses_scan_and_needs_the_button(self):
        session = self.make()
        self.start(session)
        workspace = self.config.workspace

        def wait_start(step, count=1):
            self.until(session, lambda: self.log.count(("start", step)) >= count)

        wait_start("T2")
        self.steps["T2"].output = ["[INFO] process started with pid [1]"]
        wait_start("T3")
        self.steps["T3"].output = ["SCAN_RGBD_WAITING"]
        wait_start("T4")
        scan = f"{workspace}/scan_data/pipe_scan_rgbd/scan_one"
        self.steps["T3"].output = [f"SCAN_RGBD_COMPLETE: {scan}"]
        self.steps["T3"].returncode = 0
        self.steps["T4"].output, self.steps["T4"].returncode = ["COMPLETE"], 0
        wait_start("T5")
        self.occupied = True
        self.until(session, lambda: ("stop", "T5") in self.log)
        self.until(session, lambda: session.workflow.awaiting_empty_gripper)
        self.occupied = False
        time.sleep(0.2)
        self.assertEqual(self.log.count(("start", "T5")), 1)      # no start without the button
        session.confirm_gripper()
        wait_start("T5", 2)
        args = self.steps["T5"].args
        self.assertEqual(args[args.index("--scan-recording") + 1], scan)
        self.steps["T5"].output = [
            f"PIPELINE_SESSION: {workspace}/scan_data/pipe_pick_place_pipeline/pipeline_one",
            'PIPELINE_RESULT: {"status": "PICK_PLACE_COMMANDS_COMPLETE"}']
        self.steps["T5"].returncode = 0
        session.join(10)
        view = session.view()
        self.assertEqual(session.state, "completed")
        self.assertEqual(view["flow"]["scan_recording"], scan)
        self.assertTrue(view["flow"]["pipeline_session"].endswith("pipeline_one"))
        self.assertTrue(all(step["state"] == "done" for step in view["steps"]))


if __name__ == "__main__":
    unittest.main()
