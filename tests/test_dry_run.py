import unittest

from monitor import Monitor, calibration_valid
from workflow import Tick, run, simulate


def heartbeat(seq, frame, *, human=False, clear=3, session="1234abcd", age="0.2",
              tau=None):
    return (f"Human,{str(human).lower()}\n"
            f"v=1 session={session} seq={seq} wall_utc=2026-01-01T00:00:00Z "
            f"frame_n={frame} frame_tau={frame if tau is None else tau} "
            f"input_age_s={age} clear={clear}\n").encode("ascii")


class MonitorTests(unittest.TestCase):
    def test_first_clear_requires_new_heartbeat_and_frame(self):
        monitor = Monitor()
        self.assertEqual(monitor.observe(heartbeat(1, 3), 0), "awaiting_progress")
        self.assertEqual(monitor.observe(heartbeat(2, 4), 0.2), "clear")

    def test_duplicate_cannot_refresh_heartbeat(self):
        monitor = Monitor()
        monitor.observe(heartbeat(1, 3), 0)
        data = heartbeat(2, 4)
        monitor.observe(data, 0.2)
        self.assertEqual(monitor.observe(data, 1.2), "clear")
        self.assertEqual(monitor.observe(data, 1.21), "heartbeat_timeout")

    def test_live_writer_cannot_refresh_frozen_sensor(self):
        monitor = Monitor()
        monitor.observe(heartbeat(1, 3), 0)
        monitor.observe(heartbeat(2, 4), 0.2)
        self.assertEqual(monitor.observe(heartbeat(3, 4), 1.21), "no_new_frame")

    def test_presence_and_missing_data_inhibit(self):
        monitor = Monitor()
        self.assertEqual(monitor.observe(heartbeat(1, 3, human=True), 0), "occupied")
        for data in (None, b"Human,false\n", heartbeat(2, 4, age="nan"),
                     heartbeat(2, 4).replace(b"\n", b"\r\n"), b"x" * 4097):
            with self.subTest(data_type=type(data)):
                self.assertEqual(monitor.observe(data, 0.2), "missing_or_invalid")

    def test_replay_and_conflicting_duplicate_inhibit(self):
        monitor = Monitor()
        monitor.observe(heartbeat(1, 3), 0)
        monitor.observe(heartbeat(3, 5), 0.2)
        self.assertEqual(monitor.observe(heartbeat(2, 4), 0.4), "regression")
        self.assertEqual(monitor.observe(heartbeat(3, 6), 0.5), "regression")
        self.assertEqual(monitor.observe(heartbeat(4, 6, tau=4), 0.6),
                         "regression")

    def test_new_session_and_bad_clear(self):
        monitor = Monitor()
        monitor.observe(heartbeat(1, 3), 0)
        monitor.observe(heartbeat(2, 4), 0.2)
        self.assertEqual(monitor.observe(heartbeat(1, 3, session="0011abcd"), 0.4),
                         "awaiting_progress")
        self.assertEqual(monitor.observe(heartbeat(2, 4, session="0011abcd", clear=2),
                                         0.6), "clear_count_mismatch")
        self.assertEqual(monitor.observe(heartbeat(3, 5, session="0011abcd", age="1.01"),
                                         0.8), "input_stale")

    def test_invalid_receiver_clock_inhibits(self):
        monitor = Monitor()
        monitor.observe(heartbeat(1, 3), 0.2)
        self.assertEqual(monitor.observe(heartbeat(2, 4), 0.1), "invalid_clock")
        self.assertEqual(monitor.observe(heartbeat(3, 5), float("nan")), "invalid_clock")

    def test_calibration_requires_unique_four_tags_and_maximum_error(self):
        self.assertTrue(calibration_valid(0.05, [0, 1, 2, 3]))
        for error, tags in ((0.05001, [0, 1, 2, 3]), (0.04, [0, 1, 2]),
                            (0.04, [0, 1, 2, 2]), (0.04, [0, 1, 2, 3, 3]),
                            (float("nan"), [0, 1, 2, 3])):
            with self.subTest(error=error, tags=tags):
                self.assertFalse(calibration_valid(error, tags))


class WorkflowTests(unittest.TestCase):
    def test_starts_driver_before_every_documented_stage(self):
        result = simulate("startup")
        self.assertTrue(result.completed)
        self.assertEqual(result.events, (
            "start: driver", "ready: controller", "run: sensing_and_map",
            "run: record_rgbd_tf", "run: scan", "run: refine_pose",
            "run: grasp", "run: tag_placement", "run: save_overlay",
            "complete: simulated workflow", "stop: driver",
        ))

    def test_occupied_stops_and_clear_restarts_from_step_one(self):
        result = simulate("occupancy")
        self.assertTrue(result.completed)
        self.assertEqual(result.events[:11], (
            "start: driver", "ready: controller", "run: sensing_and_map",
            "hold: occupied", "stop: driver", "hold: occupied", "hold: occupied",
            "start: driver", "ready: controller", "run: sensing_and_map",
            "run: record_rgbd_tf",
        ))

    def test_invalid_data_and_heartbeat_timeout_stop_and_abort(self):
        for scenario, reason in (("invalid-data", "missing_or_invalid"),
                                 ("heartbeat-timeout", "heartbeat_timeout")):
            with self.subTest(scenario=scenario):
                result = simulate(scenario)
                self.assertFalse(result.completed)
                self.assertEqual(result.events[-2:], (f"abort: {reason}", "stop: driver"))
                self.assertNotIn("run: record_rgbd_tf", result.events)

    def test_controller_faults_abort_before_later_stages(self):
        for scenario, reason in (
            ("controller-not-ready", "controller_not_ready"),
            ("startup-exit", "startup_process_exited"),
            ("disconnect", "controller_disconnected"),
        ):
            with self.subTest(scenario=scenario):
                result = simulate(scenario)
                self.assertFalse(result.completed)
                self.assertEqual(result.events[-2:], (f"abort: {reason}", "stop: driver"))
                self.assertNotIn("run: record_rgbd_tf", result.events)

    def test_disconnect_cannot_be_masked_by_occupancy(self):
        ticks = (
            Tick(heartbeat(1, 3), 0),
            Tick(heartbeat(2, 4), 0.2),
            Tick(heartbeat(3, 5, human=True), 0.4, "controller_disconnected"),
            Tick(heartbeat(4, 6), 0.6),
        )
        result = run(ticks, 0.05, [0, 1, 2, 3])
        self.assertEqual(result.events[-2:], ("abort: controller_disconnected",
                                             "stop: driver"))

    def test_calibration_rejection_precedes_driver_start(self):
        self.assertEqual(simulate("startup", error_m=0.059).events,
                         ("abort: calibration_rejected",))


if __name__ == "__main__":
    unittest.main()
