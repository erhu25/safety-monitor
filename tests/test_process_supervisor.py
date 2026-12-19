import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from robot_commands import Config
from robot_workflow import SSHProcess


ROOT = Path(__file__).resolve().parents[1]


class ProcessSupervisorTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        fake_ssh = self.folder / "ssh"
        fake_ssh.write_text('#!/bin/bash\nexec bash -c "${@: -1}"\n', encoding="utf-8")
        fake_ssh.chmod(0o700)
        env = patch.dict(os.environ, {"PATH": f'{self.folder}:{os.environ["PATH"]}'})
        env.start()
        self.addCleanup(env.stop)
        self.config = Config.load(ROOT / "config.example.json")

    def start(self, command, **kwargs):
        process = SSHProcess(self.config, command, **kwargs)
        self.addCleanup(process.stop)
        return process

    def wait_for(self, process, predicate, *, send_lease=False):
        deadline = time.monotonic() + 4
        output = []
        while time.monotonic() < deadline:
            lines, code = process.read()
            output.extend(lines)
            if predicate(output, code):
                return output, code
            if send_lease:
                process.keepalive()
            time.sleep(0.02)
        self.fail(f"remote condition timed out: {output}")

    def test_stop_before_first_heartbeat_never_launches_process(self):
        started = self.folder / "started"
        process = self.start(f"touch '{started}'")
        self.wait_for(process, lambda output, code: process.ready)
        _, _, interrupted = process.stop()
        self.assertTrue(interrupted)
        self.assertFalse(started.exists())

    def test_stop_acknowledges_interrupt_to_current_process_group(self):
        stopped = self.folder / "stopped"
        command = f"""trap 'touch "{stopped}"; exit 0' INT
echo ACTIVE
while :; do sleep 0.05; done"""
        process = self.start(command)
        self.wait_for(process, lambda output, code: "ACTIVE" in output, send_lease=True)
        process.stop()
        self.assertTrue(stopped.exists())

    def test_expired_lease_stops_process_without_another_command(self):
        stopped = self.folder / "lease-expired"
        command = f"""trap 'touch "{stopped}"; exit 0' INT
echo ACTIVE
while :; do sleep 0.05; done"""
        process = self.start(command, lease_s=0.4)
        self.wait_for(process, lambda output, code: "ACTIVE" in output, send_lease=True)
        _, code = self.wait_for(process, lambda output, code: code is not None)
        self.assertEqual(code, 124)
        self.assertFalse(process.interrupted)
        self.assertTrue(stopped.exists())
