"""Print or supervise the TM20S workflow from the monitoring machine."""

import argparse
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import stat
import subprocess
import sys
import time
from typing import Callable, Protocol
from uuid import uuid4

from monitor import Monitor, calibration_valid
from robot_commands import (
    Config, PICK_COMPLETE, PIPELINE_RESULT, PIPELINE_SESSION, RECORDER_READY,
    RECORDING_COMPLETE, new_anchor, steps,
)

POLL_S = 0.1
CLEAR_S = 3.0
# Anything that is not a fresh, valid, clear sample counts as "a person is there".
HOLD_REASONS = {"occupied", "clear_count_mismatch", "awaiting_progress", "missing_or_invalid",
                "heartbeat_timeout", "no_new_frame", "input_stale", "regression",
                "invalid_clock"}
STEP_ORDER = ("T2", "T3", "T4", "T5")
SUPERVISOR = Path(__file__).with_name("process_supervisor.py")


class WorkflowError(RuntimeError):
    pass


class UnexpectedExit(WorkflowError):
    """A step ended by itself before it reported completion. Never retried."""


class Process(Protocol):
    may_have_started: bool

    def keepalive(self) -> None: ...
    def read(self) -> tuple[list[str], int | None]: ...
    def stop(self) -> tuple[list[str], int, bool]: ...


class SSHProcess:
    """SSH output and stop acknowledgement from the remote process group."""

    def __init__(self, config: Config, command: str, *, lease_s: float = 1.5) -> None:
        nonce = uuid4().hex
        self.ready_marker = f"SAFETY_MONITOR_READY:{nonce}"
        self.ready = False
        self.may_have_started = False
        self.ack = f"SAFETY_MONITOR_STOPPED:{nonce}"
        self.interrupted_ack = f"SAFETY_MONITOR_INTERRUPTED:{nonce}"
        remote = shlex.join((
            "/usr/bin/python3", "-c", SUPERVISOR.read_text(encoding="utf-8"),
            nonce, command, str(lease_s),
        ))
        self.proc = subprocess.Popen(
            config.ssh(remote), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, bufsize=0,
        )
        self.stdin = self.proc.stdin
        self.stdout = self.proc.stdout
        os.set_blocking(self.stdin.fileno(), False)
        os.set_blocking(self.stdout.fileno(), False)
        self.pending = b""
        self.acknowledged = False
        self.interrupted = False
        self.eof = False

    def keepalive(self) -> None:
        if self.ready and not self.stdin.closed:
            try:
                os.write(self.stdin.fileno(), b".")
                self.may_have_started = True
            except (BrokenPipeError, BlockingIOError):
                pass

    def read(self) -> tuple[list[str], int | None]:
        output = []
        if not self.eof:
            try:
                chunk = os.read(self.stdout.fileno(), 16384)
            except BlockingIOError:
                return [], None
            self.eof = not chunk
            lines = (self.pending + chunk).split(b"\n")
            self.pending = lines.pop() if chunk else b""
            if len(self.pending) > 65536:
                raise WorkflowError("SSH 輸出行超過上限")
            for line in lines:
                decoded = line.decode("utf-8", errors="replace").strip()
                if decoded == self.ready_marker:
                    self.ready = True
                elif decoded in (self.ack, self.interrupted_ack):
                    self.acknowledged = True
                    self.interrupted = decoded == self.interrupted_ack
                elif decoded:
                    output.append(decoded)
        code = self.proc.poll() if self.eof else None
        if code is not None:
            self.stdin.close()
            self.stdout.close()
            if not self.acknowledged:
                raise WorkflowError(f"SSH 未回報遠端程序群組已結束（exit {code}）。"
                                    "請確認遙控器設定與控制器狀態。")
        return output, code

    def stop(self) -> tuple[list[str], int, bool]:
        self.stdin.close()
        output = []
        deadline = time.monotonic() + 4.0
        try:
            while time.monotonic() < deadline:
                lines, code = self.read()
                output.extend(lines)
                if code is not None:
                    if self.acknowledged:
                        return output, code, self.interrupted
                    break
                time.sleep(0.025)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=1.0)
            self.stdout.close()
        raise WorkflowError("無法確認遠端程序群組停止，請在現場確認")


@dataclass
class ActiveStep:
    process: Process
    ready: bool = False
    complete: bool = False
    path: str | None = None
    exited: bool = False


def output_path(line: str, prefix: str, workspace: str, directory: str,
                name_prefix: str) -> str:
    path = PurePosixPath(line.removeprefix(prefix).strip())
    parent = PurePosixPath(workspace) / "scan_data" / directory
    if path.parent != parent or not re.fullmatch(re.escape(name_prefix) + r"[\w.-]+", path.name):
        raise WorkflowError(f"{prefix} 回報的路徑格式錯誤")
    return str(path)


class Workflow:
    def __init__(self, config: Config,
                 start: Callable[[str, tuple[str, ...]], Process]) -> None:
        self.config = config
        self.start = start
        self.steps = steps(config)
        self.monitor = Monitor()
        self.active: dict[str, ActiveStep] = {}
        self.recordings: set[str] = set()
        self.pipeline_sessions: set[str] = set()
        self.scan_recording: str | None = None
        self.awaiting_empty_gripper = False
        self.clear_since: float | None = None
        self.stage = "T2"
        self.completed = False
        self.fault: str | None = None
        self.hold_reason: str | None = None
        self.last_reason: str | None = None
        self.step_state = {step: "pending" for step in STEP_ORDER}
        self.stopped_by_user = False

    def launch(self, step: str, *, anchor_session: str = "",
               scan_recording: str | None = None) -> None:
        spec = self.steps[step]
        values = {"{anchor_session}": anchor_session, "{scan_recording}": scan_recording}
        args = tuple(values.get(arg, arg) for arg in spec.args)
        if any(arg is None for arg in args):
            raise WorkflowError(f"{step} 缺少本輪掃描路徑")
        logging.info("目前步驟 %s %s", step, spec.name)
        self.active[step] = ActiveStep(self.start(step, args))
        self.stage = step
        self.step_state[step] = "running"
        if step == "T3":
            self.step_state["T4"] = "pending"
            self.step_state["T5"] = "pending"

    def stop_steps(self, *steps_to_stop: str, check_exit: bool = False) -> None:
        error = None
        for step in steps_to_stop:
            active = self.active.pop(step, None)
            if active is not None and not active.exited:
                logging.info("停止 %s", step)
                try:
                    lines, code, interrupted = active.process.stop()
                    if check_exit and not interrupted:
                        for line in lines:
                            self.consume(step, active, line)
                        self.check_exit(step, active, code)
                except (OSError, ValueError, WorkflowError, subprocess.SubprocessError) as exc:
                    error = exc
        if error is not None:
            raise WorkflowError(str(error))

    def close(self) -> None:
        self.stop_steps(*reversed(self.active))

    def consume(self, step: str, active: ActiveStep, line: str) -> None:
        logging.info("[%s] %s", step, line)
        if step == "T2":
            active.ready |= self.config.map_ready.search(line) is not None
        elif step == "T3":
            active.ready |= line == RECORDER_READY
            if line.startswith(RECORDING_COMPLETE):
                if self.stage != "T4" or not active.ready or active.path is not None:
                    raise WorkflowError("T3 在非預期階段回報錄製完成")
                path = output_path(line, RECORDING_COMPLETE, self.config.workspace,
                                   "pipe_scan_rgbd", "scan_")
                if path in self.recordings:
                    raise WorkflowError("T3 重複回報已看過的錄製路徑")
                active.path = path
                self.recordings.add(path)
        elif step == "T4":
            active.complete |= self.config.scan_complete.search(line) is not None
        elif line.startswith(PIPELINE_SESSION):
            path = output_path(line, PIPELINE_SESSION, self.config.workspace,
                               "pipe_pick_place_pipeline", "pipeline_")
            if active.path is not None or path in self.pipeline_sessions:
                raise WorkflowError("T5 重複回報 PIPELINE_SESSION 路徑")
            active.path = path
            self.pipeline_sessions.add(path)
        elif line.startswith(PIPELINE_RESULT):
            result = json.loads(line.removeprefix(PIPELINE_RESULT))
            active.complete = isinstance(result, dict) and result.get("status") == PICK_COMPLETE

    def collect_output(self) -> None:
        for step, active in self.active.items():
            if active.exited:
                continue
            lines, code = active.process.read()
            for line in lines:
                self.consume(step, active, line)
            if code is None:
                continue
            self.check_exit(step, active, code)

    def check_exit(self, step: str, active: ActiveStep, code: int) -> None:
        complete = (
            step == "T3" and active.ready and bool(active.path)
            or step == "T4" and active.complete
            or step == "T5" and active.complete and bool(active.path)
        )
        if code or not complete:
            raise UnexpectedExit(
                f"{step} 在確認完成前結束（exit {code}）。"
                "請確認遙控器設定、控制器狀態及上方程序輸出。"
            )
        active.exited = True
        self.step_state[step] = "done"

    def stop_pick(self) -> None:
        pick = self.active.get("T5")
        if pick is None or pick.exited:
            return
        logging.info("停止 T5")
        lines, code, interrupted = pick.process.stop()
        pick.exited = True
        for line in lines:
            self.consume("T5", pick, line)
        if not interrupted:
            self.check_exit("T5", pick, code)
            return
        del self.active["T5"]
        self.step_state["T5"] = "paused"
        if pick.process.may_have_started:
            self.awaiting_empty_gripper = True
            logging.warning("T5 已停止，夾爪可能仍夾著工件。請現場確認手臂停穩、工件狀態，並確認夾爪為空。")

    def confirm_empty_gripper(self) -> None:
        self.awaiting_empty_gripper = False
        logging.info("操作者已確認夾爪為空。繼續等待連續 clear 3 秒。")

    def hold(self, reason: str) -> None:
        self.clear_since = None
        if self.hold_reason != reason:
            logging.info("暫停於 %s，等待 clear（%s）", self.stage, reason)
        self.hold_reason = reason
        if self.stage == "T5":
            self.stop_pick()
        elif self.stage == "T4":
            self.stop_steps("T4", "T3", check_exit=True)
            self.step_state["T4"] = "paused"
            self.step_state["T3"] = "paused"
            self.stage = "T3"
        else:
            stopped = self.stage
            self.stop_steps(stopped, check_exit=True)
            if self.step_state[stopped] != "done":
                self.step_state[stopped] = "paused"

    def advance(self) -> None:
        if self.stage not in self.active:
            if self.stage == "T3":
                self.launch("T3", anchor_session=new_anchor())
            elif self.stage == "T5":
                if not self.awaiting_empty_gripper:
                    self.launch("T5", scan_recording=self.scan_recording)
            else:
                self.launch("T2")
        elif self.stage == "T2" and self.active["T2"].ready:
            self.launch("T3", anchor_session=new_anchor())
        elif self.stage == "T3" and self.active["T3"].ready:
            self.launch("T4")
        elif self.stage == "T4" and self.active["T4"].exited and self.active["T3"].exited:
            self.scan_recording = self.active.pop("T3").path
            self.active.pop("T4")
            self.launch("T5", scan_recording=self.scan_recording)
        elif self.stage == "T5" and self.active["T5"].exited:
            self.completed = True
            logging.info("T5 完成 %s", self.active["T5"].path)

    def user_stop(self) -> None:
        """Stop only the current T2-T5 step(s). The operator started T1 and keeps it."""
        self.stopped_by_user = True
        t5_started = "T5" in self.active and self.active["T5"].process.may_have_started
        self.close()
        for step, state in self.step_state.items():
            if state == "running":
                self.step_state[step] = "paused"
        if t5_started:
            logging.warning("T5 已由使用者停止，夾爪可能仍夾著工件。請現場確認手臂停穩與夾爪狀態。")

    def clear_remaining(self, now: float) -> float | None:
        """Seconds of continuous clear still needed, None while not counting."""
        if self.clear_since is None or self.completed or self.fault is not None:
            return None
        return max(0.0, CLEAR_S - (now - self.clear_since))

    def view(self, now: float) -> dict:
        return {
            "stage": self.stage, "steps": dict(self.step_state),
            "completed": self.completed, "fault": self.fault,
            "hold_reason": self.hold_reason, "monitor_reason": self.last_reason,
            "awaiting_empty_gripper": self.awaiting_empty_gripper,
            "clear_remaining_s": self.clear_remaining(now),
            "scan_recording": self.scan_recording,
            "pipeline_session": self.active["T5"].path if "T5" in self.active else (
                sorted(self.pipeline_sessions)[-1] if self.pipeline_sessions else None),
            "pipeline_sessions": sorted(self.pipeline_sessions),
            "recordings": sorted(self.recordings),
        }

    def tick(self, data: bytes | None, now: float) -> None:
        if self.stopped_by_user:
            return  # a stop by the operator is final: nothing starts again by itself
        if self.fault is not None:
            raise WorkflowError(self.fault)
        try:
            reason = self.last_reason = self.monitor.observe(data, now)
            self.collect_output()
            if reason in HOLD_REASONS:
                self.hold(reason)
            elif reason != "clear":
                raise WorkflowError(f"CV 狀態異常（{reason}）")
            else:
                if self.clear_since is None:
                    self.clear_since = now
                if now - self.clear_since >= CLEAR_S:
                    self.hold_reason = None
                    self.advance()
            for active in self.active.values():
                if not active.exited:
                    active.process.keepalive()
        except (OSError, ValueError, WorkflowError, subprocess.SubprocessError) as exc:
            self.fault = str(exc)
            if self.stage == "T5" and "夾爪" not in self.fault:
                self.fault += " 請現場確認手臂、工件與夾爪。"
            try:
                self.close()
            except WorkflowError as stop_error:
                self.fault += f" {stop_error}"
            raise (UnexpectedExit if isinstance(exc, UnexpectedExit) else WorkflowError)(
                self.fault) from exc


def read_status(path: Path) -> bytes | None:
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as stream:
            if stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return stream.read(4097)
    except OSError:
        pass
    return None


def ssh_starter(config: Config) -> Callable[[str, tuple[str, ...]], SSHProcess]:
    specs = steps(config)

    def start(step: str, command: tuple[str, ...]) -> SSHProcess:
        return SSHProcess(config, specs[step].shell(config.domain_id, command),
                          lease_s=5.0 if step == "T2" else 1.5)

    return start


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.example.json"))
    parser.add_argument("--driver-only", action="store_true",
                        help="只列出 T1，或與 --execute 一起在本終端啟動 T1")
    parser.add_argument("--execute", action="store_true",
                        help="只用於 --driver-only：在這個終端啟動 T1（T2–T5 由 app.py 的網頁操作）")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = Config.load(args.config)
        specs = steps(config)
        if args.execute:
            if not args.driver_only:
                raise WorkflowError("--execute 只能搭配 --driver-only；T2–T5 請用 app.py")
            if args.config.resolve() == Path(__file__).with_name("config.example.json").resolve():
                raise WorkflowError("--execute 須提供現場設定檔")
            logging.info("目前步驟 T1 %s", specs["T1"].name)
            command = specs["T1"].shell(config.domain_id, specs["T1"].args)
            code = subprocess.call(config.ssh(command, terminal=True))
            logging.error("T1 已結束（exit %d）。請確認遙控器設定與控制器狀態。", code)
            return 1
        for step in (("T1",) if args.driver_only else specs):
            spec = specs[step]
            invocation = config.ssh(spec.shell(config.domain_id, spec.args),
                                    terminal=(step == "T1"))
            markers = f"；輸出標記 {', '.join(spec.markers)}" if spec.markers else ""
            print(f"{step} {spec.name}  {shlex.join(invocation)}{markers}")
        return 0
    except KeyboardInterrupt:
        return 130
    except (KeyError, TypeError, ValueError, OSError, re.error, WorkflowError) as exc:
        logging.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
