"""One operator session: live detection first, then the T2-T5 workflow while the detection keeps judging.

A session never retries by itself. It ends in one of: completed, stopped (operator pressed stop),
refused (detection or calibration check failed before any step started) or fault (a process ended
by itself, the detector died, T1 went away, or a stop could not be confirmed).
"""

from collections import deque
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Callable

from monitor import parse
from robot_commands import Config, steps
from robot_workflow import (
    POLL_S, STEP_ORDER, UnexpectedExit, Workflow, WorkflowError, read_status, ssh_starter,
)

ROOT = Path(__file__).resolve().parent
READY_TIMEOUT_S = 180.0
T1_PROBE_PERIOD_S = 5.0
FINISHED = {"completed", "stopped", "refused", "fault"}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class EventLog(logging.Handler):
    """Collects workflow log lines (and explicit events) for the page and a JSONL file."""

    def __init__(self, sink: Path | None = None) -> None:
        super().__init__(logging.INFO)
        self.rows: deque[dict] = deque(maxlen=2000)
        self.total = 0
        self.sink = sink
        self.guard = threading.Lock()
        self.stage_of: Callable[[], str | None] = lambda: None

    def emit(self, record: logging.LogRecord) -> None:
        self.add(record.getMessage(), level=record.levelname.lower())

    def add(self, text: str, *, level: str = "info", kind: str = "log") -> None:
        row = {"n": 0, "t": utc_now(), "level": level, "kind": kind, "stage": self.stage_of(),
               "text": text}
        with self.guard:
            self.total += 1
            row["n"] = self.total
            self.rows.append(row)
            if self.sink is not None:
                with self.sink.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def tail(self, count: int = 300) -> list[dict]:
        with self.guard:
            return list(self.rows)[-count:]


class DetectionProcess:
    """The stage 20 live detection as a child process group. It writes the CV `current.txt`."""

    def __init__(self, argv: list[str], cwd: Path, log: Callable[[str], None]) -> None:
        self.proc = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        self.lines: deque[str] = deque(maxlen=400)
        self.log = log
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def _pump(self) -> None:
        for raw in self.proc.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip("\n")
            self.lines.append(line)
            if "沿用校正" in line or "短檢查" in line or "refused" in line:
                self.log(f"[偵測] {line[:300]}")

    def poll(self) -> int | None:
        return self.proc.poll()

    def stop(self) -> int:
        """Ctrl-C equivalent for the whole group, then kill if it does not end."""
        for sig, wait in ((signal.SIGINT, 30.0), (signal.SIGKILL, 5.0)):
            if self.proc.poll() is not None:
                break
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                self.proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                pass
        self.thread.join(timeout=2.0)
        return self.proc.returncode


def detection_argv(mode: str, run: str, warring_dir: Path, live_config: Path, *, python: str,
                   duration_s: float | None, reuse_calibration: Path | None,
                   scenario: bool) -> list[str]:
    argv = [python, "-I", str(ROOT / "pipeline" / "live_capture.py"), "--config", str(live_config)]
    if mode == "rehearse":
        argv += ["rt-rehearse", "--run", run, "--warring-dir", str(warring_dir)]
        if scenario:
            argv.append("--scenario")
    else:
        if reuse_calibration is None:
            raise WorkflowError("沒有指定要沿用的校正（--reuse-calibration），拒絕啟動")
        argv += ["realtime", "--run", run, "--warring-dir", str(warring_dir),
                 "--reuse-calibration", str(reuse_calibration)]
    if duration_s:
        argv += ["--duration", f"{duration_s:g}"]
    return argv


class Session:
    def __init__(self, config: Config, *, mode: str, run_root: Path, live_config: Path,
                 python: str = sys.executable, duration_s: float | None = None,
                 reuse_calibration: Path | None = None, scenario: bool = False,
                 detector_factory=None, starter=None, status_reader=read_status,
                 t1_probe=None, clock=time.monotonic) -> None:
        if mode not in ("live", "rehearse"):
            raise ValueError("mode 必須是 live 或 rehearse")
        self.config, self.mode, self.run_root = config, mode, run_root
        self.live_config, self.python, self.duration_s = live_config, python, duration_s
        self.reuse_calibration, self.scenario = reuse_calibration, scenario
        self.detector_factory = detector_factory or self._spawn_detection
        self.starter = starter or ssh_starter(config)
        self.status_reader, self.clock = status_reader, clock
        self.t1_probe = t1_probe or self._ssh_t1_probe
        self.state = "idle"
        self.run_name: str | None = None
        self.alert: dict | None = None
        self.final_view: dict | None = None
        self.events = EventLog()
        self.workflow: Workflow | None = None
        self.detector = None
        self.detector_exit: int | None = None
        self.stop_requested = threading.Event()
        self.gripper_confirmed = threading.Event()
        self.thread: threading.Thread | None = None
        self.lock = threading.Lock()
        self.status_file: Path | None = None
        self.t1_state = "unknown"
        self._t1_checked = 0.0
        self._t1_busy = False

    # ------------------------------------------------------------------ control
    def start(self, *, t1_ready: bool, gripper_empty: bool) -> None:
        with self.lock:
            if self.state not in ("idle",) + tuple(FINISHED):
                raise WorkflowError("流程已在執行")
            if not (t1_ready and gripper_empty):
                raise WorkflowError("請先確認 T1 已就緒、手臂停穩，且夾爪為空")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            self.run_name = f"sm-{stamp}"
            folder = self.run_root / self.run_name
            folder.mkdir(parents=True, exist_ok=False)
            self.events = EventLog(folder / "events.jsonl")
            self.events.stage_of = lambda: self.workflow.stage if self.workflow else None
            self.alert = self.final_view = self.workflow = self.detector = None
            self.detector_exit = None
            self.stop_requested.clear()
            self.gripper_confirmed.clear()
            self.t1_state, self._t1_checked = "unknown", 0.0
            self.state = "starting"
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def stop(self) -> None:
        if self.state in ("starting", "running"):
            self.events.add("使用者按下停止", kind="user")
            self.stop_requested.set()

    def confirm_gripper(self) -> None:
        workflow = self.workflow
        if self.state == "running" and workflow is not None and workflow.awaiting_empty_gripper:
            self.events.add("使用者按下「夾爪已確認為空」", kind="user")
            self.gripper_confirmed.set()
        else:
            raise WorkflowError("目前沒有需要確認夾爪的步驟")

    def join(self, timeout: float | None = None) -> None:
        if self.thread is not None:
            self.thread.join(timeout)

    # ------------------------------------------------------------------ internals
    def _spawn_detection(self, run: str, warring_dir: Path) -> DetectionProcess:
        argv = detection_argv(self.mode, run, warring_dir, self.live_config, python=self.python,
                              duration_s=self.duration_s, reuse_calibration=self.reuse_calibration,
                              scenario=self.scenario)
        self.events.add("啟動即時偵測：" + " ".join(argv[2:]), kind="detect")
        return DetectionProcess(argv, ROOT, self.events.add)

    def _ssh_t1_probe(self) -> str:
        """running / down / unknown. Exit 0 = the driver script is running, 1 = it is not."""
        try:
            code = subprocess.run(self.config.t1_probe_command(), stdin=subprocess.DEVNULL,
                                  capture_output=True, timeout=10).returncode
        except (OSError, subprocess.SubprocessError):
            return "unknown"
        return {0: "running", 1: "down"}.get(code, "unknown")

    def _poll_t1(self, now: float) -> None:
        if not self.config.t1_probe or self._t1_busy or now - self._t1_checked < T1_PROBE_PERIOD_S:
            return
        self._t1_checked, self._t1_busy = now, True

        def probe() -> None:
            try:
                self.t1_state = self.t1_probe()
            finally:
                self._t1_busy = False

        threading.Thread(target=probe, daemon=True).start()

    def _fail(self, state: str, kind: str, text: str) -> None:
        self.alert = {"kind": kind, "text": text}
        self.events.add(text, level="error", kind=kind)
        self.state = state

    def _wait_ready(self) -> bool:
        """The detection is ready when it wrote a valid v1 status file. Its calibration check
        runs before that, so a failed check ends the process without ever writing one."""
        deadline = self.clock() + READY_TIMEOUT_S
        while self.clock() < deadline:
            if self.stop_requested.is_set():
                return False
            code = self.detector.poll()
            if code is not None:
                self.detector_exit = code
                tail = " | ".join(list(getattr(self.detector, "lines", []))[-3:])
                self._fail("refused", "start_refused",
                           f"偵測或校正短檢查未通過（exit {code}），不啟動工作流程。{tail}")
                return False
            if parse(self.status_reader(self.status_file)) is not None:
                self.events.add("即時偵測就緒，校正檢查通過（模擬排練使用 1211 歷史外參）"
                                if self.mode == "rehearse" else "即時偵測就緒，沿用的校正短檢查通過",
                                kind="detect")
                return True
            time.sleep(POLL_S)
        self._fail("refused", "start_refused", "偵測在時限內沒有開始輸出，不啟動工作流程")
        return False

    def _run(self) -> None:
        logging.getLogger().addHandler(self.events)
        logging.getLogger().setLevel(logging.INFO)
        try:
            self._run_session()
        except WorkflowError as exc:
            if self.state not in FINISHED:
                self._fail("fault", "fault", f"流程已停止。{exc}")
        except Exception as exc:  # noqa: BLE001 - never leave the page in "running"
            self._fail("fault", "fault", f"流程已停止（內部錯誤）。{type(exc).__name__}: {exc}")
        finally:
            self._end()
            logging.getLogger().removeHandler(self.events)

    def _run_session(self) -> None:
        warring = self.run_root / self.run_name / "warring"
        warring.mkdir(parents=True)
        self.status_file = warring / "current.txt"
        try:
            self.detector = self.detector_factory(self.run_name, warring)
        except (WorkflowError, OSError) as exc:
            self._fail("refused", "start_refused", f"無法啟動即時偵測，不啟動工作流程。{exc}")
            return
        if not self._wait_ready():
            if self.state == "starting":
                self.state = "stopped"
                self.events.add("在偵測就緒前停止，沒有啟動任何步驟", kind="user")
            return
        self.workflow = Workflow(self.config, self.starter)
        self.state = "running"
        self.events.add("等待連續 clear 3 秒，下一步 T2", kind="flow")
        while not self.workflow.completed:
            if self.stop_requested.is_set():
                self.workflow.user_stop()
                self.state = "stopped"
                self.events.add("已確認目前步驟的程序結束，流程停止，不會自動重跑", kind="user")
                return
            code = self.detector.poll()
            if code is not None:
                self.detector_exit = code
                self.workflow.fault = "偵測程序意外退出"
                self._close_after_fault()
                self._fail("fault", "detector_exit",
                           f"偵測程序意外退出（exit {code}），視為有人，已停止目前步驟。不會自動重試。")
                return
            now = self.clock()
            self._poll_t1(now)
            if self.t1_state == "down":
                self._close_after_fault()
                self._fail("fault", "t1_exit",
                           "T1 Driver／感測器非預期退出。請確認遙控器設定與控制器狀態，"
                           "處理後重新啟動。不會自動重試。")
                return
            if self.workflow.awaiting_empty_gripper and self.gripper_confirmed.is_set():
                self.gripper_confirmed.clear()
                self.workflow.confirm_empty_gripper()
            try:
                self.workflow.tick(self.status_reader(self.status_file), now)
            except UnexpectedExit as exc:
                self._fail("fault", "unexpected_exit",
                           f"{exc} 不會自動重試；請處理後重新啟動。")
                return
            time.sleep(POLL_S)
        self.final_view = self.workflow.view(self.clock())
        self.state = "completed"
        self.events.add(f"T5 完成。掃描資料夾 {self.final_view['scan_recording']}；"
                        f"抓放資料夾 {self.final_view['pipeline_session']}", kind="flow")

    def _close_after_fault(self) -> None:
        try:
            self.workflow.close()
        except WorkflowError as exc:
            self.events.add(str(exc), level="error")

    def _end(self) -> None:
        workflow = self.workflow
        if workflow is not None:
            if self.final_view is None:
                self.final_view = workflow.view(self.clock())
            try:
                workflow.close()
            except WorkflowError as exc:
                self.events.add(str(exc), level="error")
                if self.state not in ("fault", "refused"):
                    self._fail("fault", "stop_unconfirmed", f"無法確認程序已結束：{exc}")
        if self.detector is not None:
            self.detector_exit = self.detector.stop()
            self.events.add(f"即時偵測已停止（exit {self.detector_exit}）", kind="detect")

    # ------------------------------------------------------------------ view
    def view(self) -> dict:
        now = self.clock()
        workflow = self.workflow
        flow = workflow.view(now) if workflow is not None and self.final_view is None \
            else (self.final_view or {})
        spec = steps(self.config)
        states = flow.get("steps") or {step: "pending" for step in STEP_ORDER}
        current = flow.get("stage") if self.state == "running" else None
        monitor_reason = flow.get("monitor_reason")
        person = ("clear" if monitor_reason == "clear" else
                  "present" if monitor_reason == "occupied" else
                  "unknown" if monitor_reason else None)
        if self.state == "completed":
            states = {step: ("done" if state in ("running", "done") else state)
                      for step, state in states.items()}
        return {
            "state": self.state, "mode": self.mode, "run": self.run_name, "alert": self.alert,
            "person": person, "monitor_reason": monitor_reason,
            "t1": {"name": spec["T1"].name, "state": self.t1_state,
                   "probe": self.config.t1_probe},
            "steps": [{"id": step, "name": spec[step].name, "state": states.get(step, "pending"),
                       "current": current == step or
                       (current == "T3" and step == "T4" and states.get("T4") == "running")}
                      for step in STEP_ORDER],
            "flow": flow,
            "detector_alive": self.detector is not None and self.detector.poll() is None,
            "detector_exit": self.detector_exit,
            "events": self.events.tail(300),
            "event_total": self.events.total,
        }
