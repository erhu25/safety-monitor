"""Keep the T1 SSH terminal alive independently of the operator web server."""

from collections import deque
import fcntl
import hashlib
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import threading
import time

from robot_commands import Config
from robot_workflow import WorkflowError

EXIT_WARNING = "T1 已結束。請確認遙控器與控制器。請手動重新啟動 T1。"
ACTIVE = {"starting", "running"}


def publish(folder: Path, state: dict) -> None:
    pending = folder / "state.tmp"
    pending.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    pending.replace(folder / "state.json")


class Driver:
    def __init__(self, folder: Path, config: Config) -> None:
        self.folder = folder
        self.command = config.driver_command()
        self.probe = config.t1_probe_command() if config.t1_probe else []
        self.target = hashlib.sha256(json.dumps(self.command).encode()).hexdigest()
        self.stop_request = folder / "stop"

    def start(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / "driver.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise WorkflowError("T1 已啟動或正在關閉") from None
            self.stop_request.unlink(missing_ok=True)
            publish(self.folder, {"state": "starting", "lines": [], "target": self.target})
            try:
                worker = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), str(self.folder.resolve()),
                     json.dumps(self.command), json.dumps(self.probe), self.target],
                    cwd=Path(__file__).resolve().parent, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    start_new_session=True, pass_fds=(lock.fileno(),))
            except OSError as exc:
                publish(self.folder, {"state": "ended", "lines": [str(exc)], "warning": EXIT_WARNING})
                raise
            # Reap the worker if it ends while this server is still running.
            threading.Thread(target=worker.wait, daemon=True).start()

    def stop(self) -> None:
        if not self.view()["active"]:
            raise WorkflowError("目前沒有可關閉的 T1")
        self.stop_request.touch()

    def view(self) -> dict:
        path = self.folder / "state.json"
        if not path.exists():
            return {"state": "idle", "lines": [], "active": False, "can_start_flow": False}
        view = json.loads(path.read_text(encoding="utf-8"))
        if view["state"] in ACTIVE:
            with (self.folder / "driver.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    view.update(state="ended", warning=EXIT_WARNING)
        view["active"] = view["state"] in ACTIVE
        view["stopping"] = view["active"] and self.stop_request.exists()
        view["can_start_flow"] = (view["state"] == "running" and not view["stopping"]
                                  and view.get("target") == self.target)
        if view["active"] and view.get("target") != self.target:
            view["warning"] = "目前的 T1 使用不同的設定。請先關閉 T1，再用目前設定啟動。"
        view.pop("target", None)
        return view


def supervise(folder: Path, command: list[str], probe: list[str], target: str) -> None:
    lines: deque[str] = deque(maxlen=8)
    pending = b""
    view = {"state": "starting", "lines": [], "target": target}
    stopped = False
    code = None
    try:
        # -tt allocates the remote terminal. Sending Ctrl-C through stdin lets
        # that terminal interrupt its foreground process, as in the CLI.
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as ssh, selectors.DefaultSelector() as io:
            io.register(ssh.stdout, selectors.EVENT_READ)
            next_probe = time.monotonic() + 1
            stop_deadline = None
            while True:
                if io.select(0.1):
                    chunk = os.read(ssh.stdout.fileno(), 16384)
                    if not chunk:
                        io.unregister(ssh.stdout)
                    parts = (pending + chunk).split(b"\n")
                    pending = parts.pop()[-960:] if chunk else b""
                    for part in parts:
                        lines.append(part.decode("utf-8", errors="replace").strip()[-240:])
                    view["lines"] = list(lines)
                    publish(folder, view)
                code = ssh.poll()
                if code is not None and not io.get_map():
                    break
                now = time.monotonic()
                if stop_deadline is None and (folder / "stop").exists() and code is None:
                    stop_deadline = now + 8
                    try:
                        ssh.stdin.write(b"\x03")
                        ssh.stdin.flush()
                        stopped = True
                    except BrokenPipeError:
                        pass
                if stop_deadline is not None and now >= stop_deadline and code is None:
                    lines.append("SSH 未在時限內結束，請現場確認 T1。")
                    stopped = False
                    ssh.kill()
                if view["state"] == "starting" and stop_deadline is None and now >= next_probe:
                    next_probe = now + 1
                    if probe:
                        try:
                            ready = subprocess.run(probe, stdin=subprocess.DEVNULL,
                                                   stdout=subprocess.DEVNULL,
                                                   stderr=subprocess.DEVNULL,
                                                   timeout=2).returncode == 0
                        except (OSError, subprocess.SubprocessError):
                            ready = False
                    else:
                        ready = True
                    if ready and ssh.poll() is None:
                        view["state"] = "running"
                        publish(folder, view)
    except OSError as exc:
        lines.append(str(exc))
    finally:
        view.update(state="ended", lines=list(lines), exit_code=code,
                    warning=None if stopped and code in (0, 130, -2) else EXIT_WARNING)
        publish(folder, view)


if __name__ == "__main__":
    folder, command, probe, target = sys.argv[1:]
    supervise(Path(folder), json.loads(command), json.loads(probe), target)
