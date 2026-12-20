"""Command definitions for the TM20S workflow."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath
import re
import shlex
from uuid import uuid4

RECORDER_READY = "SCAN_RGBD_WAITING"
RECORDING_COMPLETE = "SCAN_RGBD_COMPLETE:"
PIPELINE_SESSION = "PIPELINE_SESSION:"
PIPELINE_RESULT = "PIPELINE_RESULT:"
PICK_COMPLETE = "PICK_PLACE_COMMANDS_COMPLETE"


@dataclass(frozen=True)
class Config:
    host: str
    user: str | None
    workspace: str
    driver_script: str
    setup: tuple[str, ...]
    domain_id: int
    map_ready: re.Pattern[str]
    scan_complete: re.Pattern[str]
    ssh_command: tuple[str, ...] = ("ssh",)
    t1_probe: bool = True

    @classmethod
    def load(cls, path: Path) -> "Config":
        data = json.loads(path.read_text(encoding="utf-8"))
        host, user = data["ssh_host"], data.get("ssh_user")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", host):
            raise ValueError("ssh_host 必須是 SSH alias")
        if user is not None and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", user):
            raise ValueError("ssh_user 格式錯誤")
        if not isinstance(data["ros_setup"], list) or not data["ros_setup"]:
            raise ValueError("ros_setup 必須是路徑清單")
        setup = tuple(data["ros_setup"])
        paths = (data["workspace"], data["driver_script"], *setup)
        if any(not isinstance(p, str) or not p.startswith("/") or
               "\n" in p or "\x00" in p or ".." in PurePosixPath(p).parts for p in paths):
            raise ValueError("路徑必須是絕對路徑")
        domain_id = data["ros_domain_id"]
        if type(domain_id) is not int or not 0 <= domain_id <= 232:
            raise ValueError("ros_domain_id 超出範圍")
        markers = (data["map_ready_pattern"], data["scan_complete_pattern"])
        if any(not isinstance(marker, str) or not marker.strip() for marker in markers):
            raise ValueError("就緒與完成標記不得留空")
        ssh_command = tuple(data.get("ssh_command", ["ssh"]))
        if not ssh_command or any(not isinstance(part, str) or not part for part in ssh_command):
            raise ValueError("ssh_command 必須是非空字串清單")
        return cls(host, user, *paths[:2], setup, domain_id,
                   *(re.compile(marker) for marker in markers), ssh_command,
                   data.get("t1_probe", True) is True)

    def ssh(self, command: str, *, terminal: bool = False) -> list[str]:
        options = [*self.ssh_command, "-tt" if terminal else "-T", "-o", "BatchMode=yes",
                   "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=2",
                   "-o", "ServerAliveCountMax=2"]
        if self.user is not None:
            options.extend(("-l", self.user))
        return [*options, self.host, command]


    def t1_probe_command(self) -> list[str]:
        """Read-only check that the T1 driver script runs on the arm host.
        The bracket keeps pgrep from matching its own command line."""
        name = PurePosixPath(self.driver_script).name
        pattern = f"[{name[0]}]{name[1:]}"
        return self.ssh(f"pgrep -f {shlex.quote(pattern)} > /dev/null")

    def driver_command(self) -> list[str]:
        spec = steps(self)["T1"]
        return self.ssh(spec.shell(self.domain_id, spec.args), terminal=True)


@dataclass(frozen=True)
class Step:
    name: str
    cwd: str | None
    setup: tuple[str, ...]
    args: tuple[str, ...]
    markers: tuple[str, ...]

    def shell(self, domain_id: int, args: tuple[str, ...]) -> str:
        commands = [f"cd {shlex.quote(self.cwd)}"] if self.cwd is not None else []
        commands.extend(f"source {shlex.quote(path)}" for path in self.setup)
        commands.append(
            f"export ROS_DOMAIN_ID={domain_id} ROS_LOCALHOST_ONLY=0"
        )
        commands.append(f"PYTHONNOUSERSITE=1 {shlex.join(args)}")
        return shlex.join(("bash", "-c", " && ".join(commands)))


def steps(config: Config) -> dict[str, Step]:
    workspace = config.workspace
    setup = config.setup
    python = "/usr/bin/python3"
    return {
        "T1": Step("Driver／感測器", None, (), (config.driver_script,), ()),
        "T2": Step("共享地圖／RViz", workspace, setup,
                   ("ros2", "launch", "collab_mapping_ros", "live_mapping.launch.py",
                    "start_rviz:=true"), (config.map_ready.pattern,)),
        "T3": Step("RGB-D／TF 記錄", workspace, setup,
                   (python, "scripts/record_scan_pick_place.py",
                    "--anchor-session", "{anchor_session}", "--record-only"),
                   (RECORDER_READY, RECORDING_COMPLETE)),
        "T4": Step("房間掃描", workspace, setup,
                   (python, "scripts/tm20s_direct_scan.py", "--return-from-current",
                    "--require-project-speed", "100", "--execute"),
                   (config.scan_complete.pattern,)),
        "T5": Step("精定位、抓取與放置", workspace, setup,
                   (python, "scripts/run_pipe_pick_place.py",
                    "--scan-recording", "{scan_recording}",
                    "--empty-gripper-confirmed", "--execute", "--auto"),
                   (PIPELINE_SESSION, f"{PIPELINE_RESULT} {PICK_COMPLETE}")),
    }


def new_anchor() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    return f"pipe_chair_{stamp}_{uuid4().hex[:8]}"
