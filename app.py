#!/usr/bin/env python3
"""Single-page operator UI for the safety monitor: live detection plus the T1-T5 workflow.

    python3 app.py --mode rehearse --config rehearsal/config.rehearsal.json
    python3 app.py --mode live --config config.local.json --reuse-calibration <board_pose.json or run folder>

Listens on 127.0.0.1 only. The page needs the token this process printed in its own page source,
so another local page cannot press the buttons. Nothing here installs packages or downloads weights.
"""

import argparse
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import signal
import sys
import webbrowser

from preview import Preview
from robot_commands import Config
from robot_workflow import WorkflowError
from session import Session

ROOT = Path(__file__).resolve().parent
PORT = 8720


def make_handler(session: Session, preview: Preview, token: str, port: int):
    page = (ROOT / "ui.html").read_text(encoding="utf-8").replace("__TOKEN__", token)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "safety-monitor"

        def log_message(self, *args) -> None:
            pass

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, value: dict) -> None:
            self._send(code, json.dumps(value, ensure_ascii=False).encode(),
                       "application/json; charset=utf-8")

        def _host_ok(self) -> bool:
            return self.headers.get("Host") in hosts

        def do_GET(self) -> None:  # noqa: N802
            if not self._host_ok():
                return self._json(403, {"ok": False, "error": "host"})
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._send(200, page.encode(), "text/html; charset=utf-8")
            if path == "/api/state":
                view = session.view()
                view["detection"] = preview.detection(session.run_name)
                lines = list(getattr(session.detector, "lines", []))[-8:]
                view["detector_lines"] = [line[:240] for line in lines]
                return self._json(200, view)
            if path.startswith("/frame/") and path.endswith(".jpg"):
                data = preview.frame(session.run_name, path[7:-4])
                return self._send(200, data, "image/jpeg") if data else self._send(204, b"", "image/jpeg")
            self._json(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._host_ok() or self.headers.get("X-Token") != token:
                return self._json(403, {"ok": False, "error": "token"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(length, 4096)) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("body")
                if self.path == "/api/start":
                    session.start(t1_ready=body.get("t1_ready") is True,
                                  gripper_empty=body.get("gripper_empty") is True)
                elif self.path == "/api/stop":
                    session.stop()
                elif self.path == "/api/t1/start":
                    session.start_driver()
                elif self.path == "/api/t1/stop":
                    session.stop_driver(confirmed=body.get("confirmed") is True)
                elif self.path == "/api/confirm-gripper":
                    session.confirm_gripper()
                else:
                    return self._json(404, {"ok": False, "error": "not found"})
            except (WorkflowError, ValueError, OSError) as exc:
                return self._json(400, {"ok": False, "error": str(exc)})
            self._json(200, {"ok": True})

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("live", "rehearse"), required=True,
                        help="live = 兩支真手機；rehearse = 1211 錄影與模擬手臂（不連任何機器）")
    parser.add_argument("--config", type=Path, default=ROOT / "config.local.json")
    parser.add_argument("--live-config", type=Path, default=ROOT / "configs" / "live_capture.json")
    parser.add_argument("--reuse-calibration", type=Path,
                        help="live 必填：已通過的校正 board_pose.json 或其 run 資料夾")
    parser.add_argument("--python", default=sys.executable,
                        help="執行偵測的 Python（需有 requirements.txt 的套件）")
    parser.add_argument("--duration", type=float,
                        help="偵測最長秒數；rehearse 預設 240，live 預設不限")
    parser.add_argument("--scenario", action="store_true",
                        help="rehearse：1211 畫面依 configs 的時間表出現／離開人員（合成人員）")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--open", action="store_true", help="啟動後開啟瀏覽器")
    args = parser.parse_args()
    try:
        config = Config.load(args.config)
        if args.mode == "rehearse":
            config = replace(config, ssh_command=(
                sys.executable, str(ROOT / "rehearsal" / "fake_ssh.py")))
        elif args.config.resolve() == ROOT / "config.example.json":
            raise ValueError("live 模式須提供現場設定檔")
    except (OSError, KeyError, ValueError) as exc:
        print(f"設定檔無法使用：{exc}", file=sys.stderr)
        return 2
    # A shell starts background jobs with SIGINT ignored; the operator's Ctrl-C and `kill` must still end this.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    session = Session(config, mode=args.mode, run_root=ROOT / "runs" / "monitor",
                      live_config=args.live_config.resolve(), python=args.python,
                      duration_s=args.duration or (240.0 if args.mode == "rehearse" else None),
                      reuse_calibration=args.reuse_calibration, scenario=args.scenario)
    session.run_root.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(24)
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 make_handler(session, Preview(args.live_config), token, args.port))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Safety Monitor（{args.mode}）：{url}  按 Ctrl-C 結束網頁服務。"
          "若要關閉 T1，請先在網頁按「關閉 T1」。", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.shutdown()
        session.join(60)
        if session.driver.view()["active"]:
            print("T1 仍在背景執行。以相同設定重開網頁即可查看或關閉 T1。", flush=True)
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
