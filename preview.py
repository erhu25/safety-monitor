"""Read-only view of the running detection: newest decision, newest annotated frame per phone.

Everything here only reads files the detection writes. Nothing here feeds a decision.
"""

import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "pipeline")]

CAMERAS = ("left", "right")


def tail_json(path: Path, size: int = 400_000) -> list[dict]:
    """Complete JSON lines from the end of a file another process is still writing."""
    try:
        with open(path, "rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - size))
            data = stream.read()
    except OSError:
        return []
    lines = data.split(b"\n")
    lines = lines[1:-1] if len(data) >= size else lines[:-1]
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


class Preview:
    def __init__(self, live_config: Path) -> None:
        self.live = json.loads(live_config.read_text(encoding="utf-8"))
        base = json.loads((ROOT / self.live["base_config"]).read_text(encoding="utf-8"))
        self.sessions = ROOT / base["output_root"]
        self.blobs = (ROOT / self.live["blob_root"]).resolve()

    def realtime_dir(self, run: str) -> Path:
        return self.sessions / run / "realtime"

    def detection(self, run: str | None) -> dict:
        """Newest decision and the newest detected frame per phone, each with its age."""
        out = {"decision": None, "cameras": {}}
        if not run:
            return out
        rt, now = self.realtime_dir(run), time.time()
        try:
            t0 = json.loads((rt / "realtime_t0.json").read_text(encoding="utf-8"))["t0_wall_ns"] / 1e9
        except (OSError, ValueError, KeyError, TypeError):
            t0 = None
        rows = [row for row in tail_json(rt / "decisions.jsonl", 20_000)
                if "status" in row]
        if rows and t0 is not None:
            row = rows[-1]
            out["decision"] = {
                "status": row.get("status"), "reasons": row.get("reasons") or [],
                "min_distance_m": row.get("min_distance_m"),
                "persons_tracked": len(row.get("persons_tracked") or {}),
                "cameras_in_frame": row.get("cameras_in_frame") or [],
                "clear_run": row.get("clear_run"),
                "age_s": round(now - (t0 + float(row.get("now_s") or 0)), 2),
            }
        for camera in CAMERAS:
            try:
                value = json.loads((rt / f"live_{camera}.json").read_text(encoding="utf-8"))
                out["cameras"][camera] = {"persons": len(value["persons"]),
                                          "age_s": round(now - value["t_wall_ns"] / 1e9, 2)}
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return out

    def frame(self, run: str | None, camera: str) -> bytes | None:
        """JPEG (960 px wide, upright) of the newest frame the detector looked at, with its boxes."""
        if not run or camera not in CAMERAS:
            return None
        try:
            import cv2
            import pose_draw
            import stage21_orientation as OR

            value = json.loads((self.realtime_dir(run) / f"live_{camera}.json")
                               .read_text(encoding="utf-8"))
            with open(self.blobs / run / f"{camera}.mjpeg", "rb") as stream:
                stream.seek(int(value["offset"]))
                data = stream.read(int(value["size"]))
            image = OR.decode(data, int(value.get("rotation_deg") or 0))
            if image is None:
                return None
            scale = 960.0 / image.shape[1]
            image = cv2.resize(image, (960, max(1, int(round(image.shape[0] * scale)))))
            pose_draw.draw_persons(image, value["persons"], scale)
            ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 72])
            return jpg.tobytes() if ok else None
        except (OSError, ValueError, KeyError, TypeError, ImportError):
            return None
        except Exception as exc:  # noqa: BLE001 - a bad frame must not take the page down
            if type(exc).__name__ in ("OrientationError", "error"):
                return None
            raise
