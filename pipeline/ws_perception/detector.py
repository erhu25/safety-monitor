"""只定義本機權重政策與接線介面，不匯入任何推論套件。"""

from dataclasses import dataclass
import hashlib
import importlib
import math
from pathlib import Path
from typing import Protocol, Sequence


@dataclass(frozen=True)
class PixelKeypoint:
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class Detection:
    """影像像素座標 bbox=(x1, y1, x2, y2)，類別由模型決定。"""

    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    keypoints: tuple[PixelKeypoint | None, ...] = ()


class Detector(Protocol):
    def detect(self, frame: object) -> Sequence[Detection]:
        """由 adapter 定義影像型別，回傳同一個介面。"""
        ...


def resolve_model_path(project_root: Path, weights_path: str | None) -> Path:
    """實際 adapter 載入權重前必須呼叫；絕不下載或搜尋替代模型。"""
    if weights_path is None or not isinstance(weights_path, str) or not weights_path.strip():
        raise ValueError("detector.weights_path 未設定；請填入 data/models/ 內 本機權重路徑。")
    if "://" in weights_path:
        raise ValueError("禁止模型 URL；只能指定 data/models/ 內 本機權重。")
    root = project_root.resolve()
    model_dir = root / "data" / "models"
    # 不允許把整個 models 目錄連結到專案外，避免繞過本機路徑政策。
    if model_dir.resolve() != model_dir:
        raise ValueError("data/models/ 不得透過符號連結導向其他目錄。")
    candidate = Path(weights_path)
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    if not candidate.is_relative_to(model_dir):
        raise ValueError("權重必須位於 data/models/；不接受內建模型名稱或目錄外路徑。")
    if not candidate.is_file():
        raise FileNotFoundError(f"找不到 本機權重：{candidate}；不會自動下載模型。")
    return candidate


class FakeDetector:
    """明確選用的空偵測器，僅供接線；不代表人員偵測已完成。"""

    def detect(self, frame: object) -> Sequence[Detection]:
        return ()


class PersonDetector:
    """Ultralytics adapter；只接受已存在的本機 person 偵測權重。"""

    def __init__(self, project_root: Path, weights_path: str | None, confidence_threshold: float = 0.25, task: str = 'detect', device: str = 'cpu') -> None:
        if not math.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence threshold must be between 0 and 1")
        if task not in ('detect', 'pose') or (device != 'cpu' and not device.isdigit()):
            raise ValueError('task must be detect or pose; device must be cpu or a CUDA index')
        if device != 'cpu':
            try:
                torch = importlib.import_module('torch')
                if not torch.cuda.is_available() or int(device) >= torch.cuda.device_count():
                    raise RuntimeError('CUDA device unavailable')
            except ImportError as exc:
                raise RuntimeError('CUDA requires torch') from exc
        self.task, self.device = task, device
        self.weights_path = resolve_model_path(project_root, weights_path)
        if self.weights_path.suffix.lower() != ".pt":
            raise ValueError("僅接受本機 .pt 權重，不接受模型設定檔")
        with self.weights_path.open("rb") as weights:
            self.weights_sha256 = hashlib.file_digest(weights, "sha256").hexdigest()
        try:
            backend = importlib.import_module("ultralytics")
        except ImportError as exc:
            raise ImportError("需要已安裝的 ultralytics backend；不會自動安裝") from exc
        self._model = backend.YOLO(str(self.weights_path), task=task)
        self.confidence_threshold = confidence_threshold

    def detect(self, frame: object) -> Sequence[Detection]:
        detections = []
        for result in self._model.predict(source=frame, conf=self.confidence_threshold, verbose=False, device=self.device):
            if result.boxes is None:
                continue
            points = None
            if self.task == 'pose':
                keypoints = getattr(result, 'keypoints', None)
                points = None if keypoints is None else keypoints.data
                if points is None or len(points) != len(result.boxes):
                    if len(result.boxes):
                        raise ValueError('pose boxes and keypoints do not correspond')
                    continue
            for index, box in enumerate(result.boxes):
                cls = float(box.cls[0])
                confidence = float(box.conf[0])
                coords = tuple(float(v) for v in box.xyxy[0])
                if (not math.isfinite(cls) or not cls.is_integer() or not math.isfinite(confidence)
                        or not 0 <= confidence <= 1 or len(coords) != 4
                        or not all(math.isfinite(v) for v in coords)
                        or coords[0] < 0 or coords[1] < 0
                        or coords[2] <= coords[0] or coords[3] <= coords[1]):
                    raise ValueError("invalid detection values")
                if self._model.names[int(cls)] == "person" and confidence >= self.confidence_threshold:
                    parsed = ()
                    if points is not None:
                        row = points[index]
                        if len(row) != 17:
                            raise ValueError('pose must contain 17 keypoints')
                        parsed_points = []
                        for point in row:
                            if len(point) != 3:
                                raise ValueError('invalid keypoint')
                            x, y, score = (float(v) for v in point)
                            if not all(math.isfinite(v) for v in (x, y, score)) or not 0 <= score <= 1 or x < 0 or y < 0:
                                raise ValueError('invalid keypoint values')
                            parsed_points.append(None if score == 0 else PixelKeypoint(x, y, score))
                        parsed = tuple(parsed_points)
                    detections.append(Detection("person", confidence, coords, parsed))
        return tuple(detections)
