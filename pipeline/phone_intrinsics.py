"""Per-phone camera intrinsics from the calibration website (schema_version = 1), one JSON file per phone model (AIO-293).

Files live in configs/phone_intrinsics/ and are kept exactly as the website produced them: <Model>-<anything>.json, the model is the text
before the FIRST '-' (case kept: Lenovo, POCOX8). Nothing here falls back to another file or to old values: a missing / ambiguous /
unreadable / out-of-quality file raises IntrinsicsError with a reason in Chinese that the UI shows as is.

Three separate states per model (list_models):
  selectable  the file name gives a model name (it is in the menu)
  readable    the file parses and has the schema_version=1 fields
  usable      it also passes the quality gate and may be used for positioning
The quality gate re-uses the stage 14 limits (tools/stage14_intrinsics.py DEFAULTS and check_solution) and relaxes none of them.
Orientation: K is used exactly as the file gives it, for image_size (landscape 1920x1080 for both Owner files): axes are never swapped and K is
never transposed. camera.capture_settings is the size REQUESTED from the browser (Owner correction on AIO-150, 2026-12-12), so a request that
differs from image_size is not a conflict and does not block. orientation_notes() lists what the file does and does not confirm.
Intrinsics only. Extrinsics (T_base_phone) are a different file and are NOT implied by a phone model.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / 'configs' / 'phone_intrinsics'
MODEL_RE = re.compile(r'^[A-Za-z0-9_]+$')
SCHEMA_VERSION = 1


class IntrinsicsError(Exception):
    """Message is Chinese, ready to show to the operator."""


def _stage14():
    sys.path[:0] = [str(ROOT)]
    import stage14_intrinsics as I  # noqa: WPS433 (lazy: needs cv2)
    return I


def model_of(file_name):
    """'Lenovo-camera_0_facing_back.json' -> 'Lenovo' (text before the first '-')."""
    stem = Path(file_name).name
    if not stem.endswith('.json') or '-' not in stem:
        return None
    m = stem.split('-', 1)[0]
    return m if MODEL_RE.match(m) else None


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def model_dir(d=None):
    return Path(d) if d else MODEL_DIR


def files_by_model(d=None):
    out = {}
    root = model_dir(d)
    if root.is_dir():
        for p in sorted(root.glob('*.json')):
            m = model_of(p.name)
            if m:
                out.setdefault(m, []).append(p)
    return out


def _fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def parse(path):
    """Read + schema check (no quality gate). Returns a dict with K, D, size, rms, per_view, capture, ... or raises IntrinsicsError."""
    p = Path(path)
    try:
        doc = json.loads(p.read_text(encoding='utf-8'))
    except OSError as e:
        raise IntrinsicsError(f'讀不到內參檔 {p.name}：{e}')
    except ValueError as e:
        raise IntrinsicsError(f'內參檔 {p.name} 不是合法 JSON：{e}')
    if not isinstance(doc, dict) or doc.get('schema_version') != SCHEMA_VERSION:
        raise IntrinsicsError(f'內參檔 {p.name} 的 schema_version 不是 {SCHEMA_VERSION}（讀到 {doc.get("schema_version") if isinstance(doc, dict) else None!r}），不支援')
    intr = doc.get('intrinsic')
    cam = doc.get('camera')
    if not isinstance(intr, dict) or not isinstance(cam, dict):
        raise IntrinsicsError(f'內參檔 {p.name} 缺少 intrinsic 或 camera 區塊')

    def bad(what):
        raise IntrinsicsError(f'內參檔 {p.name} 的 {what}')

    km = intr.get('camera_matrix')
    if not (isinstance(km, list) and len(km) == 3 and all(isinstance(r, list) and len(r) == 3 and all(_fin(v) for v in r) for r in km)):
        bad('camera_matrix 不是有限數值的 3x3')
    if km[0][1] != 0 or km[1][0] != 0 or km[2] != [0, 0, 1] or km[0][0] <= 0 or km[1][1] <= 0:
        bad('camera_matrix 不是標準針孔形式（需 fx,fy>0、skew=0、最後一列 0 0 1）')
    dc = intr.get('dist_coeffs')
    if not (isinstance(dc, list) and len(dc) == 5 and all(_fin(v) for v in dc)):
        bad('dist_coeffs 不是 5 個有限數值（k1 k2 p1 p2 k3）')
    if intr.get('distortion_model') != 'opencv_plumb_bob':
        bad(f'distortion_model 是 {intr.get("distortion_model")!r}，只支援 opencv_plumb_bob')
    sz = intr.get('image_size')
    if not (isinstance(sz, list) and len(sz) == 2 and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in sz)):
        bad('image_size 不是 [寬, 高] 的正整數')
    rms = intr.get('rms_reprojection_error_px')
    if not _fin(rms) or rms < 0:
        bad('rms_reprojection_error_px 不是 >= 0 的有限數值')
    pv = intr.get('per_view_errors_px')
    if not (isinstance(pv, list) and pv and all(isinstance(o, dict) and _fin(o.get('error_px')) and o['error_px'] >= 0 for o in pv)):
        bad('per_view_errors_px 不是非空的物件陣列（每筆要有 error_px >= 0）')
    cs = cam.get('capture_settings')
    if not (isinstance(cs, dict) and all(isinstance(cs.get(k), int) and not isinstance(cs.get(k), bool) and cs[k] > 0 for k in ('width', 'height'))):
        bad('camera.capture_settings 缺 width / height 正整數')
    return {'K': [[float(v) for v in r] for r in km], 'D': [float(v) for v in dc], 'size': (sz[0], sz[1]), 'rms': float(rms),
            'per_view': [float(o['error_px']) for o in pv], 'num_images': intr.get('num_images'),
            'capture': (cs['width'], cs['height']), 'calibrated_at': intr.get('calibrated_at')}


def orientation_notes(par):
    """What the file itself says about the orientation of K (text lines). Diagnostics only: they never block and never change K.
    Confirmed = checkable from the numbers in the file; unconfirmed = needs evidence the file does not contain (corner points, frames)."""
    K, (w, h), cap = par['K'], par['size'], par['capture']
    cx, cy = K[0][2], K[1][2]
    asis = math.hypot(cx - w / 2, cy - h / 2)
    swapped = math.hypot(cx - h / 2, cy - w / 2)        # the distance if the principal point belonged to a (h x w) image, i.e. K transposed in size
    out = [f'方向檢查｜已確認：image_size {w}x{h} 為{"橫向" if w >= h else "縱向"}；K 以 image_size 解讀，主點 (cx {cx:.1f}, cy {cy:.1f}) 距影像中心 {asis:.1f} px，'
           f'若把軸對調成 {h}x{w} 則距中心 {swapped:.1f} px（{"原方向較近" if asis < swapped else "對調較近"}）；fx {K[0][0]:.1f} / fy {K[1][1]:.1f}，比值 {K[0][0] / K[1][1]:.3f}']
    if tuple(cap) != (w, h):
        out.append(f'方向檢查｜capture_settings {cap[0]}x{cap[1]} 只是網頁請求值（Owner 更正，AIO-150），與 image_size 不同不視為衝突，不交換軸、不轉置')
    out.append('方向檢查｜未確認：檔內沒有角點座標或影格，無法獨立驗證 K 與實際串流畫面的軸向；主點偏離中心、離群誤差屬品質診斷，不能單憑這些數值判定轉置；缺少「同一支手機、同設定的串流影格＋棋盤角點」才能確認')
    return out


def quality(par):
    """(blocking reasons, diagnostics) for a parsed file. Limits = stage 14 DEFAULTS, none relaxed."""
    import numpy as np
    I = _stage14()
    lim = I.DEFAULTS
    K, D, size, ev = np.array(par['K']), np.array(par['D']), par['size'], np.array(par['per_view'])
    w, h = size
    med, p95 = float(np.median(ev)), float(np.percentile(ev, 95))
    worst = int(np.argmax(ev))
    diag = [f'RMS {par["rms"]:g} px（上限 {lim["pixel_median_max_px"]:g}）', f'每張誤差 中位數 {med:.4f} / p95 {p95:.4f} px（上限 {lim["pixel_median_max_px"]:g} / {lim["pixel_p95_max_px"]:g}）',
            f'最差一張 index {worst}：{ev[worst]:g} px',
            '單張誤差超過 ' + f'{lim["pixel_median_max_px"]:g} px 的照片：' + ('、'.join(f'index {i}={ev[i]:g}' for i in range(len(ev)) if ev[i] > lim['pixel_median_max_px']) or '無'), f'cx {K[0, 2]:.2f}（影像中心 {w / 2:g}）、cy {K[1, 2]:.2f}（影像中心 {h / 2:g}）',
            f'k1 {D[0]:.4f} k2 {D[1]:.4f} p1 {D[2]:.4f} p2 {D[3]:.4f} k3 {D[4]:.4f}', f'照片張數 {par["num_images"]}，網頁請求尺寸（capture_settings）{par["capture"][0]}x{par["capture"][1]}，image_size {w}x{h}'] + orientation_notes(par)
    bad = []
    names = {'non_finite_solution': '內參含非有限數值', 'distortion_coefficient_out_of_range': '畸變係數超出 stage14 上限（|k1|<=2、|k2|<=5、|k3|<=20、|p|<=0.1）',
             'radial_distortion_not_monotonic_in_image': '徑向畸變在影像範圍內不單調（k3 等係數不合理），需重拍',
             'focal': '焦距超出 stage14 範圍', 'principal': '主點離影像中心超過 20%', 'fx': 'fx/fy 比例超出 0.9–1.1'}
    for r in I.check_solution(K, D, None, size, lim):
        bad.append(names.get(r, names.get(r.split('_')[0], r)) + f'（{r}）')
    if par['rms'] > lim['pixel_median_max_px']:
        bad.append(f'RMS {par["rms"]:g} px 超過 {lim["pixel_median_max_px"]:g} px，需重拍')
    if med > lim['pixel_median_max_px'] or p95 > lim['pixel_p95_max_px']:
        bad.append(f'每張誤差中位數 {med:.3f} / p95 {p95:.3f} px 超過 {lim["pixel_median_max_px"]:g} / {lim["pixel_p95_max_px"]:g} px，需重拍')
    n = len(par['per_view'])
    if n < lim['min_poses'] or par['num_images'] != n:
        bad.append(f'照片張數不足或與 per_view_errors_px 筆數不符（num_images={par["num_images"]}、筆數 {n}、至少 {lim["min_poses"]}）')
    return bad, diag


def status(model, d=None):
    """One menu row: model, file, sha256, state in (usable, blocked, unreadable, missing, ambiguous), reasons (list), diagnostics (list)."""
    row = {'model': model, 'file': None, 'sha256': None, 'state': 'missing', 'selectable': False, 'readable': False, 'usable': False, 'reasons': [], 'diagnostics': []}
    files = files_by_model(d).get(model, [])
    if not files:
        row['reasons'].append(f'找不到型號 {model} 的內參檔（{model_dir(d)}/{model}-*.json）')
        return row
    row['selectable'] = True
    if len(files) > 1:
        row.update(state='ambiguous')
        row['reasons'].append(f'型號 {model} 有 {len(files)} 個內參檔（{", ".join(f.name for f in files)}），無法決定用哪一個；請只留一個')
        return row
    p = files[0]
    row.update(file=p.name)
    try:
        row['sha256'] = sha256_file(p)
    except OSError as e:                                # e.g. mode 600 owned by another user: this one file is unreadable, the menu must still be built
        row.update(state='unreadable')
        row['reasons'].append(f'讀不到內參檔 {p.name}：{e}（檔案權限：目前執行帳號不能讀取，請讓執行 UI 的帳號可讀）')
        return row
    try:
        par = parse(p)
    except IntrinsicsError as e:
        row.update(state='unreadable')
        row['reasons'].append(str(e))
        return row
    row['readable'] = True
    bad, diag = quality(par)
    row.update(diagnostics=diag, reasons=bad, state='blocked' if bad else 'usable', usable=not bad, size=list(par['size']))
    return row


def list_models(d=None):
    return [status(m, d) for m in sorted(files_by_model(d))]


class PhoneIntrinsics:
    def __init__(self, row, par):
        self.model, self.file, self.sha256, self.size = row['model'], row['file'], row['sha256'], par['size']
        self.K, self.D, self.rms = par['K'], par['D'], par['rms']

    def camera_info(self):
        """Same shape as the Owner camera_info files read by stage20_sync_3d.build_cameras."""
        return {'width': self.size[0], 'height': self.size[1], 'distortion_model': 'plumb_bob', 'k': [v for r in self.K for v in r], 'd': list(self.D)}

    def record(self):
        return {'model': self.model, 'file': self.file, 'sha256': self.sha256, 'image_size': list(self.size)}


def load(model, d=None, want_sha256=None):
    """The ONLY way to get intrinsics for positioning. Raises IntrinsicsError (Chinese) for no model / missing / ambiguous / unreadable / blocked."""
    if not isinstance(model, str) or not model.strip():
        raise IntrinsicsError('尚未選擇手機型號：請在介面選擇這支手機的型號（不會自動套用任何預設內參）')
    model = model.strip()
    if not MODEL_RE.match(model):
        raise IntrinsicsError(f'手機型號 {model!r} 格式不對（只能用英數字與底線）')
    row = status(model, d)
    if row['state'] in ('missing', 'ambiguous', 'unreadable'):
        raise IntrinsicsError(row['reasons'][0])
    if row['state'] == 'blocked':
        raise IntrinsicsError(f'型號 {model} 的內參不能用於定位：' + '；'.join(row['reasons']))
    if want_sha256 and row['sha256'] != want_sha256:
        raise IntrinsicsError(f'型號 {model} 的內參檔與錄製當時不同（SHA-256 不符），不能用來評估這次錄製')
    return PhoneIntrinsics(row, parse(model_dir(d) / row['file']))
