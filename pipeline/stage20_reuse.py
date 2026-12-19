"""Stage 20 calibration reuse (AIO-352): start realtime (and, later, evaluate) on a calibration that already passed completely, after a SHORT
consistency check of the current scene against it. Owner 2026-12-14: the phones do not move in realtime, so the board only needs to be matched once.

Two steps, both fail closed (a ReuseError / a 'reject' verdict means: no position, no alert, tell the operator to calibrate again):
  1. load_source(): the saved board_pose.json (+ its board_preflight.json) must be a complete, passed, bound calibration of BOTH cameras. Nothing is
     taken from the current values to fill a hole of the source: intrinsics sha256, board_to_base sha256 / T_base_board, camera image size, rotation and
     the operator's ROI of each camera must equal what the source recorded; the preflight file must be the one the calibration was made under
     (status pass, measurement_sha256 recomputed from its content). A hand-written {"status": "ok"} file has none of that and is refused.
  2. check_camera(): a short look at the scene (<= max_seconds / max_frames, >= min_frames independent qualified frames). Only the tags inside the
     source ROI count, tags outside are ignored. The saved T_base_phone must explain where the board is seen: stage20_board.board_check with its unchanged
     median / p95 pixel limits (BD.PARAMS). It estimates no extrinsics and is NOT a new calibration and NOT a new 5 cm measurement.
Nothing here writes the source files. The check is valid for the moment of start only: a camera / board / intrinsics / rotation that changed needs a new calibration.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

import stage14_extrinsics_tiles as X
import stage16_board_extrinsics as B16
import stage20_board as BD

SCHEMA = 'stage20-live/1/calibration-reuse'
CAMERAS = ('left', 'right')
CHECK = {'max_seconds': 5.0, 'max_frames': 30, 'min_frames': 3}      # AIO-352: new implementation details of the short check; the residual limits are BD.PARAMS (unchanged)
POSE_FILE, PREFLIGHT_FILE, SESSION_FILE = 'board_pose.json', 'board_preflight.json', 'session.json'


class ReuseError(Exception):
    """The source calibration cannot be reused; the message is operator text (Traditional Chinese) and ends with what to do."""


def _sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _fail(msg):
    raise ReuseError(f'{msg}；請重新做完整校正（不會沿用或補寫舊校正）')


def _rigid(T):
    T = np.asarray(T, float)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        return False
    R = T[:3, :3]
    return bool(np.abs(R @ R.T - np.eye(3)).max() <= 1e-6 and abs(np.linalg.det(R) - 1) <= 1e-6 and list(T[3]) == [0, 0, 0, 1])


def preflight_measurement_sha256(doc):
    """Recomputes finish_preflight()'s measurement_sha256 from the saved preflight document."""
    core = {'thresholds': doc['thresholds'], 'source': doc['source'], 'cameras': {c: {k: v[k] for k in ('status', 'reasons', 'per_frame')} for c, v in doc['cameras'].items()}}
    return hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def load_source(path, intr, rots, bi):
    """path: a board_pose.json or the run folder holding it. intr {camera: PhoneIntrinsics}, rots {camera: rotation_deg} = the CURRENT setup, bi = board_inputs().
    -> {'path', 'folder', 'sha256', 'preflight_sha256', 'measurement_sha256', 'calibrated_at', 'cameras': {c: {'T_base_phone', 'roi', 'rotation_deg', 'rms_px', ...}}}.
    Raises ReuseError for anything missing, failed or different."""
    p = Path(path)
    if p.is_dir():
        p = p / POSE_FILE
    if not p.is_file():
        _fail(f'校正來源不存在：{p}')
    try:
        doc = json.loads(p.read_text(encoding='utf-8'))
    except ValueError as e:
        _fail(f'校正來源不是有效的 JSON：{p}（{e}）')
    if not isinstance(doc, dict) or doc.get('schema') != BD.SCHEMA:
        _fail(f'校正來源格式不符（schema 必須是 {BD.SCHEMA}）：{p}')
    folder = p.parent
    # ---- the preflight this calibration was made under: present, passed, content matches its own hash and the hash the calibration recorded
    bound = doc.get('preflight') or {}
    pf_path = folder / PREFLIGHT_FILE
    if bound.get('status') != 'pass' or not bound.get('measurement_sha256'):
        _fail('校正來源沒有「通過」的預檢綁定（preflight.status 不是 pass）')
    if not pf_path.is_file():
        _fail(f'校正來源缺少預檢證據 {PREFLIGHT_FILE}（沒有證據就不採信 status ok）')
    try:
        pf = json.loads(pf_path.read_text(encoding='utf-8'))
        recomputed = preflight_measurement_sha256(pf)
    except (ValueError, KeyError, TypeError) as e:
        _fail(f'預檢證據無法讀取或重算：{e}')
    if pf.get('status') != 'pass' or pf.get('measurement_sha256') != bound['measurement_sha256'] or recomputed != bound['measurement_sha256']:
        _fail('預檢證據與校正來源不一致（status 不是 pass，或 measurement_sha256 重算後不同）')
    # ---- board
    b = doc.get('board_to_base') or {}
    if b.get('sha256') != bi['source']['sha256']:
        _fail('校正來源的 board_to_base sha256 與目前使用的不同')
    try:
        if not np.allclose(np.array(doc['T_base_board'], float), bi['T_base_board'], atol=1e-9):
            _fail('校正來源的 T_base_board 與目前使用的不同')
    except (KeyError, ValueError, TypeError):
        _fail('校正來源沒有可用的 T_base_board')
    cams_doc, cams = doc.get('cameras') or {}, {}
    for c in CAMERAS:
        r = cams_doc.get(c)
        if not isinstance(r, dict):
            _fail(f'校正來源缺少 {c} 相機')
        if r.get('status') != 'ok' or (r.get('gates') or {}).get('verdict') != 'ok':
            _fail(f'校正來源的 {c} 相機沒有通過校正門檻（status={r.get("status")}）')
        if (r.get('frame_source') or {}).get('kind') != 'preflight_received_frames':
            _fail(f'校正來源的 {c} 不是在通過預檢的那批影格上校正的')
        i_doc, i_now = (doc.get('intrinsics') or {}).get(c) or {}, intr[c]
        rec = i_now.record()
        if i_doc.get('sha256') != rec['sha256'] or (r.get('intrinsics') or {}).get('sha256') != rec['sha256']:
            _fail(f'{c} 的內參檔 sha256 與校正來源不同')
        if list(i_doc.get('image_size') or []) != list(rec['image_size']) or list((r.get('intrinsics') or {}).get('image_size') or []) != list(rec['image_size']):
            _fail(f'{c} 的影像尺寸與校正來源不同')
        if (i_doc.get('model'), i_doc.get('file')) != (rec['model'], rec['file']):
            _fail(f'{c} 的手機型號／內參檔名與校正來源不同（左右相機身份）')
        if r.get('rotation_deg') != rots.get(c, 0):
            _fail(f'{c} 的旋轉（來源 {r.get("rotation_deg")}°、目前 {rots.get(c, 0)}°）與校正來源不同')
        roi = (r.get('selection') or {}).get('roi')
        W, H = rec['image_size']
        if (not isinstance(roi, list) or len(roi) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in roi)
                or roi[2] <= 0 or roi[3] <= 0 or roi[0] < 0 or roi[1] < 0 or roi[0] + roi[2] > W or roi[1] + roi[3] > H):
            _fail(f'校正來源的 {c} 沒有保存有效的操作員框選（selection.roi）')
        T = r.get('T_base_phone')
        if T is None or not _rigid(T):
            _fail(f'校正來源的 {c} T_base_phone 不是有限的剛體變換')
        solve = (r.get('chosen') or {}).get('solve') or {}
        cams[c] = {'T_base_phone': np.array(T, float), 'roi': [float(v) for v in roi], 'rotation_deg': r['rotation_deg'], 'rms_px': solve.get('rms_px'),
                   'intrinsics': rec}
    when = None
    s = folder / SESSION_FILE
    if s.is_file():
        try:
            ns = json.loads(s.read_text(encoding='utf-8')).get('started_wall_ns')
            when = {'kind': 'session.started_wall_ns', 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(ns / 1e9))} if ns else None
        except ValueError:
            when = None
    when = when or {'kind': 'file_mtime', 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(p.stat().st_mtime))}
    return {'path': str(p), 'folder': str(folder), 'sha256': _sha_file(p), 'preflight_sha256': _sha_file(pf_path), 'measurement_sha256': bound['measurement_sha256'],
            'run': doc.get('run'), 'head': doc.get('head'), 'calibrated_at': when, 'cameras': cams}


def qualified_entry(img, roi, layout, det):
    """One frame -> ('qualified', per-entry for board_check) | ('ambiguous', reason) | ('unusable', reason). Detection runs only in the ROI (padded crop, up-scales),
    exactly as the calibration did; tags outside it are never seen. A duplicated / foreign id inside the ROI is ambiguous (nothing is guessed)."""
    if img is None:
        return 'unusable', 'undecodable'
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dr = B16.detect_board_roi(gray, [int(round(v)) for v in roi], BD.ROI_PAD_PX, BD.ROI_SCALES, layout, BD.ROI_PARAMS, det, centre_in_roi=True)
    if dr['duplicates']:
        return 'ambiguous', f"duplicate_id_in_roi: {dr['duplicates']}"
    if dr['foreign']:
        return 'ambiguous', f"unexpected_id_in_roi: {dr['foreign']}"
    if sorted(dr['tags']) != list(BD.BOARD_IDS):
        return 'unusable', f"ids_in_roi: {sorted(dr['tags'])}"
    bad = {v: X.quad_problem(t['corners'], BD.ROI_PARAMS) for v, t in dr['tags'].items()}
    bad = {v: p for v, p in bad.items() if p}
    if bad:
        return 'unusable', f'quad_problem: {bad}'
    return 'qualified', {'status': 'selected', 'candidates': [{'corners_px': {str(v): np.round(t['corners'], 3).tolist() for v, t in sorted(dr['tags'].items())}}]}


def check_camera(cam, frames, src, K, D, layout, T_base_board, params=BD.PARAMS, limits=None, clock=time.monotonic):
    """frames: iterable of (row, image | None), already bounded by the receiver (max_seconds / max_frames); it is also bounded here. src = load_source()['cameras'][cam].
    The result is built from THIS call's frames only (no state is kept between calls). -> {'camera', 'verdict': 'pass' | 'reject', 'reason', ...}."""
    lim = {**CHECK, **(limits or {})}
    t0, det = clock(), B16.make_detector()
    per, seqs, examined, notes = [], [], 0, {}
    out = {'camera': cam, 'roi_xywh': src['roi'], 'rotation_deg': src['rotation_deg'], 'limits': dict(lim),
           'residual_limits_px': {'median_px': params['pixel_median_max_px'], 'p95_px': params['pixel_p95_max_px']}}

    def done(verdict, reason, check=None):
        return {**out, 'verdict': verdict, 'reason': reason, 'frames_examined': examined, 'qualified_frames': len(per), 'qualified_seqs': seqs, 'frame_notes': notes,
                'seconds': round(clock() - t0, 3), 'board_check': check}
    for row, img in frames:
        if examined >= lim['max_frames'] or clock() - t0 > lim['max_seconds']:
            break
        examined += 1
        kind, val = qualified_entry(img, src['roi'], layout, det)
        if kind == 'ambiguous':
            notes[val.split(':')[0]] = notes.get(val.split(':')[0], 0) + 1
            return done('reject', f'ambiguous_in_roi: {val}')
        if kind == 'unusable':
            notes[val.split(':')[0]] = notes.get(val.split(':')[0], 0) + 1
            continue
        per.append(val)
        seqs.append(row['seq'])
        if len(per) >= lim['min_frames']:
            break
    if len(per) < lim['min_frames']:
        return done('reject', f"board_not_observed: only {len(per)} of the needed {lim['min_frames']} qualified frames inside the ROI in {examined} frames / {round(clock() - t0, 1)} s")
    chk = BD.board_check(per, K, D, layout, T_base_board, src['T_base_phone'], params)
    if chk['verdict'] != 'consistent':
        return done('reject', f"board_{chk['verdict']}: median {chk['median_px']} px / p95 {chk['p95_px']} px (limits {chk['limits']['median_px']} / {chk['limits']['p95_px']}), the board is not where the saved calibration puts it", chk)
    return done('pass', None, chk)


def result_document(source, results, started_wall):
    """The record of one start, to be written NEXT to the run (never over the source). ok only when both cameras passed."""
    ok = all(results.get(c, {}).get('verdict') == 'pass' for c in CAMERAS)
    return {'schema': SCHEMA, 'ticket': 'AIO-352', 'status': 'ok' if ok else 'rejected', 'checked_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(started_wall)),
            'source': {k: source[k] for k in ('path', 'sha256', 'preflight_sha256', 'measurement_sha256', 'run', 'head', 'calibrated_at')},
            'check': {c: results.get(c) for c in CAMERAS}, 'params': {'check': CHECK, 'residual': {'pixel_median_max_px': BD.PARAMS['pixel_median_max_px'], 'pixel_p95_max_px': BD.PARAMS['pixel_p95_max_px']}},
            'claim': 'the saved calibration was re-validated against the scene at THIS start (short board consistency check inside the saved ROI). It is not a new calibration and not a new 5 cm '
                     'measurement. A moved phone / board, other intrinsics or rotation needs a new calibration; the check holds for the moment of the start only.'}
