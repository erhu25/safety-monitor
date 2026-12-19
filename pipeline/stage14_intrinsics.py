"""Stage 14 slice 1 (AIO-266): per-camera checkerboard-video intrinsics calibration (full pinhole K + D k1,k2,p1,p2,k3), with
per-frame accept/reject reasons, a hold-out check, a complete rejection report when real material is missing, and an isolated
synthetic validation suite. Offline and bounded; reuses OpenCV / NumPy / stdlib only.

Meaning of the outputs: ``intrinsics_usable`` only says the K/D solution may feed later estimation (pixel diagnostics median <= 3 px,
p95 <= 8 px on both the fit set and the held-out poses). It is NOT the 5 cm acceptance. ``metric_calibration_passed`` is always false
and ``world_transform_enabled`` is always false in this slice. Synthetic results never write into real fields.

Exit codes: 0 artifacts complete (NOT a calibration pass; read each camera's ``status``); 2 config error or an existing output
directory (nothing is overwritten).
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'stage14-intrinsics/1'
CONFIG_SCHEMA = 'stage14-intrinsics-config/1'
DEFAULTS = {
    'pixel_median_max_px': 3.0, 'pixel_p95_max_px': 8.0,          # stage13 pixel diagnostic limits (applied to fit AND hold-out)
    'min_poses': 15, 'min_holdout': 3, 'max_poses': 40,           # distinct accepted poses (incl. hold-out) / hold-out count
    'scan_stride': 3, 'max_scan_frames': 2000,
    'min_pose_distance': 0.06,                                   # descriptor distance below which a frame is a near duplicate
    'min_sharpness_ratio': 0.02,                                 # var(Laplacian)/var(gray) inside the board box (initial guess, not validated on real video)
    'min_coverage_frac': 0.6, 'min_tilt_log': 0.08, 'min_tilted_poses': 4,
    'f_range_over_width': [0.3, 3.0], 'max_pp_offset_frac': 0.2, 'fxfy_ratio_range': [0.9, 1.1],
    'max_abs_k1': 2.0, 'max_abs_k2': 5.0, 'max_abs_k3': 20.0, 'max_abs_p': 0.1, 'max_fx_rel_std': 0.05,
    'max_overlays': 60,
}
REJECT_REASONS = ['no_chessboard', 'blurry', 'non_finite_corners', 'near_duplicate_pose', 'surplus_pose_not_used']


class StageError(Exception):
    """Configuration error or output-directory collision (exit 2)."""


# ---------- helpers ----------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git_head():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def jsonable(x):
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def write_json(path: Path, obj):
    path.write_text(json.dumps(jsonable(obj), indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def stats(values) -> dict:
    """median / p95 / rms / n of per-corner errors. Empty or non-finite -> nulls with a reason (never 0)."""
    v = np.asarray(values, float).ravel()
    if v.size == 0:
        return {'n': 0, 'median_px': None, 'p95_px': None, 'rms_px': None, 'reason': 'no residuals available'}
    if not np.all(np.isfinite(v)):
        return {'n': int(v.size), 'median_px': None, 'p95_px': None, 'rms_px': None, 'reason': 'non-finite residual'}
    v = np.abs(v)
    return {'n': int(v.size), 'median_px': float(np.median(v)), 'p95_px': float(np.percentile(v, 95)),
            'rms_px': float(np.sqrt(np.mean(v ** 2))), 'reason': None}


def board_object_points(board: dict, square_m: float) -> np.ndarray:
    cols, rows = board['inner_corners']
    obj = np.zeros((cols * rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return obj


# ---------- detection ----------
def detect_corners(gray: np.ndarray, board: dict):
    cols, rows = board['inner_corners']
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    try:
        ok, c = cv2.findChessboardCornersSB(gray, (cols, rows), flags)
    except cv2.error:
        ok, c = False, None
    if ok and c is not None:
        return c.reshape(-1, 2).astype(np.float64)
    ok, c = cv2.findChessboardCorners(gray, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    c = cv2.cornerSubPix(gray, c, (7, 7), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 50, 1e-4))
    return c.reshape(-1, 2).astype(np.float64)


def sharpness_ratio(gray: np.ndarray, corners: np.ndarray) -> float:
    x0, y0 = np.floor(corners.min(0)).astype(int)
    x1, y1 = np.ceil(corners.max(0)).astype(int)
    crop = gray[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1].astype(np.float64)
    if crop.size < 16:
        return 0.0
    return float(cv2.Laplacian(crop, cv2.CV_64F).var() / (crop.var() + 1e-9))


def pose_descriptor(corners: np.ndarray, board: dict, size) -> np.ndarray:
    """[cx/w, cy/h, 0.5*log(area scale), tilt_x, tilt_y, in-plane angle/pi]; used to reject near-duplicate poses."""
    cols, rows = board['inner_corners']
    g = corners.reshape(rows, cols, 2)
    w, h = size
    cen = g.reshape(-1, 2).mean(0)
    quad = np.array([g[0, 0], g[0, -1], g[-1, -1], g[-1, 0]])
    area = 0.5 * abs(np.dot(quad[:, 0], np.roll(quad[:, 1], -1)) - np.dot(quad[:, 1], np.roll(quad[:, 0], -1)))
    top, bot = np.linalg.norm(g[0, -1] - g[0, 0]), np.linalg.norm(g[-1, -1] - g[-1, 0])
    left, right = np.linalg.norm(g[-1, 0] - g[0, 0]), np.linalg.norm(g[-1, -1] - g[0, -1])
    tilt_x = math.log(max(top, 1e-9) / max(bot, 1e-9))
    tilt_y = math.log(max(left, 1e-9) / max(right, 1e-9))
    ang = math.atan2(*(g[0, -1] - g[0, 0])[::-1])
    return np.array([cen[0] / w, cen[1] / h, 0.5 * math.log(max(area, 1e-9) / (w * h)), tilt_x, tilt_y, ang / math.pi])


# ---------- calibration core (works on detections, no images) ----------
def classify_detection(corners, size, sharp, params):
    """Reason string for a rejected detection, or None when the frame is a usable candidate."""
    if corners is None:
        return 'no_chessboard'
    c = np.asarray(corners, float)
    if not np.all(np.isfinite(c)):
        return 'non_finite_corners'
    if sharp is not None and sharp < params['min_sharpness_ratio']:
        return 'blurry'
    return None


SPREAD_WEIGHTS = np.array([1.0, 1.0, 0.5, 2.0, 2.0, 0.5])   # fixed (data independent) weights: position, scale, tilt, in-plane angle


def holdout_indices(n: int, k: int) -> set:
    return {int(round(v)) for v in np.linspace(1, n - 2, k)} if n >= k + 3 else set()


def spread_select(pool: list, n: int) -> list:
    """Deterministic farthest-point sampling over the weighted pose descriptor (position, scale, tilt, angle) of ALL deduplicated candidates
    of the whole video. Start: the candidate farthest from the pool centroid. Ties: lowest frame_index. Uses geometry only (never the
    reprojection result, never a known K/D). Returns the chosen candidates in selection order."""
    X = np.array([c['desc'] for c in pool]) * SPREAD_WEIGHTS
    order = sorted(range(len(pool)), key=lambda i: pool[i]['frame_index'])
    d0 = np.linalg.norm(X - X.mean(0), axis=1)
    first = max(order, key=lambda i: (round(float(d0[i]), 12), -pool[i]['frame_index']))
    chosen = [first]
    mind = np.linalg.norm(X - X[first], axis=1)
    while len(chosen) < min(n, len(pool)):
        best = max(order, key=lambda i: (-1.0 if i in chosen else round(float(mind[i]), 12), -pool[i]['frame_index']))
        chosen.append(best)
        mind = np.minimum(mind, np.linalg.norm(X - X[best], axis=1))
    return [pool[i] for i in chosen]


def select_poses(cands: list, params: dict):
    """1) greedy near-duplicate rejection in frame order over ALL candidates of the video (no cap); 2) when more than max_poses remain, a
    deterministic spread selection (spread_select) over the whole video; 3) deterministic spread hold-out in frame order. Mutates cands'
    'reason' / 'selection_rank'. Returns the kept candidates in frame order. Sets select_poses.pool (deduplicated candidates) for reporting."""
    pool = []
    for c in cands:
        d = [np.linalg.norm(c['desc'] - k['desc']) for k in pool]
        if d and min(d) < params['min_pose_distance']:
            c['reason'] = 'near_duplicate_pose'
        else:
            pool.append(c)
    chosen = spread_select(pool, params['max_poses']) if len(pool) > params['max_poses'] else list(pool)
    for r, c in enumerate(chosen):
        c['selection_rank'] = r
    ids = {id(c) for c in chosen}
    for c in pool:
        if id(c) not in ids:
            c['reason'] = 'surplus_pose_not_used'
    kept = sorted(chosen, key=lambda c: c['frame_index'])
    hold = holdout_indices(len(kept), params['min_holdout'])
    for i, c in enumerate(kept):
        c['role'] = 'holdout' if i in hold else 'fit'
        c['reason'] = 'accepted_holdout' if i in hold else 'accepted_fit'
    select_poses.pool = pool
    return kept


def pose_conditions(fit: list, size, p: dict):
    if not fit:
        return None
    pts = np.concatenate([c['corners'] for c in fit])
    ext = (float(np.ptp(pts[:, 0]) / size[0]), float(np.ptp(pts[:, 1]) / size[1]))
    tilted = sum(1 for c in fit if max(abs(c['desc'][3]), abs(c['desc'][4])) >= p['min_tilt_log'])
    return {'corner_extent_frac': list(ext), 'tilted_poses': tilted, 'scale_log_span': float(np.ptp([c['desc'][2] for c in fit])),
            'min_coverage_frac': p['min_coverage_frac'], 'min_tilted_poses': p['min_tilted_poses'], 'n_poses': len(fit)}


def selection_comparison(pool: list, kept: list, size, p: dict) -> dict:
    """Information only: coverage / tilt of (a) the old first-N-in-frame-order choice, (b) the new spread choice, (c) the whole
    deduplicated pool. The old choice is NOT used for any decision."""
    def fit_of(lst):
        h = holdout_indices(len(lst), p['min_holdout'])
        return [c for i, c in enumerate(lst) if i not in h]
    legacy = sorted(pool, key=lambda c: c['frame_index'])[:p['max_poses']]
    return {'legacy_first_n_in_frame_order': pose_conditions(fit_of(legacy), size, p),
            'spread_selected': pose_conditions([c for c in kept if c['role'] == 'fit'], size, p),
            'all_deduplicated_candidates': pose_conditions(pool, size, p),
            'spread_weights': SPREAD_WEIGHTS.tolist()}


def radial_monotonic(D, f, size) -> bool:
    k1, k2, k3 = float(D[0]), float(D[1]), float(D[4])
    rmax = math.hypot(size[0] / 2, size[1] / 2) / f
    r = np.linspace(0, rmax, 400)
    d = 1 + 3 * k1 * r ** 2 + 5 * k2 * r ** 4 + 7 * k3 * r ** 6   # d(r*(1+k1 r^2+k2 r^4+k3 r^6))/dr
    return bool(np.all(d > 0))


def check_solution(K, D, std, size, params) -> list:
    bad = []
    arr = np.concatenate([np.asarray(K, float).ravel(), np.asarray(D, float).ravel()])
    if not np.all(np.isfinite(arr)):
        return ['non_finite_solution']
    w, h = size
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    lo, hi = params['f_range_over_width']
    if not (lo * w <= fx <= hi * w and lo * w <= fy <= hi * w):
        bad.append(f'focal_out_of_range fx={fx:.1f} fy={fy:.1f}')
    if abs(cx - w / 2) > params['max_pp_offset_frac'] * w or abs(cy - h / 2) > params['max_pp_offset_frac'] * h:
        bad.append(f'principal_point_far_from_centre cx={cx:.1f} cy={cy:.1f}')
    r = fx / fy if fy else float('inf')
    if not (params['fxfy_ratio_range'][0] <= r <= params['fxfy_ratio_range'][1]):
        bad.append(f'fx_fy_ratio_out_of_range {r:.3f}')
    d = np.asarray(D, float).ravel()
    if abs(d[0]) > params['max_abs_k1'] or abs(d[1]) > params['max_abs_k2'] or abs(d[4]) > params['max_abs_k3'] or \
            abs(d[2]) > params['max_abs_p'] or abs(d[3]) > params['max_abs_p']:
        bad.append('distortion_coefficient_out_of_range')
    if not radial_monotonic(d, float(fx), size):
        bad.append('radial_distortion_not_monotonic_in_image')
    if std is not None:
        s = np.asarray(std, float).ravel()
        if not np.all(np.isfinite(s[:4])) or fx <= 0 or s[0] / fx > params['max_fx_rel_std']:
            bad.append('focal_length_poorly_determined (std too large)')
    return bad


def reproj_errors(obj, img, K, D, rvec, tvec) -> np.ndarray:
    proj, _ = cv2.projectPoints(obj.astype(np.float64), rvec, tvec, K, D)
    return np.linalg.norm(proj.reshape(-1, 2) - img.reshape(-1, 2), axis=1)


def holdout_errors(obj, img, K, D) -> np.ndarray:
    """Pose of a held-out frame is solved with K/D FIXED (only its own 6 DOF are free); the error is the PnP residual."""
    ok, rv, tv = cv2.solvePnP(obj.astype(np.float64), img.reshape(-1, 1, 2), K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return np.array([np.nan])
    rv, tv = cv2.solvePnPRefineLM(obj.astype(np.float64), img.reshape(-1, 1, 2), K, D, rv, tv)
    return reproj_errors(obj, img, K, D, rv, tv)


def empty_result(reasons, params, counts=None) -> dict:
    return {'status': 'rejected', 'intrinsics_usable': False, 'reasons': list(reasons), 'K': None, 'D': None, 'K_D_formal': False,
            'rejected_candidate': None, 'fit': stats([]), 'holdout': stats([]), 'valid_frame_count': 0,
            'counts': counts or {}, 'gates': {'pixel_median_max_px': params['pixel_median_max_px'],
                                              'pixel_p95_max_px': params['pixel_p95_max_px'], 'fit_passed': None, 'holdout_passed': None},
            'pose_conditions': None}


def calibrate_from_detections(dets: list, size, board: dict, params: dict, square_m: float) -> dict:
    """dets: [{'frame_index', 'corners' (N,2)|None, 'sharpness'|None}]. Returns the calibration result with per-frame rows."""
    p = {**DEFAULTS, **params}
    obj = board_object_points(board, square_m)
    n_corners = obj.shape[0]
    rows, cands = [], []
    for d in dets:
        c = d.get('corners')
        if c is not None:
            c = np.asarray(c, float)
            if c.shape != (n_corners, 2):
                c = None if np.all(np.isfinite(c)) else c
        reason = classify_detection(c, size, d.get('sharpness'), p)
        if c is not None and c.shape != (n_corners, 2):
            reason = 'no_chessboard'
        row = {'frame_index': d['frame_index'], 'status': 'rejected' if reason else 'candidate', 'reason': reason, 'role': None,
               'time_s': d.get('time_s'), 'sharpness': d.get('sharpness')}
        rows.append(row)
        if not reason:
            cands.append({'row': row, 'frame_index': d['frame_index'], 'corners': c, 'desc': pose_descriptor(c, board, size), 'reason': None})
    kept = select_poses(cands, p)
    for c in cands:
        c['row']['reason'] = c['reason']
        c['row']['status'] = 'accepted' if c in kept else 'rejected'
        c['row']['role'] = c.get('role')
        c['row']['selection_rank'] = c.get('selection_rank')
        c['row']['desc'] = [round(float(v), 4) for v in c['desc']]
    counts = {'frames_total': len(dets), 'frames_candidate': len(cands), 'poses_accepted': len(kept),
              'rejected_by_reason': {r: sum(1 for x in rows if x['reason'] == r) for r in REJECT_REASONS}}
    fit = [c for c in kept if c['role'] == 'fit']
    hold = [c for c in kept if c['role'] == 'holdout']
    pool = getattr(select_poses, 'pool', [])
    counts.update({'fit_poses': len(fit), 'holdout_poses': len(hold), 'candidates_after_dedup': len(pool),
                   'first_candidate_frame': cands[0]['frame_index'] if cands else None, 'last_candidate_frame': cands[-1]['frame_index'] if cands else None,
                   'first_selected_frame': kept[0]['frame_index'] if kept else None, 'last_selected_frame': kept[-1]['frame_index'] if kept else None})
    reasons = []
    if not dets:
        reasons.append('no_frames')
    if len(kept) < p['min_poses']:
        reasons.append(f'insufficient_distinct_poses {len(kept)} < {p["min_poses"]}')
    if len(hold) < p['min_holdout']:
        reasons.append(f'insufficient_holdout_poses {len(hold)} < {p["min_holdout"]}')
    cond = pose_conditions(fit, size, p)
    if cond:
        ext, tilted = cond['corner_extent_frac'], cond['tilted_poses']
        if min(ext) < p['min_coverage_frac']:
            reasons.append(f'insufficient_view_coverage extent={ext[0]:.2f},{ext[1]:.2f} < {p["min_coverage_frac"]}')
        if tilted < p['min_tilted_poses']:
            reasons.append(f'insufficient_tilt_diversity {tilted} < {p["min_tilted_poses"]}')
    out = empty_result(reasons, p, counts)
    out['frames'] = rows
    out['pose_conditions'] = cond
    out['selection_comparison'] = selection_comparison(pool, kept, size, p) if pool else None
    out['model'] = {'type': 'pinhole + OpenCV radial/tangential', 'free_parameters': 'fx,fy,cx,cy,k1,k2,p1,p2,k3 (principal point NOT fixed, '
                    'no focal candidate list, no restricted model)', 'flags': 0, 'square_m_used_for_translation': square_m}
    if reasons:
        # not formal; still try a clearly labelled diagnostic solve so the pixel evidence of the whole video is visible
        if len(fit) >= 6 and len(hold) >= 1:
            sol = solve_candidate(fit, hold, obj, size, p, 'diagnostic_rms_px')
            sol['formal'] = False
            sol['why_not_formal'] = list(reasons)
            out['diagnostic_candidate'] = sol
        else:
            out['diagnostic_candidate'] = {'K': None, 'D': None, 'formal': False, 'fit': stats([]), 'holdout': stats([]),
                                           'note': f'no solve attempted: fit={len(fit)} holdout={len(hold)} poses (need fit>=6, holdout>=1)'}
        return out
    sol = solve_candidate(fit, hold, obj, size, p, 'rms_px')
    out['solver_rms_px'] = sol.get('solver_rms_px')
    if sol.get('error'):
        out['reasons'] = [sol['error']]
        return out
    if 'non_finite_solution' in sol['bad']:
        out['reasons'] = sol['bad']
        return out
    bad = sol['bad']
    out['fit'], out['holdout'] = sol['fit'], sol['holdout']
    out['valid_frame_count'] = len(kept)
    out['gates'].update({'fit_passed': sol['fit_passed'], 'holdout_passed': sol['holdout_passed']})
    if not sol['fit_passed']:
        bad.append('fit_pixel_gate_failed')
    if not sol['holdout_passed']:
        bad.append('holdout_pixel_gate_failed')
    cand = {'K': sol['K'], 'D': sol['D'], 'formal': False, 'std_intrinsics': sol['std_intrinsics']}
    if bad:
        out['reasons'] = bad
        out['rejected_candidate'] = cand
        return out
    out.update({'status': 'usable', 'intrinsics_usable': True, 'reasons': [], 'K': sol['K'], 'D': sol['D'],
                'K_D_formal': True, 'rejected_candidate': None, 'std_intrinsics': cand['std_intrinsics']})
    return out


def solve_candidate(fit: list, hold: list, obj, size, p: dict, rms_key: str) -> dict:
    """calibrateCamera on the fit poses (all 9 parameters free), then fit errors and hold-out PnP errors with K/D fixed. Never formal by
    itself: the caller decides. Writes the per-pose rms into each frame row under rms_key."""
    try:
        rms, K, D, rv, tv, std_i, _, _ = cv2.calibrateCameraExtended(
            [obj] * len(fit), [c['corners'].astype(np.float32).reshape(-1, 1, 2) for c in fit], tuple(size), None, None, flags=0)
    except cv2.error as e:
        return {'error': f'calibration_failed: {str(e).splitlines()[-1][:160]}', 'K': None, 'D': None, 'fit': stats([]), 'holdout': stats([]),
                'bad': ['calibration_failed']}
    bad = check_solution(K, D, std_i, size, p)
    out = {'solver_rms_px': float(rms) if math.isfinite(rms) else None, 'bad': bad}
    if 'non_finite_solution' in bad:
        out.update({'K': None, 'D': None, 'fit': stats([]), 'holdout': stats([])})
        return out
    fe = [reproj_errors(obj, c['corners'], K, D, rv[i], tv[i]) for i, c in enumerate(fit)]
    he = [holdout_errors(obj, c['corners'], K, D) for c in hold]
    for c, e in zip(fit + hold, fe + he):
        c['row'][rms_key] = float(np.sqrt(np.mean(e ** 2)))
    out['fit'], out['holdout'] = stats(np.concatenate(fe)), stats(np.concatenate(he))

    def gate(s):
        return s['median_px'] is not None and s['median_px'] <= p['pixel_median_max_px'] and s['p95_px'] <= p['pixel_p95_max_px']
    out.update({'fit_passed': bool(gate(out['fit'])), 'holdout_passed': bool(gate(out['holdout'])), 'K': K.tolist(),
                'D': np.asarray(D).ravel().tolist(), 'std_intrinsics': None if std_i is None else np.asarray(std_i).ravel()[:9].tolist()})
    return out


# ---------- video ----------
def scan_video(path: Path, board: dict, params: dict, overlay_dir: Path | None):
    """Returns (size, dets, overlays_written, meta). Reads the WHOLE video to the end (stored orientation, auto-rotate off); every
    scan_stride-th frame is evaluated. max_scan_frames bounds the number of evaluated frames; if it stops the scan before the end,
    meta['scan_truncated'] is True (the caller rejects)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None, [], 0, {}
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    except Exception:
        pass
    declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dets, size, idx, written, truncated = [], None, 0, 0, False
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % params['scan_stride'] == 0:
            if len(dets) >= params['max_scan_frames']:
                truncated = True
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC)
            size = (fr.shape[1], fr.shape[0])
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            c = detect_corners(gray, board)
            sharp = sharpness_ratio(gray, c) if c is not None and np.all(np.isfinite(c)) else None
            dets.append({'frame_index': idx, 'corners': c, 'sharpness': sharp, 'time_s': round(t / 1000.0, 3) if t is not None and t >= 0 else None})
            if c is not None and overlay_dir is not None and written < params['max_overlays']:
                ov = fr.copy()
                cv2.drawChessboardCorners(ov, tuple(board['inner_corners']), c.astype(np.float32).reshape(-1, 1, 2), True)
                overlay_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(overlay_dir / f'frame_{idx:06d}.jpg'), ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
                written += 1
        idx += 1
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    meta = {'frames_declared': declared, 'frames_read': idx, 'fps_reported': fps, 'duration_s_from_frames': round(idx / fps, 3) if fps > 0 else None,
            'scan_stride': params['scan_stride'], 'max_scan_frames': params['max_scan_frames'], 'frames_evaluated': len(dets),
            'first_evaluated': {'frame': dets[0]['frame_index'], 'time_s': dets[0]['time_s']} if dets else None,
            'last_evaluated': {'frame': dets[-1]['frame_index'], 'time_s': dets[-1]['time_s']} if dets else None,
            'scan_truncated': truncated, 'reached_end_of_video': not truncated}
    return size, dets, written, meta


SENTINEL_PREFIX = 'UNKNOWN'
ALLOWED_SCOPES = {'recorded_scene'}      # the binding covers the recorded scene videos only; never a future / live stream


def is_sentinel_binding(cam: dict, stream: dict) -> bool:
    return any(str(v).upper().startswith(SENTINEL_PREFIX) for v in (cam.get('camera_mode'), cam.get('mount_id'), stream.get('camera_mode')))


def demote_sentinel(res: dict) -> None:
    """A placeholder binding (UNKNOWN_*) lets the pixel diagnostics run but can never produce a formal K/D (AIO-271)."""
    res['binding_is_sentinel'] = True
    if res.get('K') is not None:
        res['diagnostic_candidate'] = {'K': res['K'], 'D': res['D'], 'formal': False, 'std_intrinsics': res.get('std_intrinsics'),
                                       'fit': res['fit'], 'holdout': res['holdout'],
                                       'why_not_formal': ['diagnostic_sentinel_binding: camera_mode/mount_id/stream_reference are placeholders']}
        res.update({'status': 'diagnostic_only', 'intrinsics_usable': False, 'K': None, 'D': None, 'K_D_formal': False,
                    'reasons': ['diagnostic_sentinel_binding: pixel gates passed but camera_mode/mount_id/stream_reference are unverified placeholders; not formal']})
    else:
        res.setdefault('reasons', []).append('diagnostic_sentinel_binding: placeholders in binding; not formal')


def process_camera(cid: str, cam: dict, cfg: dict, params: dict, outdir: Path) -> dict:
    """One camera from a config entry. Missing / inconsistent inputs give a complete rejection (K/D null, errors null, count 0)."""
    board = cfg['board']
    stream = cam.get('stream_reference') or {}
    sq = board.get('measured_square_m') or board['design_square_m']
    missing = [k for k in ('video', 'sha256', 'camera_mode', 'mount_id', 'expected_resolution', 'device', 'identity_source') if not cam.get(k)]
    for k in ('camera_mode', 'resolution'):
        if not stream.get(k):
            missing.append(f'stream_reference.{k}')
    scope = stream.get('scope')                                   # AIO-273: optional explicit scope of the binding (recorded scene only)
    scene = cam.get('scene_video')
    if scope is not None:
        for k in ('source', 'declaration_source'):
            if not stream.get(k):
                missing.append(f'stream_reference.{k}')
        if not cam.get('mount_id_role'):
            missing.append('mount_id_role')
        if not scene or not scene.get('video') or not scene.get('sha256'):
            missing.append('scene_video')
    binding = {'camera': cid, 'device': cam.get('device'), 'identity_source': cam.get('identity_source'), 'camera_mode': cam.get('camera_mode'),
               'mount_id': cam.get('mount_id'), 'expected_resolution': cam.get('expected_resolution'), 'stream_reference': stream,
               'video': cam.get('video'), 'declared_sha256': cam.get('sha256'), 'video_sha256': None, 'stored_resolution': None,
               'stream_scope': scope, 'future_stream_verified': False, 'mount_id_role': cam.get('mount_id_role'),
               'scene_video': dict(scene, video_sha256=None) if scene else None}
    scale = {'design_square_m': board['design_square_m'], 'measured_square_m': board.get('measured_square_m'),
             'measurement_source': board.get('measurement_source'), 'printed_square_verified': bool(board.get('measured_square_m')),
             'note': 'translation scale of the board is NOT claimed verified' if not board.get('measured_square_m')
             else 'measured value used for board scale; independent of the design value'}
    res = None
    if missing:
        res = empty_result([f'missing_input: {m}' for m in missing], params, {'frames_total': 0})
        res['status'] = 'missing_input'
    else:
        vpath = (ROOT / cam['video']).resolve()
        if not vpath.is_file():
            res = empty_result([f'video_missing: {cam["video"]}'], params, {'frames_total': 0})
            res['status'] = 'missing_input'
        else:
            sha = sha256_file(vpath)
            binding['video_sha256'] = sha
            pre = []
            if scope is not None and scope not in ALLOWED_SCOPES:
                pre.append(f'unsupported_stream_scope {scope!r}: only {sorted(ALLOWED_SCOPES)} can be expressed (future streams are not verified)')
            if scope is not None and scene and scene.get('video') and scene.get('sha256'):
                spath = (ROOT / scene['video']).resolve()
                if not spath.is_file():
                    pre.append(f'scene_video_missing: {scene["video"]}')
                else:
                    ssha = sha256_file(spath)
                    binding['scene_video']['video_sha256'] = ssha
                    if ssha != scene['sha256'].lower():
                        pre.append('scene_video_sha256_mismatch (declared scene source differs from the file)')
            if sha != cam['sha256'].lower():
                pre.append('sha256_mismatch (declared source differs from the file)')
            if cam['camera_mode'] != stream['camera_mode']:
                pre.append(f'camera_mode_mismatch calibration={cam["camera_mode"]} stream={stream["camera_mode"]}')
            if list(cam['expected_resolution']) != list(stream['resolution']):
                pre.append(f'resolution_mismatch expected={cam["expected_resolution"]} stream={stream["resolution"]}')
            if pre:
                res = empty_result(pre, params, {'frames_total': 0})
            else:
                size, dets, nov, scan_meta = scan_video(vpath, board, params, outdir / 'overlays' / cid)
                binding['stored_resolution'] = list(size) if size else None
                if scan_meta.get('scan_truncated'):
                    res = empty_result([f'scan_truncated_before_end max_scan_frames={params["max_scan_frames"]} stride={params["scan_stride"]}'], params,
                                       {'frames_total': len(dets)})
                elif size is None:
                    res = empty_result(['video_unreadable_or_no_frames'], params, {'frames_total': 0})
                elif list(size) != list(cam['expected_resolution']):
                    res = empty_result([f'resolution_mismatch stored={list(size)} expected={cam["expected_resolution"]}'], params,
                                       {'frames_total': len(dets)})
                else:
                    res = calibrate_from_detections(dets, size, board, params, sq)
                    res['counts']['overlays_written'] = nov
                    if is_sentinel_binding(cam, stream):
                        demote_sentinel(res)
                res['scan'] = scan_meta
    res.setdefault('frames', [])
    res.update({'camera': cid, 'binding': binding, 'board_scale': scale,
                'claims': {'metric_5cm_validated': False, 'translation_scale_verified': False, 'world_transform_enabled': False,
                           'future_stream_verified': False}})
    return res


# ---------- synthetic validation ----------
SYN_SIZE = (960, 540)
SYN_K = np.array([[820.0, 0, 478.0], [0, 815.0, 272.0], [0, 0, 1]])
SYN_D = np.array([-0.12, 0.05, 0.001, -0.0008, -0.01])
SYN_BOARD = {'inner_corners': [9, 6]}
SYN_SQ = 0.025
# Tolerances, restored (AIO-266 correction) to the values written before the first run. cx/cy (c_px) and field_px are SEPARATE acceptance
# lines: c_px bounds the principal-point error, field_px bounds the worst displacement over the full-image grid; both must hold.
# A case that exceeds a bound is reported passed=false; bounds are never relaxed to make a case pass (history: docs section 6).
TOL_EXACT = {'fx_fy_rel': 1e-3, 'c_px': 0.2, 'D_abs': 5e-3, 'map_px': 0.05}      # noise-free exact projections: only solver error remains
TOL_NOISE = {'fx_fy_rel': 0.01, 'c_px': 3.0, 'map_px': 0.5}                      # sigma=0.15 px corner noise, 24 poses
TOL_IMAGE = {'fx_fy_rel': 0.02, 'c_px': 5.0, 'map_px': 1.0}                      # rendered images + real detector + MJPG video
NOISE_SIGMA = 0.15


def look_at(centre, target, roll=0.0):
    centre, target = np.asarray(centre, float), np.asarray(target, float)
    fwd = target - centre
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    c, s = math.cos(roll), math.sin(roll)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    R = Rz @ R
    return R, -R @ centre


def gen_poses(n, seed=7, K=SYN_K, D=SYN_D, size=SYN_SIZE, board=SYN_BOARD, sq=SYN_SQ, margin=40, tilt_deg=(0, 38), uv=(0.15, 0.85), zr=(0.45, 1.1)):
    """n board poses (rvec, tvec) with distinct positions / distances / tilts / in-plane angles, all 54 corners inside the image."""
    rng = np.random.default_rng(seed)
    obj = board_object_points(board, sq).astype(np.float64)
    cen = obj.mean(0)
    poses, tries = [], 0
    while len(poses) < n:
        tries += 1
        if tries > 20000:
            raise ValueError('gen_poses: constraints cannot be satisfied')
        z = rng.uniform(*zr)
        u, v = rng.uniform(*uv) * size[0], rng.uniform(*uv) * size[1]
        x, y = (u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z
        ax, ay = np.deg2rad(rng.uniform(*tilt_deg, 2) * rng.choice([-1, 1], 2))
        az = np.deg2rad(rng.uniform(-25, 25))
        R = cv2.Rodrigues(np.array([ax, 0, 0.0]))[0] @ cv2.Rodrigues(np.array([0, ay, 0.0]))[0] @ cv2.Rodrigues(np.array([0, 0, az]))[0]
        t = np.array([x, y, z]) - R @ cen
        rv = cv2.Rodrigues(R)[0]
        pts, _ = cv2.projectPoints(obj, rv, t, K, D)
        pts = pts.reshape(-1, 2)
        if np.all(pts[:, 0] > margin) and np.all(pts[:, 0] < size[0] - margin) and np.all(pts[:, 1] > margin) and np.all(pts[:, 1] < size[1] - margin) \
                and np.all((R @ obj.T).T[:, 2] + t[2] > 0.2):
            poses.append((rv, t))
    return poses


def synthetic_detections(poses, noise=0.0, seed=1, K=SYN_K, D=SYN_D, board=SYN_BOARD, sq=SYN_SQ):
    rng = np.random.default_rng(seed)
    obj = board_object_points(board, sq).astype(np.float64)
    dets = []
    for i, (rv, t) in enumerate(poses):
        pts, _ = cv2.projectPoints(obj, rv, t, K, D)
        pts = pts.reshape(-1, 2) + (rng.normal(0, noise, (obj.shape[0], 2)) if noise else 0)
        dets.append({'frame_index': i, 'corners': pts, 'sharpness': 1.0})
    return dets


def render_pattern(board, ppx=24, margin_sq=1):
    cols, rows = board['inner_corners']
    sx, sy = cols + 1, rows + 1
    img = np.full(((sy + 2 * margin_sq) * ppx, (sx + 2 * margin_sq) * ppx), 255, np.uint8)
    for j in range(sy):
        for i in range(sx):
            if (i + j) % 2 == 0:
                y0, x0 = (j + margin_sq) * ppx, (i + margin_sq) * ppx
                img[y0:y0 + ppx, x0:x0 + ppx] = 0
    return img


def distortion_maps(K=SYN_K, D=SYN_D, size=SYN_SIZE):
    u, v = np.meshgrid(np.arange(size[0], dtype=np.float64), np.arange(size[1], dtype=np.float64))
    pts = np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2)
    und = cv2.undistortPointsIter(pts, K, D, None, K, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-12)).reshape(size[1], size[0], 2)
    return und[..., 0].astype(np.float32), und[..., 1].astype(np.float32)


def render_frame(rv, t, maps, pattern, K=SYN_K, size=SYN_SIZE, sq=SYN_SQ, ppx=24, margin_sq=1):
    R = cv2.Rodrigues(rv)[0]
    s = ppx / sq
    A = np.array([[1 / s, 0, 0.5 / s - (margin_sq + 1) * sq], [0, 1 / s, 0.5 / s - (margin_sq + 1) * sq], [0, 0, 1]])
    H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ A
    ideal = cv2.warpPerspective(pattern, H, size, flags=cv2.INTER_LINEAR, borderValue=128)
    return cv2.remap(ideal, maps[0], maps[1], cv2.INTER_LINEAR, borderValue=128)


def observed_hull_points(poses, K=SYN_K, D=SYN_D, board=SYN_BOARD, sq=SYN_SQ):
    obj = board_object_points(board, sq).astype(np.float64)
    return np.concatenate([cv2.projectPoints(obj, rv, t, K, D)[0].reshape(-1, 2) for rv, t in poses]).astype(np.float32)


FIELD_GRID = {'nx': 9, 'ny': 7, 'lo': 0.05, 'hi': 0.95}   # full-image scoring grid (original definition): 63 points, 5 %..95 % of width/height


def field_error(K_est, D_est, region_pts=None, K=SYN_K, D=SYN_D, size=SYN_SIZE) -> float:
    """Max distance between where the estimated and the true model place the same viewing ray. region_pts=None (gating): the full-image
    9x7 grid at 5 %..95 % of width/height. region_pts given (information only, never gates): 40x40 grid inside the convex hull of the
    observed corners."""
    if region_pts is None:
        gx, gy = np.meshgrid(np.linspace(FIELD_GRID['lo'], FIELD_GRID['hi'], FIELD_GRID['nx']) * size[0],
                             np.linspace(FIELD_GRID['lo'], FIELD_GRID['hi'], FIELD_GRID['ny']) * size[1])
        g = np.stack([gx.ravel(), gy.ravel()], 1)
    else:
        hull = cv2.convexHull(region_pts)
        gx, gy = np.meshgrid(np.linspace(0, size[0] - 1, 40), np.linspace(0, size[1] - 1, 40))
        g = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
        g = g[[cv2.pointPolygonTest(hull, (float(x), float(y)), False) >= 0 for x, y in g]]
        if len(g) < 50:
            return float('inf')
    pts = g.reshape(-1, 1, 2).astype(np.float64)
    ideal = cv2.undistortPoints(pts, K, D)
    re, _ = cv2.projectPoints(np.concatenate([ideal.reshape(-1, 2), np.ones((len(pts), 1))], 1), np.zeros(3), np.zeros(3),
                              np.asarray(K_est, float), np.asarray(D_est, float))
    return float(np.max(np.linalg.norm(re.reshape(-1, 2) - pts.reshape(-1, 2), axis=1)))


def recovery_check(res, tol, region_pts=None, exact=False) -> dict:
    """ok is False when ANY bound is exceeded; 'exceeded' lists each with value and bound. region_pts only feeds the informational
    field_px_in_observed_hull (non-gating)."""
    if not res.get('K'):
        return {'ok': False, 'detail': {'reasons': res.get('reasons')}, 'exceeded': ['no_formal_K']}
    K, D = np.array(res['K']), np.array(res['D'])
    d = {'fx_rel': abs(K[0, 0] - SYN_K[0, 0]) / SYN_K[0, 0], 'fy_rel': abs(K[1, 1] - SYN_K[1, 1]) / SYN_K[1, 1],
         'cx_px': abs(K[0, 2] - SYN_K[0, 2]), 'cy_px': abs(K[1, 2] - SYN_K[1, 2]), 'field_px': field_error(K, D)}
    if region_pts is not None:
        d['field_px_in_observed_hull_info_only'] = field_error(K, D, region_pts)
    if exact:
        d['D_abs'] = float(np.max(np.abs(D - SYN_D)))
    bounds = [('fx_rel', 'fx_fy_rel'), ('fy_rel', 'fx_fy_rel'), ('cx_px', 'c_px'), ('cy_px', 'c_px'), ('field_px', 'map_px')] + \
        ([('D_abs', 'D_abs')] if exact else [])
    exceeded = [f'{k}={d[k]:.6g} > {tol[t]}' for k, t in bounds if not d[k] <= tol[t]]
    return {'ok': not exceeded, 'detail': d, 'tolerance': tol, 'exceeded': exceeded,
            'field_grid': FIELD_GRID}


def write_video(path: Path, frames, fps=10):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), fps, (frames[0].shape[1], frames[0].shape[0]), False)
    for f in frames:
        vw.write(f)
    vw.release()


def run_synthetic_suite(outdir: Path) -> dict:
    """All synthetic cases. Expected-accept cases must pass AND recover the truth within tolerance; reject cases must be rejected with
    the expected reason. Nothing here touches real-camera fields."""
    p = dict(DEFAULTS)
    cases = []

    def add(name, expect, res, extra=None, recov=None):
        reasons = ' | '.join(res.get('reasons', []))
        if expect == 'accept':
            ok = res.get('intrinsics_usable') is True and (recov is None or recov['ok'])
        else:
            ok = res.get('intrinsics_usable') is False and res.get('K') is None and res.get('fit', {}).get('median_px') is None \
                and expect in reasons
        cases.append({'name': name, 'expected': expect, 'passed': bool(ok), 'status': res.get('status'), 'reasons': res.get('reasons'),
                      'fit': res.get('fit'), 'holdout': res.get('holdout'), 'counts': res.get('counts'), 'recovery': recov,
                      'failure_reason': None if ok else ((recov or {}).get('exceeded') or res.get('reasons') or ['expectation not met']), **(extra or {})})
    poses = gen_poses(24)
    hull = observed_hull_points(poses)
    calib = lambda dets, **kw: calibrate_from_detections(dets, kw.get('size', SYN_SIZE), SYN_BOARD, p, SYN_SQ)
    r = calib(synthetic_detections(poses))
    add('recover_exact', 'accept', r, recov=recovery_check(r, TOL_EXACT, hull, exact=True))
    r = calib(synthetic_detections(poses, noise=NOISE_SIGMA))
    add('recover_noise', 'accept', r, recov=recovery_check(r, TOL_NOISE, hull))
    add('empty_data', 'no_frames', calib([]))
    d = synthetic_detections(poses[:1])
    add('single_pose_repeated', 'insufficient_distinct_poses', calib([{**d[0], 'frame_index': i} for i in range(30)]))
    jit = synthetic_detections(poses[:1], noise=0.05, seed=3)
    add('near_duplicate_frames', 'insufficient_distinct_poses', calib([{**jit[0], 'corners': jit[0]['corners'] + 0.03 * i, 'frame_index': i} for i in range(30)]))
    flat = gen_poses(24, seed=11, tilt_deg=(0, 1.0))
    add('degenerate_fronto_parallel', 'insufficient_tilt_diversity', calib(synthetic_detections(flat)))
    small = gen_poses(24, seed=5, uv=(0.4, 0.6), zr=(0.8, 1.1))
    add('insufficient_view_coverage', 'insufficient_view_coverage', calib(synthetic_detections(small)))
    nf = synthetic_detections(poses)
    for dd in nf[:10]:
        dd['corners'] = dd['corners'].copy()
        dd['corners'][5, 0] = np.nan
    add('non_finite_corners', 'insufficient_distinct_poses', calib(nf))
    add('blurry_detections', 'insufficient_distinct_poses', calib([{**dd, 'sharpness': 0.001} for dd in synthetic_detections(poses)]))
    bad_obj = synthetic_detections(poses)
    for dd in bad_obj:
        dd['corners'] = dd['corners'][:50]
    add('wrong_corner_count', 'insufficient_distinct_poses', calib(bad_obj))
    # corrupted detections (random corner permutation noise 30 px) must fail the pixel gates rather than pass
    rng = np.random.default_rng(2)
    corrupt = synthetic_detections(poses, noise=0.0)
    for dd in corrupt:
        dd['corners'] = dd['corners'] + rng.normal(0, 12.0, dd['corners'].shape)
    r = calib(corrupt)
    cases.append({'name': 'corrupted_corners_fail_pixel_gate', 'expected': 'reject', 'passed': bool(r['intrinsics_usable'] is False and r['K'] is None),
                  'status': r['status'], 'reasons': r['reasons'], 'fit': r['fit'], 'holdout': r['holdout'],
                  'rejected_candidate_kept_but_not_formal': r.get('rejected_candidate') is None or r['rejected_candidate']['formal'] is False})
    # --- image / video path (real detector) ---
    synth_dir = outdir / 'synthetic_media'
    synth_dir.mkdir(parents=True, exist_ok=True)
    pattern, maps = render_pattern(SYN_BOARD), distortion_maps()
    ipos = gen_poses(24, seed=21)
    frames = []
    for rv, t in ipos:
        f = render_frame(rv, t, maps, pattern)
        frames += [f] * 4                                                   # held still: 4 identical frames per pose (near duplicates)
    vid = synth_dir / 'synthetic_board.avi'
    write_video(vid, frames)
    vsha = sha256_file(vid)
    cfg = {'board': {**SYN_BOARD, 'design_square_m': SYN_SQ, 'measured_square_m': None}}
    ip = {**p, 'scan_stride': 1}
    stream = {'camera_mode': 'synthetic-mode', 'resolution': list(SYN_SIZE)}
    cam_ok = {'device': 'synthetic', 'identity_source': 'synthetic', 'video': str(vid.relative_to(ROOT)) if vid.is_relative_to(ROOT) else str(vid),
              'sha256': vsha, 'camera_mode': 'synthetic-mode', 'mount_id': 'synthetic-mount', 'expected_resolution': list(SYN_SIZE),
              'stream_reference': stream}
    r = process_camera('synthetic', cam_ok, cfg, ip, synth_dir / 'ok')
    add('integration_video_detector', 'accept', r, extra={'video_sha256': vsha, 'frames_in_video': len(frames)}, recov=recovery_check(r, TOL_IMAGE, observed_hull_points(ipos)))
    add('wrong_sha256', 'sha256_mismatch', process_camera('synthetic', {**cam_ok, 'sha256': '0' * 64}, cfg, ip, synth_dir / 'sha'))
    add('mode_mismatch', 'camera_mode_mismatch', process_camera('synthetic', {**cam_ok, 'camera_mode': 'other-mode'}, cfg, ip, synth_dir / 'mode'))
    add('resolution_mismatch_stream', 'resolution_mismatch', process_camera('synthetic', {**cam_ok, 'expected_resolution': [1280, 720]}, cfg, ip, synth_dir / 'res'))
    add('resolution_mismatch_video', 'resolution_mismatch', process_camera('synthetic', {**cam_ok, 'expected_resolution': [640, 360],
                                                                                         'stream_reference': {**stream, 'resolution': [640, 360]}}, cfg, ip, synth_dir / 'res2'))
    blank = [np.full((SYN_SIZE[1], SYN_SIZE[0]), 128, np.uint8) for _ in range(30)]
    bv = synth_dir / 'blank.avi'
    write_video(bv, blank)
    r = process_camera('synthetic', {**cam_ok, 'video': str(bv.relative_to(ROOT)) if bv.is_relative_to(ROOT) else str(bv), 'sha256': sha256_file(bv)},
                       cfg, ip, synth_dir / 'blank')
    add('no_chessboard_video', 'insufficient_distinct_poses', r)
    blur = [cv2.GaussianBlur(f, (0, 0), 6.0) for f in frames[::4]]
    uv = synth_dir / 'blurred.avi'
    write_video(uv, blur)
    r = process_camera('synthetic', {**cam_ok, 'video': str(uv.relative_to(ROOT)) if uv.is_relative_to(ROOT) else str(uv), 'sha256': sha256_file(uv)},
                       cfg, ip, synth_dir / 'blur')
    add('blurred_video', 'insufficient_distinct_poses', r)
    return {'cases': cases, 'passed': bool(all(c['passed'] for c in cases)), 'n_cases': len(cases),
            'tolerances': {'exact': TOL_EXACT, 'noise': TOL_NOISE, 'image_video': TOL_IMAGE, 'noise_sigma_px': NOISE_SIGMA},
            'truth_K': SYN_K.tolist(), 'truth_D': SYN_D.tolist()}


# ---------- config / run ----------
def load_config(path: Path) -> dict:
    try:
        cfg = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as e:
        raise StageError(f'config unreadable: {e}')
    if cfg.get('schema') != CONFIG_SCHEMA:
        raise StageError(f'config schema must be {CONFIG_SCHEMA}')
    b = cfg.get('board') or {}
    ic = b.get('inner_corners')
    if not (isinstance(ic, list) and len(ic) == 2 and all(isinstance(v, int) and v >= 3 for v in ic)) or ic[0] == ic[1]:
        raise StageError('board.inner_corners must be two different integers >= 3')
    for k in ('design_square_m',):
        v = b.get(k)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0:
            raise StageError(f'board.{k} must be a positive finite number')
    ms = b.get('measured_square_m')
    if ms is not None and (not isinstance(ms, (int, float)) or isinstance(ms, bool) or not math.isfinite(ms) or ms <= 0 or not b.get('measurement_source')):
        raise StageError('board.measured_square_m must be null, or a positive finite number WITH measurement_source')
    cams = cfg.get('cameras')
    if not isinstance(cams, dict) or not cams:
        raise StageError('cameras missing')
    root = cfg.get('input_root')
    if not root:
        raise StageError('input_root missing')
    for cid, cam in cams.items():
        for forbidden in ('K', 'D', 'intrinsics', 'reuse_from', 'camera_matrix'):
            if forbidden in cam:
                raise StageError(f'cameras.{cid}.{forbidden}: a K/D may not be supplied or reused; it is estimated from the video')
        v = cam.get('video')
        if v:
            rp = (ROOT / v).resolve()
            if not rp.is_relative_to((ROOT / root).resolve()):
                raise StageError(f'cameras.{cid}.video must be inside input_root {root} (no old-scene footage as a calibration video)')
        s = cam.get('sha256')
        if s is not None and not re.fullmatch(r'[0-9a-fA-F]{64}', str(s)):
            raise StageError(f'cameras.{cid}.sha256 is not a 64-hex SHA256')
        er = cam.get('expected_resolution')
        if er is not None and not (isinstance(er, list) and len(er) == 2 and all(isinstance(x, int) and x > 0 for x in er)):
            raise StageError(f'cameras.{cid}.expected_resolution must be [w, h]')
    params = {**DEFAULTS, **(cfg.get('params') or {})}
    for k in ('pixel_median_max_px', 'pixel_p95_max_px'):
        if params[k] > DEFAULTS[k]:
            raise StageError(f'params.{k}={params[k]} is looser than the stage13 limit {DEFAULTS[k]}')
    if params['min_poses'] < DEFAULTS['min_poses'] or params['min_holdout'] < DEFAULTS['min_holdout']:
        raise StageError('min_poses >= 15 and min_holdout >= 3 are required')
    cfg['params'] = params
    return cfg


def prepare_output(output_dir: Path) -> Path:
    out = Path(output_dir)
    if out.exists():
        raise StageError(f'output directory exists, nothing overwritten: {out}')
    out.mkdir(parents=True)
    return out


def versions():
    return {'python': platform.python_version(), 'opencv': cv2.__version__, 'numpy': np.__version__}


def build_manifest(out: Path, inputs: dict) -> dict:
    files = {str(p.relative_to(out)): sha256_file(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    return {'schema': SCHEMA, 'inputs_sha256': inputs, 'outputs_sha256': files}


def common_header(mode, cfg_ticket='AIO-266'):
    return {'schema': SCHEMA, 'ticket': cfg_ticket, 'mode': mode, 'head': git_head(), 'versions': versions(),
            'world_transform_enabled': False, 'metric_calibration_passed': False,
            'meaning': 'intrinsics_usable = K/D may feed later estimation (pixel diagnostics only). It is not the 5 cm acceptance.'}


def run_real(config_path: Path, output_dir: Path) -> int:
    cfg = load_config(config_path)
    out = prepare_output(output_dir)
    cams = {cid: process_camera(cid, cam, cfg, cfg['params'], out) for cid, cam in cfg['cameras'].items()}
    usable = {cid: bool(c['intrinsics_usable']) for cid, c in cams.items()}
    res = {**common_header('real', cfg.get('ticket', 'AIO-266')), 'config': str(config_path), 'board': cfg['board'], 'params': cfg['params'],
           'status': {'intrinsics_usable': usable, 'real_material_verified': bool(usable) and all(usable.values()),
                      'synthetic_passed': None, 'metric_calibration_passed': False, 'world_transform_enabled': False},
           'cameras': cams, 'synthetic': None}
    write_json(out / 'result.json', res)
    inputs = {'config': sha256_file(config_path), 'tool': sha256_file(Path(__file__))}
    for cid, c in cams.items():
        if c['binding'].get('video_sha256'):
            inputs[f'video:{cid}'] = c['binding']['video_sha256']
        if (c['binding'].get('scene_video') or {}).get('video_sha256'):
            inputs[f'scene_video:{cid}'] = c['binding']['scene_video']['video_sha256']
    write_json(out / 'manifest.json', build_manifest(out, inputs))
    print(json.dumps({'artifact_complete': True, 'mode': 'real', 'metric_calibration_passed': False, 'world_transform_enabled': False,
                      'intrinsics_usable': usable, 'camera_status': {cid: c['status'] for cid, c in cams.items()}}, ensure_ascii=False))
    return 0


def run_synthetic(output_dir: Path) -> int:
    out = prepare_output(output_dir)
    syn = run_synthetic_suite(out)
    res = {**common_header('synthetic'), 'board': {**SYN_BOARD, 'design_square_m': SYN_SQ},
           'status': {'intrinsics_usable': None, 'real_material_verified': False, 'synthetic_passed': syn['passed'],
                      'metric_calibration_passed': False, 'world_transform_enabled': False},
           'cameras': {}, 'real_fields_note': 'synthetic run: no real camera evaluated; formal K/D / errors of real cameras are not produced here',
           'synthetic': syn}
    write_json(out / 'result.json', res)
    write_json(out / 'manifest.json', build_manifest(out, {'tool': sha256_file(Path(__file__))}))
    print(json.dumps({'artifact_complete': True, 'mode': 'synthetic', 'synthetic_passed': syn['passed'], 'cases': syn['n_cases'],
                      'failed_cases': [c['name'] for c in syn['cases'] if not c['passed']], 'metric_calibration_passed': False,
                      'world_transform_enabled': False}, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--config', type=Path)
    g.add_argument('--synthetic', action='store_true')
    ap.add_argument('--output-dir', required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        return run_synthetic(a.output_dir) if a.synthetic else run_real(a.config, a.output_dir)
    except StageError as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
