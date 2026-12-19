"""Stage 14 slice 2 (AIO-267): AprilTag 36h11 dual-camera extrinsics (T_right_from_left) plus an independent 60 cm floor-tile check.

Offline, bounded, diagnostic only; reuses OpenCV / NumPy / stdlib. It never feeds a world transform: ``world_transform_enabled`` and
``metric_calibration_passed`` are always false, the physical stop stays mock. Real material is checked strictly in the order
intrinsics report -> extrinsics -> tiles; a failed or missing earlier stage stops the later ones (they report ``not_run`` / ``missing_input``
with formal matrices = null, errors = null, count = 0). Synthetic results live in their own section and never fill real fields.

Pose convention: T_A_from_tag maps tag-frame points to camera A (OpenCV camera: x right, y down, z forward; tag frame: origin = tag centre,
x = image-right along the top edge, y = up, z = out of the tag toward the viewer; unit metre).
    T_right_from_left = T_right_from_tag @ inverse(T_left_from_tag)

Exit codes: 0 artifacts complete (NOT a calibration pass; read each stage ``status``); 2 config error or an existing output directory
(nothing is overwritten).
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage14_intrinsics import (jsonable, git_head, prepare_output, sha256_file, stats, versions, write_json, write_video,  # noqa: E402
                                      StageError)

SCHEMA = 'stage14-extrinsics-tiles/1'
CONFIG_SCHEMA = 'stage14-extrinsics-tiles-config/1'
INTRINSICS_SCHEMA = 'stage14-intrinsics/1'
ANNOTATION_SCHEMA = 'stage14-tile-points/1'
CAMS = ('left', 'right')
DEFAULTS = {
    'pixel_median_max_px': 3.0, 'pixel_p95_max_px': 8.0, 'frame_max_corner_px': 8.0,   # diagnostic only, NOT the 5 cm gate
    'min_accepted_frames': 10, 'scan_stride': 3, 'max_scan_frames': 2000,
    'ambiguity_ratio_min': 2.0, 'ambiguity_floor_px': 0.05,                       # second IPPE branch must be >= 2x worse (valid branches only)
    'min_quad_area_px': 400.0, 'min_side_ratio': 0.2,
    'consensus_rot_max_deg': 5.0, 'consensus_trans_frac': 0.05, 'consensus_kept_min_frac': 0.8,
    'max_overlays': 40,
}
TILE_DEFAULTS = {
    'pitch_m': 0.60, 'point_max_error_m': 0.05, 'min_cells_per_axis': 3, 'min_anchors': 3, 'min_holdout': 3, 'min_cross_pairs': 3,
    'spread_min_m': 0.25, 'scale_ratio_range': [0.97, 1.03], 'min_grazing_deg': 8.0,
}
# Synthetic recovery tolerances, fixed in this file and in docs/stage14-extrinsics-tiles.md BEFORE the first run; never relaxed afterwards.
TOL_EXACT = {'rot_deg': 0.05, 'trans_m': 0.001}      # noise-free projected corners: only solver error remains
TOL_IMAGE = {'rot_deg': 1.0, 'trans_m': 0.02}        # rendered 36h11 images + real detector + MJPG video, relative pose T_right_from_left
SYN_SIZE = (960, 540)
SYN_SIDE = 0.50                                      # fixture tag black-border side (NOT an Owner measurement)
SYN_ID = 7
SYN_TILE_ORIGIN = (-1.2, -0.4)
SYN_TILE_ANGLE_DEG = 8.0
SYN_K = {'left': np.array([[820.0, 0, 478.0], [0, 815.0, 272.0], [0, 0, 1]]),
         'right': np.array([[790.0, 0, 484.0], [0, 788.0, 266.0], [0, 0, 1]])}
SYN_D = {'left': np.array([-0.10, 0.04, 0.001, -0.0007, -0.008]), 'right': np.array([-0.08, 0.03, -0.0006, 0.0009, 0.0])}
SYN_CAM_POS = {'left': ((-1.6, -2.4, 1.9), (0.4, 0.6, 0.0)), 'right': ((1.8, -2.2, 1.8), (-0.2, 0.6, 0.0))}


# ---------- geometry helpers ----------
def T_of(R, t):
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, float)
    T[:3, 3] = np.asarray(t, float).ravel()
    return T


def T_inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return T_of(R.T, -R.T @ t)


def rot_angle_deg(R):
    c = (np.trace(R) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def tag_object_points(side):
    h = side / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)   # TL, TR, BR, BL (IPPE_SQUARE order)


def project(obj, R, t, K, D):
    rv, _ = cv2.Rodrigues(np.asarray(R, np.float64))
    p, _ = cv2.projectPoints(np.asarray(obj, np.float64).reshape(-1, 1, 3), rv, np.asarray(t, np.float64).reshape(3, 1), K, D)
    return p.reshape(-1, 2)


def shoelace(c):
    x, y = c[:, 0], c[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def quad_problem(c, params):
    """Return a reason string if the 4 detected corners are unusable, else None."""
    if c is None or np.shape(c) != (4, 2):
        return 'degenerate_quad: need 4 corners'
    if not np.all(np.isfinite(c)):
        return 'non_finite_corners'
    a = shoelace(c)
    if a < 0:
        return 'mirrored_or_corner_order: corners are counter-clockwise (expected TL,TR,BR,BL clockwise in the stored image)'
    sides = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)
    if a < params['min_quad_area_px'] or sides.min() / max(sides.max(), 1e-9) < params['min_side_ratio']:
        return f'degenerate_quad: area={a:.1f}px2 side_ratio={sides.min() / max(sides.max(), 1e-9):.3f}'
    cr = [np.cross(c[(i + 1) % 4] - c[i], c[(i + 2) % 4] - c[(i + 1) % 4]) for i in range(4)]
    if not (all(v > 0 for v in cr)):
        return 'degenerate_quad: not convex / self-intersecting (corner order)'
    return None


def solve_tag_pose(corners, K, D, side, params):
    """One frame: IPPE_SQUARE with the full K/D. Both branches are evaluated; only physically valid branches (in front of the camera,
    tag face toward the camera) count; if two valid branches are not clearly separated the frame is rejected (no silent choice)."""
    row = {'status': 'rejected', 'reason': None}
    prob = quad_problem(corners, params)
    if prob:
        row['reason'] = prob
        return row, None
    obj = tag_object_points(side)
    try:
        n, rvs, tvs, _ = cv2.solvePnPGeneric(obj, np.asarray(corners, np.float64).reshape(4, 1, 2), K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    except cv2.error as e:
        row['reason'] = f'pnp_failed: {str(e).splitlines()[-1][:120]}'
        return row, None
    cand = []
    for rv, tv in zip(rvs[:n], tvs[:n]):
        R, _ = cv2.Rodrigues(rv)
        t = tv.reshape(3)
        if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
            continue
        err = project(obj, R, t, K, D) - corners
        rms = float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))
        front = bool(t[2] > 0)
        facing = bool(R[:, 2] @ (-t) > 0)
        cand.append({'R': R, 't': t, 'rms': rms, 'front': front, 'facing': facing, 'res': np.linalg.norm(err, axis=1)})
    if not cand:
        row['reason'] = 'non_finite_pose'
        return row, None
    valid = sorted([c for c in cand if c['front'] and c['facing']], key=lambda c: c['rms'])
    row['branches'] = [{'rms_px': c['rms'], 'tz_m': float(c['t'][2]), 'in_front': c['front'], 'faces_camera': c['facing']} for c in cand]
    if not valid:
        row['reason'] = 'tag_behind_camera' if not any(c['front'] for c in cand) else 'tag_faces_away_from_camera'
        return row, None
    best = valid[0]
    if len(valid) > 1:
        ratio = valid[1]['rms'] / max(best['rms'], params['ambiguity_floor_px'])
        row['ambiguity_ratio'] = ratio
        if ratio < params['ambiguity_ratio_min']:
            row['reason'] = f'pose_ambiguous: second valid planar branch only {ratio:.2f}x worse (< {params["ambiguity_ratio_min"]})'
            return row, None
    else:
        row['ambiguity_ratio'] = None
    if float(best['res'].max()) > params['frame_max_corner_px']:
        row['reason'] = f'reprojection_outlier: max corner residual {float(best["res"].max()):.2f}px'
        return row, None
    row.update({'status': 'accepted', 'reason': None, 'rms_px': best['rms'], 'tz_m': float(best['t'][2])})
    return row, {'R': best['R'], 't': best['t']}


def chordal_mean(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    d = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1, 1, d]) @ Vt


def estimate_camera(dets, K, D, side, params, solver=None):
    """dets: [{'frame_index', 'corners' (4,2)|None, 'note'}]. Per-frame accept/reject, multi-frame consensus, pixel diagnostics."""
    frames, poses, objs = [], [], []
    for d in dets:
        if d.get('corners') is None:
            row = {'status': 'rejected', 'reason': d.get('note') or 'tag_not_found'}
            pose = None
        else:
            # solver (AIO-274): optional per-detection solver(det, K, D, params) with det['obj'] object points (board path); default unchanged
            row, pose = (solve_tag_pose(np.asarray(d['corners'], float), K, D, side, params) if solver is None else solver(d, K, D, params))
        objs.append(d.get('obj'))
        row['frame_index'] = d['frame_index']
        row['corners'] = None if d.get('corners') is None else np.asarray(d['corners'], float).tolist()
        frames.append(row)
        poses.append(pose)
    acc = [i for i, p in enumerate(poses) if p is not None]
    out = {'status': 'rejected', 'usable': False, 'reasons': [], 'T_cam_from_tag': None, 'consensus': None, 'pixel': stats([]),
           'counts': {'frames_scanned': len(dets), 'frames_accepted': len(acc), 'frames_kept': 0}, 'frames': frames}
    rej_reasons = sorted({f['reason'].split(':')[0].split(' ')[0] for f in frames if f['status'] == 'rejected' and f['reason']})
    if len(acc) < params['min_accepted_frames']:
        out['reasons'] = [f'insufficient_accepted_frames: {len(acc)} < {params["min_accepted_frames"]}'] + [f'frame_reject_kinds: {rej_reasons}'] * bool(rej_reasons)
        return out
    Rs = np.array([poses[i]['R'] for i in acc])
    ts = np.array([poses[i]['t'] for i in acc])
    Rbar, tbar = chordal_mean(Rs), np.median(ts, axis=0)
    rot_lim, tr_lim = params['consensus_rot_max_deg'], params['consensus_trans_frac'] * float(np.linalg.norm(tbar))
    dev = [(rot_angle_deg(R.T @ Rbar), float(np.linalg.norm(t - tbar))) for R, t in zip(Rs, ts)]
    keep = [k for k, (a, b) in enumerate(dev) if a <= rot_lim and b <= tr_lim]
    out['counts']['frames_kept'] = len(keep)
    for k, i in enumerate(acc):
        frames[i]['dev_rot_deg'], frames[i]['dev_trans_m'] = dev[k]
        if k not in keep:
            frames[i].update({'status': 'rejected', 'reason': 'inconsistent_with_consensus'})
    if len(keep) < params['consensus_kept_min_frac'] * len(acc) or len(keep) < params['min_accepted_frames']:
        out['reasons'] = [f'multi_frame_inconsistent: kept {len(keep)}/{len(acc)} within {rot_lim} deg / {tr_lim:.4f} m of the consensus pose']
        return out
    Rbar, tbar = chordal_mean(Rs[keep]), np.median(ts[keep], axis=0)
    obj = tag_object_points(side)
    res = []
    for k in keep:
        i = acc[k]
        res.append(np.linalg.norm(project(obj if objs[i] is None else objs[i], Rbar, tbar, K, D) - np.asarray(frames[i]['corners']), axis=1))
    out['pixel'] = stats(np.concatenate(res))
    out['consensus'] = {'T_cam_from_tag': T_of(Rbar, tbar).tolist(), 'distance_m': float(np.linalg.norm(tbar)),
                        'max_dev_rot_deg': float(max(dev[k][0] for k in keep)), 'max_dev_trans_m': float(max(dev[k][1] for k in keep))}
    p = out['pixel']
    if p['median_px'] is None or p['median_px'] > params['pixel_median_max_px'] or p['p95_px'] > params['pixel_p95_max_px']:
        out['reasons'] = [f'pixel_gate_failed: median={p["median_px"]} p95={p["p95_px"]} (limits {params["pixel_median_max_px"]} / {params["pixel_p95_max_px"]} px)']
        out['rejected_candidate'] = {'T_cam_from_tag': T_of(Rbar, tbar).tolist(), 'formal': False}
        return out
    out.update({'status': 'usable', 'usable': True, 'reasons': [], 'T_cam_from_tag': T_of(Rbar, tbar).tolist()})
    return out


def combine_extrinsics(tl, tr):
    """T_right_from_left = T_right_from_tag @ inverse(T_left_from_tag)."""
    T_rl = np.asarray(tr, float) @ T_inv(np.asarray(tl, float))
    Rm = T_rl[:3, :3]
    if not (np.all(np.isfinite(T_rl)) and np.allclose(Rm @ Rm.T, np.eye(3), atol=1e-6) and abs(np.linalg.det(Rm) - 1) < 1e-6):
        return None
    return {'T_right_from_left': T_rl.tolist(), 'T_left_from_right': T_inv(T_rl).tolist(), 'baseline_m': float(np.linalg.norm(T_rl[:3, 3])),
            'rotation_deg': rot_angle_deg(Rm), 'convention': 'T_right_from_left = T_right_from_tag @ inverse(T_left_from_tag); X_right = T @ X_left; '
            'camera axes OpenCV (x right, y down, z forward); unit metre; tag frame origin=tag centre, x right, y up, z toward viewer'}


def pose_error(T_est, T_true):
    E = np.asarray(T_est) @ T_inv(np.asarray(T_true))
    return rot_angle_deg(E[:3, :3]), float(np.linalg.norm(E[:3, 3]))


# ---------- tiles ----------
def pixel_to_plane(px, K, D, R, t, z_plane, min_grazing_deg):
    """Back-project one distorted pixel through K/D onto the plane z = z_plane of the tag frame. Returns (xy, None) or (None, reason)."""
    n = cv2.undistortPoints(np.asarray(px, np.float64).reshape(1, 1, 2), K, D).reshape(2)
    d = R.T @ np.array([n[0], n[1], 1.0])
    d = d / np.linalg.norm(d)
    C = -R.T @ t
    elev = math.degrees(math.asin(min(1.0, abs(d[2]))))
    if elev < min_grazing_deg:
        return None, f'grazing_ray: {elev:.1f} deg to the floor plane (< {min_grazing_deg})'
    s = (z_plane - C[2]) / d[2]
    if not math.isfinite(s) or s <= 0:
        return None, 'floor_intersection_behind_camera'
    return (C + s * d)[:2], None


def fit_rigid_2d(L, M):
    """Rotation + translation only (no scale, no reflection). Returns R2, t2, unconstrained_scale (diagnostic only), reflection_needed."""
    Lm, Mm = L.mean(0), M.mean(0)
    Lc, Mc = L - Lm, M - Mm
    U, S, Vt = np.linalg.svd(Lc.T @ Mc)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R2 = Vt.T @ np.diag([1.0, d]) @ U.T
    t2 = Mm - R2 @ Lm
    scale = float((S[0] + d * S[1]) / max(float(np.sum(Lc ** 2)), 1e-12))
    return R2, t2, scale, bool(d < 0)


def spread_ok(xy, min_m):
    u = np.unique(np.round(np.asarray(xy, float), 9), axis=0)
    if len(u) < 3:
        return False
    s = np.linalg.svd(u - u.mean(0), compute_uv=False)
    return bool(s[-1] / math.sqrt(len(u)) >= min_m)


def empty_tiles(reasons, status='rejected'):
    return {'status': status, 'passed': False, 'reasons': list(reasons), 'counts': {'anchors': 0, 'holdout': 0, 'cross_pairs': 0},
            'holdout_errors': [], 'cross_errors': [], 'max_holdout_error_m': None, 'max_cross_error_m': None, 'scale_ratio': None, 'fit': None}


def evaluate_tiles(points, poses, intr, sizes, z_plane, T):
    """points: validated annotation rows. poses: cid -> (R, t) = T_cam_from_tag. Floor points (tag frame xy) vs the 0.60 m lattice."""
    pitch = T['pitch_m']
    reasons, meas = [], []
    for pt in points:
        K, D = intr[pt['camera']]
        R, t = poses[pt['camera']]
        xy, why = pixel_to_plane(pt['pixel'], K, D, R, t, z_plane, T['min_grazing_deg'])
        if xy is None:
            reasons.append(f'{pt["id"]}: {why}')
        meas.append({**pt, 'xy': xy})
    if reasons:
        return {**empty_tiles(['backprojection_failed'] + reasons), 'counts': {'anchors': 0, 'holdout': 0, 'cross_pairs': 0}}
    for cid in CAMS:
        gi = {pt['grid'][0] for pt in meas if pt['camera'] == cid}
        gj = {pt['grid'][1] for pt in meas if pt['camera'] == cid}
        if len(gi) < T['min_cells_per_axis'] or len(gj) < T['min_cells_per_axis']:
            reasons.append(f'insufficient_grid_coverage: {cid} sees {len(gi)} x {len(gj)} cells (need >= {T["min_cells_per_axis"]} per axis)')
    anchors = [p for p in meas if p['role'] == 'anchor']
    holds = [p for p in meas if p['role'] == 'holdout']
    ag, hg = {tuple(p['grid']) for p in anchors}, {tuple(p['grid']) for p in holds}
    if ag & hg:
        reasons.append(f'holdout_grid_used_by_anchor: {sorted(ag & hg)} (retained points may not take part in the fit)')
    if len(ag) < T['min_anchors'] or not spread_ok([np.array(g) * pitch for g in ag], T['spread_min_m']):
        reasons.append(f'anchors_insufficient: {len(ag)} distinct grid points, need >= {T["min_anchors"]} dispersed non-collinear')
    if len(hg) < T['min_holdout'] or not spread_ok([np.array(g) * pitch for g in hg], T['spread_min_m']):
        reasons.append(f'holdout_insufficient: {len(hg)} distinct grid points, need >= {T["min_holdout"]} dispersed non-collinear')
    if reasons:
        return {**empty_tiles(reasons), 'counts': {'anchors': len(anchors), 'holdout': len(holds), 'cross_pairs': 0}}
    L = np.array([np.array(p['grid'], float) * pitch for p in anchors])
    M = np.array([p['xy'] for p in anchors])
    R2, t2, scale, refl = fit_rigid_2d(L, M)
    fit = {'rotation_deg': math.degrees(math.atan2(R2[1, 0], R2[0, 0])), 'translation_m': t2.tolist(), 'unconstrained_scale_diagnostic': scale,
           'scale_applied': 1.0, 'reflection_needed': refl, 'anchor_rms_m': float(np.sqrt(np.mean(np.sum((L @ R2.T + t2 - M) ** 2, axis=1))))}
    model = lambda g: R2 @ (np.array(g, float) * pitch) + t2
    hold_err = [{'id': p['id'], 'camera': p['camera'], 'grid': p['grid'], 'error_m': float(np.linalg.norm(p['xy'] - model(p['grid'])))} for p in holds]
    by = {}
    for p in holds:
        by.setdefault((tuple(p['grid']), p['camera']), []).append(p['xy'])
    cross = []
    for g in sorted({k[0] for k in by}):
        if (g, 'left') in by and (g, 'right') in by:
            a, b = np.mean(by[(g, 'left')], axis=0), np.mean(by[(g, 'right')], axis=0)
            cross.append({'grid': list(g), 'error_m': float(np.linalg.norm(a - b))})
    lo, hi = T['scale_ratio_range']
    why = []
    if refl:
        why.append('grid_axes_mirrored: the grid index axes need a reflection to match the floor (use i,j right-handed seen from above)')
    if not (lo <= scale <= hi):
        why.append(f'scale_inconsistent: measured/0.60 m lattice scale {scale:.4f} outside [{lo}, {hi}] (not corrected; tag size / K / D untouched)')
    if len(cross) < T['min_cross_pairs']:
        why.append(f'insufficient_cross_camera_points: {len(cross)} < {T["min_cross_pairs"]}')
    bad = [e for e in hold_err if e['error_m'] > T['point_max_error_m']] + [e for e in cross if e['error_m'] > T['point_max_error_m']]
    if bad:
        why.append(f'point_error_exceeds_{T["point_max_error_m"]}m: {len(bad)} point(s), worst {max(e["error_m"] for e in bad):.4f} m')
    return {'status': 'passed' if not why else 'rejected', 'passed': not why, 'reasons': why,
            'counts': {'anchors': len(anchors), 'holdout': len(holds), 'cross_pairs': len(cross)},
            'holdout_errors': hold_err, 'cross_errors': cross, 'max_holdout_error_m': max(e['error_m'] for e in hold_err),
            'max_cross_error_m': max((e['error_m'] for e in cross), default=None), 'scale_ratio': scale, 'fit': fit,
            'note': 'every retained point and every cross-camera pair must be <= point_max_error_m; no averaging, no rescaling of the tag / K / D'}


def load_annotations(path: Path, sha_declared, cams_media, sizes):
    """Validate the manual tile-point JSON. Returns (points, reasons). cams_media: cid -> set of accepted source SHA256."""
    reasons = []
    try:
        raw = path.read_bytes()
        doc = json.loads(raw)
    except (OSError, json.JSONDecodeError) as e:
        return [], [f'annotation_unreadable: {e}']
    if sha_declared and sha256_file(path) != str(sha_declared).lower():
        reasons.append('annotations_sha256_mismatch')
    if not isinstance(doc, dict) or doc.get('schema') != ANNOTATION_SCHEMA or not isinstance(doc.get('points'), list):
        return [], reasons + [f'annotation_schema: need {ANNOTATION_SCHEMA} with a points list']
    pts, seen = [], set()
    for k, p in enumerate(doc['points']):
        pid = p.get('id') if isinstance(p, dict) else None
        tag = f'point[{k}]({pid})'
        if not isinstance(p, dict) or not isinstance(pid, str) or not pid or pid in seen:
            reasons.append(f'{tag}: id missing or duplicated')
            continue
        seen.add(pid)
        cid, grid, px = p.get('camera'), p.get('grid'), p.get('pixel')
        ok = cid in CAMS and p.get('role') in ('anchor', 'holdout')
        ok = ok and isinstance(grid, list) and len(grid) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in grid)
        ok = ok and isinstance(px, list) and len(px) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in px)
        fi = p.get('frame_index')
        ok = ok and isinstance(fi, int) and not isinstance(fi, bool) and fi >= 0
        if not ok:
            reasons.append(f'{tag}: camera/role/grid(int,int)/pixel(finite)/frame_index(int>=0) invalid')
            continue
        sh = str(p.get('source_sha256') or '').lower()
        if sh not in cams_media.get(cid, set()):
            reasons.append(f'{tag}: source_sha256 does not match the {cid} tag media SHA256')
            continue
        w, h = sizes.get(cid) or (None, None)
        if w and not (0 <= px[0] < w and 0 <= px[1] < h):
            reasons.append(f'{tag}: pixel outside the {w}x{h} image')
            continue
        pts.append({'id': pid, 'camera': cid, 'role': p['role'], 'grid': list(grid), 'pixel': [float(px[0]), float(px[1])], 'frame_index': fi})
    return pts, reasons


# ---------- real-material checks ----------
def _finite_list(x, n):
    try:
        a = np.asarray(x, float)
    except (TypeError, ValueError):
        return None
    return a if a.shape == n and np.all(np.isfinite(a)) else None


def check_intrinsics(cid, cam, context, root):
    """Stage 1 per camera. Only a sourced same-camera real report is accepted (K/D never guessed from size or reused across cameras)."""
    miss = [f'{cid}.{k}' for k in ('intrinsics_report', 'intrinsics_report_sha256', 'device', 'camera_mode', 'expected_resolution') if not cam.get(k)]
    st = cam.get('stream_reference') or {}
    miss += [f'{cid}.stream_reference.{k}' for k in ('camera_mode', 'resolution') if not st.get(k)]
    out = {'camera': cid, 'status': 'missing_input', 'passed': False, 'reasons': [], 'missing': miss, 'K': None, 'D': None, 'report_sha256': None}
    if miss:
        out['reasons'] = [f'missing_input: {m}' for m in miss]
        return out
    path = Path(cam['intrinsics_report'])
    path = path if path.is_absolute() else ROOT / path
    if not path.is_file():
        out['missing'] = [f'{cid}.intrinsics_report file {cam["intrinsics_report"]}']
        out['reasons'] = [f'missing_input: intrinsics report file {cam["intrinsics_report"]}']
        return out
    out['status'] = 'rejected'
    out['report_sha256'] = sha256_file(path)
    why = []
    if out['report_sha256'] != str(cam['intrinsics_report_sha256']).lower():
        why.append('intrinsics_report_sha256_mismatch')
    try:
        rep = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as e:
        out['reasons'] = why + [f'intrinsics_report_unreadable: {e}']
        return out
    c = ((rep.get('cameras') or {}).get(cid) or {}) if isinstance(rep, dict) else {}
    b = c.get('binding') or {}
    if not isinstance(rep, dict) or rep.get('schema') != INTRINSICS_SCHEMA:
        why.append(f'intrinsics_report_schema: need {INTRINSICS_SCHEMA}')
    want_mode = 'real' if context == 'real' else 'synthetic-fixture'
    if rep.get('mode') != want_mode:
        why.append(f'intrinsics_report_not_real_mode: mode={rep.get("mode")!r} (need {want_mode!r})')
    s = rep.get('status') or {}
    if s.get('real_material_verified') is not True:
        why.append('intrinsics_report_not_valid_for_both_cameras: status.real_material_verified is not true')
    if not (c.get('intrinsics_usable') is True and c.get('status') == 'usable' and c.get('K_D_formal') is True):
        why.append(f'intrinsics_not_usable: {cid} status={c.get("status")!r} usable={c.get("intrinsics_usable")!r}')
    if b.get('camera') != cid or b.get('device') != cam['device']:
        why.append(f'intrinsics_camera_mismatch: report device={b.get("device")!r} config device={cam["device"]!r}')
    if not (b.get('camera_mode') == cam['camera_mode'] == st['camera_mode']):
        why.append(f'camera_mode_mismatch: report={b.get("camera_mode")!r} tag-video={cam["camera_mode"]!r} stream={st["camera_mode"]!r}')
    if not (list(b.get('expected_resolution') or []) == list(cam['expected_resolution']) == list(st['resolution'])
            and list(b.get('stored_resolution') or []) == list(cam['expected_resolution'])):
        why.append(f'resolution_mismatch: report={b.get("expected_resolution")}/{b.get("stored_resolution")} '
                   f'tag-video={cam["expected_resolution"]} stream={st["resolution"]}')
    K, D = _finite_list(c.get('K'), (3, 3)), _finite_list(c.get('D'), (5,))
    if K is None or D is None:
        why.append('intrinsics_non_finite_or_missing: K must be finite 3x3 and D finite length 5')
    elif not (K[0, 0] > 0 and K[1, 1] > 0 and K[2, 2] == 1 and K[2, 0] == 0 and K[2, 1] == 0):
        why.append('intrinsics_degenerate: fx, fy must be > 0 and the last K row (0,0,1)')
    out['reasons'] = why
    if not why:
        out.update({'status': 'passed', 'passed': True, 'K': K.tolist(), 'D': D.tolist()})
    return out


def scan_tag_media(cam, cfg, params, outdir, cid, K, D, side, tag_id, enforce_root):
    """Stage 2 input: decode the video / image list and detect 36h11 corners. Returns (size, dets, notes, media_sha, reasons)."""
    reasons, shas = [], set()
    dict_ = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    prm = cv2.aruco.DetectorParameters()
    prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(dict_, prm)
    files = []
    if cam.get('video'):
        files.append(('video', cam['video'], cam.get('sha256')))
    for im in cam.get('images') or []:
        files.append(('image', im.get('path'), im.get('sha256')))
    root = (ROOT / cfg['input_root']).resolve()
    paths = []
    for kind, p, sha in files:
        rp = (Path(p) if Path(p).is_absolute() else ROOT / p).resolve()
        if enforce_root and not rp.is_relative_to(root):
            reasons.append(f'media_outside_input_root: {p}')
        elif not rp.is_file():
            reasons.append(f'missing_input: {kind} file {p}')
        elif not sha or sha256_file(rp) != str(sha).lower():
            reasons.append(f'sha256_mismatch: {p}')
        else:
            shas.add(sha256_file(rp))
            paths.append((kind, rp))
    if reasons or not paths:
        return None, [], reasons or ['missing_input: no video or images'], shas, []
    dets, size, idx, written, overlays = [], None, 0, 0, []
    ovdir = outdir / 'overlays' / cid
    frames = []
    for kind, rp in paths:
        if kind == 'video':
            cap = cv2.VideoCapture(str(rp))
            if not cap.isOpened():
                reasons.append(f'video_unreadable: {rp.name}')
                continue
            try:
                cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            except Exception:
                pass
            n = 0
            while n < params['max_scan_frames'] * params['scan_stride']:
                ok, fr = cap.read()
                if not ok:
                    break
                if n % params['scan_stride'] == 0:
                    frames.append((n, fr))
                n += 1
            cap.release()
        else:
            fr = cv2.imread(str(rp), cv2.IMREAD_COLOR)
            if fr is None:
                reasons.append(f'image_unreadable: {rp.name}')
                continue
            frames.append((len(frames), fr))
    if reasons or not frames:
        return None, [], reasons or ['video_unreadable_or_no_frames'], shas, []
    for idx, fr in frames:
        size = (fr.shape[1], fr.shape[0])
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        cs, ids, _ = det.detectMarkers(gray)
        ids = [] if ids is None else [int(v) for v in ids.ravel()]
        hit = [i for i, v in enumerate(ids) if v == tag_id]
        d = {'frame_index': idx, 'corners': None, 'note': None, 'ids_seen': ids}
        if len(hit) == 1:
            d['corners'] = cs[hit[0]].reshape(4, 2).astype(np.float64)
        elif len(hit) > 1:
            d['note'] = 'duplicate_tag_id'
        else:
            d['note'] = 'tag_not_found' + (f' (other ids {sorted(set(ids))})' if ids else '')
        dets.append(d)
        if written < params['max_overlays'] and d['corners'] is not None:
            ov = fr.copy()
            c = d['corners']
            cv2.polylines(ov, [c.astype(np.int32).reshape(-1, 1, 2)], True, (0, 220, 0), 2)
            for k, p in enumerate(c):
                cv2.putText(ov, str(k), (int(p[0]) + 4, int(p[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
            ovdir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(ovdir / f'frame_{idx:06d}.jpg'), ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
            overlays.append(idx)
            written += 1
    return size, dets, [], shas, overlays


def evaluate(cfg, outdir: Path, context='real', enforce_root=True):
    """Run the ordered chain intrinsics -> extrinsics -> tiles for one config. context 'synthetic' accepts fixture intrinsics reports only."""
    P, T, tag, cams = cfg['params'], cfg['tile_params'], cfg['tag'], cfg['cameras']
    stages = {}
    missing = []
    # ---- stage 1: intrinsics reports ----
    ic = {cid: check_intrinsics(cid, cams[cid], context, ROOT) for cid in CAMS}
    for cid in CAMS:
        missing += ic[cid]['missing']
    s1_ok = all(ic[cid]['passed'] for cid in CAMS)
    s1_missing = any(ic[cid]['status'] == 'missing_input' for cid in CAMS)
    stages['intrinsics_gate'] = {'status': 'passed' if s1_ok else ('missing_input' if s1_missing else 'rejected'), 'passed': s1_ok,
                                 'reasons': [r for cid in CAMS for r in [f'{cid}: {x}' for x in ic[cid]['reasons']]],
                                 'cameras': {cid: {k: v for k, v in ic[cid].items() if k not in ('K', 'D')} for cid in CAMS}}
    # ---- stage 2 prerequisites (declared so the missing list is complete even when stage 1 stops the chain) ----
    pre, pre_miss = [], []
    if tag.get('family') is None:
        pre_miss.append('tag.family')
    elif tag['family'] != '36h11':
        pre.append(f'family_not_36h11: {tag["family"]!r}')
    if tag.get('id') is None:
        pre_miss.append('tag.id (common tag id seen by both cameras)')
    elif not (isinstance(tag['id'], int) and 0 <= tag['id'] < 587):
        pre.append(f'tag_id_invalid: {tag["id"]!r} (36h11 has ids 0..586)')
    if tag.get('black_border_side_m') is None:
        pre_miss.append('tag.black_border_side_m (Owner-measured black border side; design value / guessed 70 mm not accepted)')
    if tag.get('black_border_side_m') is not None and not tag.get('measurement_source'):
        pre_miss.append('tag.measurement_source')
    sid = {cid: cams[cid].get('setup_id') for cid in CAMS}
    if not all(sid.values()):
        pre_miss += [f'{cid}.setup_id' for cid in CAMS if not sid[cid]]
    elif sid['left'] != sid['right']:
        pre.append(f'setup_id_mismatch: left={sid["left"]!r} right={sid["right"]!r} (tag and both cameras must be one fixed setup)')
    for cid in CAMS:
        if not cams[cid].get('mount_id'):
            pre_miss.append(f'{cid}.mount_id')
        if not (cams[cid].get('video') or cams[cid].get('images')):
            pre_miss.append(f'{cid}.video (tag video or frames)')
        elif cams[cid].get('video') and not cams[cid].get('sha256'):
            pre_miss.append(f'{cid}.sha256')
    missing += pre_miss
    if not s1_ok:
        stages['extrinsics'] = {'status': 'not_run', 'usable': False, 'reasons': ['blocked_by_intrinsics_gate (order: intrinsics -> extrinsics -> tiles)'] + pre,
                                'declared_missing': pre_miss}
    elif pre or pre_miss:
        stages['extrinsics'] = {'status': 'missing_input' if pre_miss and not pre else 'rejected', 'usable': False,
                                'reasons': pre + [f'missing_input: {m}' for m in pre_miss], 'declared_missing': pre_miss}
    else:
        stages['extrinsics'] = run_extrinsics(cfg, ic, outdir, enforce_root)
    ex = stages['extrinsics']
    ex.setdefault('T_right_from_left', None)
    ex.setdefault('T_left_from_right', None)
    ex.setdefault('pixel', stats([]))
    ex.setdefault('cameras', {})
    # ---- stage 3 ----
    tl = cfg['tile']
    rel = tl.get('plane_relation') or {}
    t_miss = []
    if not tl.get('annotations'):
        t_miss.append('tile.annotations (manual grid-intersection points JSON)')
    if not tl.get('annotations_sha256'):
        t_miss.append('tile.annotations_sha256')
    if not rel.get('kind'):
        t_miss.append('tile.plane_relation.kind (coplanar | parallel_offset; unknown is rejected)')
    missing += t_miss
    t_rej = []
    z_plane = None
    if rel.get('kind') == 'coplanar':
        z_plane = 0.0
    elif rel.get('kind') == 'parallel_offset':
        z = rel.get('z_floor_in_tag_m')
        if not isinstance(z, (int, float)) or isinstance(z, bool) or not math.isfinite(z) or not rel.get('measurement_source'):
            t_rej.append('plane_relation_unsourced: parallel_offset needs finite z_floor_in_tag_m and measurement_source')
        else:
            z_plane = float(z)
    elif rel.get('kind'):
        t_rej.append(f'plane_relation_unknown: {rel.get("kind")!r}')
    if not ex.get('usable'):
        stages['tiles'] = {**empty_tiles(['blocked_by_extrinsics (order: intrinsics -> extrinsics -> tiles)'] + t_rej, 'not_run'), 'declared_missing': t_miss}
    elif t_miss or t_rej:
        stages['tiles'] = {**empty_tiles(t_rej + [f'missing_input: {m}' for m in t_miss], 'missing_input' if t_miss and not t_rej else 'rejected'),
                           'declared_missing': t_miss}
    else:
        shas = {cid: set(ex['cameras'][cid]['media_sha256']) for cid in CAMS}
        ap = Path(tl['annotations'])
        ap = ap if ap.is_absolute() else ROOT / ap
        if not ap.is_file():
            stages['tiles'] = {**empty_tiles([f'missing_input: annotation file {tl["annotations"]}'], 'missing_input'), 'declared_missing': [tl['annotations']]}
            missing.append(f'annotation file {tl["annotations"]}')
        else:
            pts, why = load_annotations(ap, tl['annotations_sha256'], shas, {cid: ex['cameras'][cid]['size'] for cid in CAMS})
            if why:
                stages['tiles'] = empty_tiles(['annotation_invalid'] + why)
            else:
                poses = {cid: (np.array(ex['cameras'][cid]['T_cam_from_tag'])[:3, :3], np.array(ex['cameras'][cid]['T_cam_from_tag'])[:3, 3]) for cid in CAMS}
                intr = {cid: (np.array(ic[cid]['K']), np.array(ic[cid]['D'])) for cid in CAMS}
                stages['tiles'] = evaluate_tiles(pts, poses, intr, None, z_plane, T)
                stages['tiles']['z_floor_in_tag_m'] = z_plane
    return {'stages': stages, 'missing': missing}


def run_extrinsics(cfg, ic, outdir, enforce_root):
    P, tag, cams = cfg['params'], cfg['tag'], cfg['cameras']
    side = float(tag['black_border_side_m'])
    res = {'status': 'rejected', 'usable': False, 'reasons': [], 'cameras': {}, 'tag': {'family': '36h11', 'id': tag['id'], 'black_border_side_m': side,
           'measurement_source': tag['measurement_source']}}
    ok = True
    for cid in CAMS:
        K, D = np.array(ic[cid]['K']), np.array(ic[cid]['D'])
        size, dets, why, shas, overlays = scan_tag_media(cams[cid], cfg, P, outdir, cid, K, D, side, tag['id'], enforce_root)
        entry = {'camera': cid, 'media_sha256': sorted(shas), 'size': list(size) if size else None, 'overlays_written': len(overlays)}
        if why:
            entry.update({'status': 'rejected', 'usable': False, 'reasons': why, 'frames': [], 'T_cam_from_tag': None})
            miss = [w for w in why if w.startswith('missing_input')]
            res['reasons'] += [f'{cid}: {w}' for w in why]
            ok = False
        elif list(size) != list(cams[cid]['expected_resolution']):
            entry.update({'status': 'rejected', 'usable': False, 'reasons': [f'resolution_mismatch stored={list(size)} expected={cams[cid]["expected_resolution"]}'],
                          'frames': [], 'T_cam_from_tag': None})
            res['reasons'] += [f'{cid}: {r}' for r in entry['reasons']]
            ok = False
        else:
            est = estimate_camera(dets, K, D, side, P)
            for f, d in zip(est['frames'], dets):
                f['ids_seen'] = d['ids_seen']
            entry.update(est)
            if not est['usable']:
                ok = False
                res['reasons'] += [f'{cid}: {r}' for r in est['reasons']]
        res['cameras'][cid] = entry
    if ok:
        comb = combine_extrinsics(res['cameras']['left']['T_cam_from_tag'], res['cameras']['right']['T_cam_from_tag'])
        if comb is None:
            res['reasons'].append('extrinsics_not_a_rigid_transform')
        else:
            allres = [res['cameras'][c]['pixel'] for c in CAMS]
            res.update({'status': 'usable', 'usable': True, 'reasons': [], **comb,
                        'pixel': {'median_px': max(p['median_px'] for p in allres), 'p95_px': max(p['p95_px'] for p in allres),
                                  'note': 'worst camera; pixel diagnostics only, not a 5 cm claim'}})
    return res


# ---------- synthetic fixtures ----------
def look_at_pose(C, target):
    C, target = np.array(C, float), np.array(target, float)
    z = (target - C) / np.linalg.norm(target - C)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.array([x, y, z])
    return R, -R @ C


def syn_poses():
    return {cid: look_at_pose(*SYN_CAM_POS[cid]) for cid in CAMS}


def syn_true_relative():
    p = syn_poses()
    return T_of(*p['right']) @ T_inv(T_of(*p['left']))


def syn_corners(cid, R=None, t=None, side=SYN_SIDE):
    if R is None:
        R, t = syn_poses()[cid]
    return project(tag_object_points(side), R, t, SYN_K[cid], SYN_D[cid])


def syn_lattice_xy(i, j):
    a = math.radians(SYN_TILE_ANGLE_DEG)
    Rm = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return np.array(SYN_TILE_ORIGIN) + Rm @ (np.array([i, j], float) * TILE_DEFAULTS['pitch_m'])


def syn_tile_points(media_sha, noise_px=0.0, seed=3, grids=None, extra_shift=None):
    """Hand-annotation stand-in: project the true 0.60 m lattice points through the true K/D; optional pixel noise. extra_shift: {id: (dx,dy) m}."""
    rng = np.random.default_rng(seed)
    anchors = [(0, 0), (4, 0), (0, 4), (4, 4), (2, 2)]
    holds = [(1, 1), (3, 1), (1, 3), (3, 3), (2, 0), (2, 4), (0, 2), (4, 2)]
    pts = []
    for cid in CAMS:
        R, t = syn_poses()[cid]
        for role, lst in (('anchor', anchors), ('holdout', holds)):
            for (i, j) in (grids or {}).get(role, lst):
                xy = syn_lattice_xy(i, j)
                pid = f'{cid[0]}-{role[0]}{i}{j}'
                if extra_shift and pid in extra_shift:
                    xy = xy + np.array(extra_shift[pid])
                px = project(np.array([[xy[0], xy[1], 0.0]]), R, t, SYN_K[cid], SYN_D[cid])[0] + rng.normal(0, noise_px, 2)
                pts.append({'id': pid, 'camera': cid, 'source_sha256': media_sha[cid], 'frame_index': 0, 'pixel': px.tolist(), 'grid': [i, j], 'role': role})
    return {'schema': ANNOTATION_SCHEMA, 'note': 'SYNTHETIC fixture points (true lattice projected through the fixture K/D)', 'points': pts}


def render_tag_view(cid, side=SYN_SIDE, tag_id=SYN_ID, noise=0.0, seed=0, mod=16):
    """Render the floor (grey) with a 36h11 tag lying at the origin through the full distorted K/D (inverse mapping + remap)."""
    K, D = SYN_K[cid], SYN_D[cid]
    R, t = syn_poses()[cid]
    w, h = SYN_SIZE
    dict_ = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dict_, tag_id, 8 * mod)
    pad = mod
    tex = cv2.copyMakeBorder(marker, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    n = cv2.undistortPoints(np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2), K, D).reshape(-1, 2)
    d = np.concatenate([n, np.ones((len(n), 1))], 1) @ R          # = (R^T @ ray)
    C = -R.T @ t
    with np.errstate(divide='ignore', invalid='ignore'):
        s = -C[2] / d[:, 2]
    P = C[None, :] + s[:, None] * d
    mx = (P[:, 0] / side * 8 + 4) * mod + pad - 0.5
    my = (4 - P[:, 1] / side * 8) * mod + pad - 0.5
    bad = ~(s > 0)
    mx[bad], my[bad] = -1e4, -1e4
    img = cv2.remap(tex, mx.reshape(h, w).astype(np.float32), my.reshape(h, w).astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=150)
    if noise:
        rng = np.random.default_rng(seed)
        img = np.clip(img.astype(np.float64) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


def syn_intrinsics_report(cid_extra=None, mode='synthetic-fixture'):
    """Fixture in the stage14-intrinsics result.json layout. Its mode is 'synthetic-fixture' so it can never be mistaken for a real report."""
    cams = {}
    for cid in CAMS:
        cams[cid] = {'status': 'usable', 'intrinsics_usable': True, 'K_D_formal': True, 'K': SYN_K[cid].tolist(), 'D': SYN_D[cid].tolist(), 'camera': cid,
                     'binding': {'camera': cid, 'device': f'synthetic-{cid}', 'camera_mode': 'synthetic-mode', 'expected_resolution': list(SYN_SIZE),
                                 'stored_resolution': list(SYN_SIZE), 'stream_reference': {'camera_mode': 'synthetic-mode', 'resolution': list(SYN_SIZE)}}}
    return {'schema': INTRINSICS_SCHEMA, 'mode': mode, 'status': {'real_material_verified': True, 'synthetic_passed': None}, 'cameras': cams}


def default_params():
    return {**DEFAULTS}, {**TILE_DEFAULTS}


# ---------- synthetic validation suite ----------
SYN_SEEDS = {'image_noise_gray': 2.0, 'tile_pixel_noise_seed': 3, 'tile_pixel_noise_px': 0.3, 'ambiguity_seed': 5, 'corrupt_seed': 9}


def syn_dets(cid, n=14, side=SYN_SIDE, mutate=None):
    c = syn_corners(cid, side=side)
    return [{'frame_index': i, 'corners': (mutate(c, i) if mutate else c.copy())} for i in range(n)]


def syn_cfg(fx, **over):
    """Config over the fixture media. Paths are absolute (synthetic context does not enforce input_root)."""
    cams = {}
    for cid in CAMS:
        cams[cid] = {'device': f'synthetic-{cid}', 'identity_source': 'synthetic', 'intrinsics_report': str(fx[f'intr_{cid}']),
                     'intrinsics_report_sha256': sha256_file(fx[f'intr_{cid}']), 'video': str(fx[f'video_{cid}']), 'sha256': sha256_file(fx[f'video_{cid}']),
                     'camera_mode': 'synthetic-mode', 'expected_resolution': list(SYN_SIZE), 'mount_id': f'syn-mount-{cid}', 'setup_id': 'syn-setup-1',
                     'stream_reference': {'camera_mode': 'synthetic-mode', 'resolution': list(SYN_SIZE)}}
    cfg = {'schema': CONFIG_SCHEMA, 'input_root': 'synthetic', 'tag': {'family': '36h11', 'id': SYN_ID, 'black_border_side_m': SYN_SIDE,
           'measurement_source': 'SYNTHETIC fixture value, not an Owner measurement'},
           'tile': {'annotations': str(fx['annotations']), 'annotations_sha256': sha256_file(fx['annotations']),
                    'plane_relation': {'kind': 'coplanar', 'z_floor_in_tag_m': 0.0}},
           'params': {'max_overlays': 3, 'scan_stride': 1}, 'cameras': cams}
    for k, v in over.items():
        cur = cfg
        path = k.split('.')
        for q in path[:-1]:
            cur = cur[q]
        cur[path[-1]] = v
    return validate_config(cfg)


def make_fixtures(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    fx = {}
    shas = {}
    for cid in CAMS:
        frames = [render_tag_view(cid, noise=SYN_SEEDS['image_noise_gray'], seed=100 + k) for k in range(14)]
        fx[f'video_{cid}'] = d / f'{cid}_tag.avi'
        write_video(fx[f'video_{cid}'], frames)
        shas[cid] = sha256_file(fx[f'video_{cid}'])
        fx[f'intr_{cid}'] = d / f'intrinsics_report_{cid}.json'
    rep = syn_intrinsics_report()
    for cid in CAMS:
        fx[f'intr_{cid}'].write_text(json.dumps(rep, indent=1))
    fx['annotations'] = d / 'tile_points.json'
    fx['annotations'].write_text(json.dumps(syn_tile_points(shas, noise_px=SYN_SEEDS['tile_pixel_noise_px'], seed=SYN_SEEDS['tile_pixel_noise_seed']), indent=1))
    fx['shas'] = shas
    return fx


def run_synthetic_suite(outdir: Path) -> dict:
    """Every case states what it expects; passed=false is reported as is (tolerances and seeds are fixed, never relaxed afterwards)."""
    cases = []
    P, T = default_params()
    truth = syn_true_relative()
    poses = syn_poses()
    intr = {cid: (SYN_K[cid], SYN_D[cid]) for cid in CAMS}

    def add(name, ok, expect, detail=None, extra=None):
        cases.append({'name': name, 'expected': expect, 'passed': bool(ok), 'detail': detail, **(extra or {})})

    def rej(name, substr, stage_res, formal_null=True):
        reasons = ' | '.join(stage_res.get('reasons', []))
        ok = substr in reasons and stage_res.get('status') != 'passed' and not stage_res.get('usable', stage_res.get('passed', False))
        if formal_null and 'T_right_from_left' in stage_res:
            ok = ok and stage_res['T_right_from_left'] is None and stage_res['T_left_from_right'] is None
        add(name, ok, f'reject: {substr}', {'status': stage_res.get('status'), 'reasons': stage_res.get('reasons')})

    # --- known relative pose, exact corners ---
    est = {cid: estimate_camera(syn_dets(cid), intr[cid][0], intr[cid][1], SYN_SIDE, P) for cid in CAMS}
    comb = combine_extrinsics(est['left']['T_cam_from_tag'], est['right']['T_cam_from_tag']) if all(e['usable'] for e in est.values()) else None
    if comb:
        er = pose_error(comb['T_right_from_left'], truth)
        inv_err = float(np.abs(np.array(comb['T_left_from_right']) @ np.array(comb['T_right_from_left']) - np.eye(4)).max())
        ei = pose_error(comb['T_left_from_right'], T_inv(truth))
        ok = er[0] <= TOL_EXACT['rot_deg'] and er[1] <= TOL_EXACT['trans_m'] and ei[0] <= TOL_EXACT['rot_deg'] and ei[1] <= TOL_EXACT['trans_m'] and inv_err < 1e-9
        add('recover_relative_pose_exact', ok, 'accept within exact tolerance', {'rot_err_deg': er[0], 'trans_err_m': er[1], 'inverse_rot_err_deg': ei[0],
            'inverse_trans_err_m': ei[1], 'inverse_product_max_abs_dev': inv_err, 'tolerance': TOL_EXACT, 'baseline_m': comb['baseline_m']})
    else:
        add('recover_relative_pose_exact', False, 'accept', {'reasons': [e['reasons'] for e in est.values()]})
    # --- tile check on true poses ---
    ptsd = syn_tile_points({c: 'x' * 64 for c in CAMS}, noise_px=0.0)
    sh = {c: 'x' * 64 for c in CAMS}
    pts, why = load_annotations_obj(ptsd, sh)
    tp = {cid: poses[cid] for cid in CAMS}
    r = evaluate_tiles(pts, tp, intr, None, 0.0, T)
    add('tile_correct_lattice_exact', r['passed'] and r['max_holdout_error_m'] < 1e-4 and 0.999 < r['scale_ratio'] < 1.001, 'pass, errors ~0',
        {'max_holdout_error_m': r['max_holdout_error_m'], 'max_cross_error_m': r['max_cross_error_m'], 'scale_ratio': r['scale_ratio'], 'counts': r['counts']})
    noisy = syn_tile_points(sh, noise_px=SYN_SEEDS['tile_pixel_noise_px'], seed=SYN_SEEDS['tile_pixel_noise_seed'])
    pts_n, _ = load_annotations_obj(noisy, sh)
    r = evaluate_tiles(pts_n, tp, intr, None, 0.0, T)
    add('tile_correct_lattice_pixel_noise', r['passed'], 'pass (<=0.05 m every point, true poses, 0.3 px click noise)',
        {'max_holdout_error_m': r['max_holdout_error_m'], 'max_cross_error_m': r['max_cross_error_m'], 'scale_ratio': r['scale_ratio'], 'counts': r['counts']})
    shifted = syn_tile_points(sh, extra_shift={'l-h11': (0.06, 0.05)})
    ps, _ = load_annotations_obj(shifted, sh)
    r = evaluate_tiles(ps, tp, intr, None, 0.0, T)
    worst = max(r['holdout_errors'], key=lambda e: e['error_m']) if r['holdout_errors'] else None
    add('single_point_over_0p05_rejected', (not r['passed']) and 'point_error_exceeds' in ' '.join(r['reasons']) and worst and worst['id'] == 'l-h11'
        and sum(e['error_m'] > 0.05 for e in r['holdout_errors']) == 1, 'reject: one retained point > 0.05 m while the rest are fine',
        {'reasons': r['reasons'], 'worst': worst, 'max_holdout_error_m': r['max_holdout_error_m'], 'mean_would_hide_it': float(np.mean([e['error_m'] for e in r['holdout_errors']]))})
    sub = syn_tile_points(sh, grids={'anchor': [(0, 0), (0, 2), (1, 4), (1, 1)], 'holdout': [(0, 1), (1, 2), (1, 3), (0, 3)]})
    r = evaluate_tiles(load_annotations_obj(sub, sh)[0], tp, intr, None, 0.0, T)
    rej('insufficient_grid_coverage', 'insufficient_grid_coverage', r)
    ov = syn_tile_points(sh, grids={'holdout': [(1, 1), (3, 1), (1, 3), (0, 0)]})
    r = evaluate_tiles(load_annotations_obj(ov, sh)[0], tp, intr, None, 0.0, T)
    rej('holdout_overlaps_anchor', 'holdout_grid_used_by_anchor', r)
    col = syn_tile_points(sh, grids={'holdout': [(1, 1), (2, 1), (3, 1)], 'anchor': [(0, 0), (4, 0), (0, 4), (4, 4), (2, 2)]})
    r = evaluate_tiles(load_annotations_obj(col, sh)[0], tp, intr, None, 0.0, T)
    rej('holdout_collinear', 'holdout_insufficient', r)
    few = syn_tile_points(sh, grids={'anchor': [(0, 0), (4, 0), (0, 4), (4, 4)], 'holdout': [(1, 1), (3, 3)]})
    r = evaluate_tiles(load_annotations_obj(few, sh)[0], tp, intr, None, 0.0, T)
    rej('holdout_fewer_than_3', 'holdout_insufficient', r)
    r = evaluate_tiles([], tp, intr, None, 0.0, T)
    rej('no_tile_points', 'insufficient_grid_coverage', r)
    # --- frame level rejections ---
    def cam_rej(name, substr, dets, **kw):
        e = estimate_camera(dets, SYN_K['left'], SYN_D['left'], kw.get('side', SYN_SIDE), P)
        reasons = ' | '.join(e['reasons']) + ' | ' + ' | '.join(str(f['reason']) for f in e['frames'])
        add(name, (not e['usable']) and e['T_cam_from_tag'] is None and substr in reasons, f'reject: {substr}', {'reasons': e['reasons'], 'counts': e['counts']})
    cam_rej('non_finite_corners', 'non_finite_corners', syn_dets('left', mutate=lambda c, i: np.where(np.arange(8).reshape(4, 2) == 3, np.nan, c)))
    cam_rej('degenerate_collinear_corners', 'degenerate_quad', syn_dets('left', mutate=lambda c, i: np.array([[100 + 10 * k, 200] for k in range(4)], float)))
    cam_rej('mirrored_corner_order', 'mirrored_or_corner_order', syn_dets('left', mutate=lambda c, i: c[::-1].copy()))
    cam_rej('swapped_corner_order', 'degenerate_quad', syn_dets('left', mutate=lambda c, i: c[[0, 2, 1, 3]].copy()))
    cam_rej('too_few_frames', 'insufficient_accepted_frames', syn_dets('left', n=5))
    rng = np.random.default_rng(SYN_SEEDS['ambiguity_seed'])
    far = look_at_pose((0.0, -6.0, 8.0), (0.0, 0.0, 0.0))
    far_c = project(tag_object_points(SYN_SIDE), far[0], far[1], SYN_K['left'], SYN_D['left'])
    cam_rej('planar_pose_ambiguity', 'pose_ambiguous', [{'frame_index': i, 'corners': far_c + rng.normal(0, 0.8, (4, 2))} for i in range(14)])
    rngc = np.random.default_rng(SYN_SEEDS['corrupt_seed'])
    e = estimate_camera([{'frame_index': i, 'corners': syn_corners('left') + rngc.normal(0, 10.0, (4, 2))} for i in range(14)], SYN_K['left'], SYN_D['left'], SYN_SIDE, P)
    add('corrupted_corners_fail', not e['usable'] and e['T_cam_from_tag'] is None, 'reject (pixel gate / outlier / inconsistent)', {'reasons': e['reasons'], 'counts': e['counts']})
    Rb, tb = look_at_pose((1.9, -2.0, 1.9), (0.7, 0.9, 0.0))
    other = syn_corners('left', Rb, tb)
    cam_rej('multi_frame_inconsistent', 'multi_frame_inconsistent', [{'frame_index': i, 'corners': syn_corners('left') if i % 2 else other} for i in range(14)])
    # --- media / pipeline cases ---
    fx = make_fixtures(outdir / 'synthetic_media')
    base = syn_cfg(fx)
    ev = evaluate(base, outdir / 'synthetic_media' / 'ok', 'synthetic', False)
    ex, tl = ev['stages']['extrinsics'], ev['stages']['tiles']
    if ex.get('usable'):
        er = pose_error(ex['T_right_from_left'], truth)
        add('integration_rendered_36h11_extrinsics', er[0] <= TOL_IMAGE['rot_deg'] and er[1] <= TOL_IMAGE['trans_m'], 'accept within image tolerance (rendered 36h11 -> detector -> pose)',
            {'rot_err_deg': er[0], 'trans_err_m': er[1], 'tolerance': TOL_IMAGE, 'pixel': ex['pixel'], 'baseline_m': ex['baseline_m'],
             'frames_kept': {c: ex['cameras'][c]['counts'] for c in CAMS}, 'overlays': {c: ex['cameras'][c]['overlays_written'] for c in CAMS},
             'media_sha256': {c: ex['cameras'][c]['media_sha256'] for c in CAMS}})
    else:
        add('integration_rendered_36h11_extrinsics', False, 'accept', {'reasons': ex.get('reasons')})
    add('integration_tiles_correct_0p60', bool(tl.get('passed')), 'pass through the full chain (rendered poses + annotations)',
        {'reasons': tl.get('reasons'), 'max_holdout_error_m': tl.get('max_holdout_error_m'), 'max_cross_error_m': tl.get('max_cross_error_m'),
         'scale_ratio': tl.get('scale_ratio'), 'counts': tl.get('counts')})
    ev = evaluate(syn_cfg(fx, **{'tag.black_border_side_m': SYN_SIDE * 1.25}), outdir / 'synthetic_media' / 'wrong_size', 'synthetic', False)
    rej('wrong_tag_size_scale_inconsistent', 'scale_inconsistent', ev['stages']['tiles'], formal_null=False)
    add('wrong_tag_size_scale_value', ev['stages']['tiles'].get('scale_ratio') is not None and abs(ev['stages']['tiles']['scale_ratio'] - 1.25) < 0.05, 'scale ratio close to 1.25',
        {'scale_ratio': ev['stages']['tiles'].get('scale_ratio')})
    # intrinsics gate cases
    def pipe(name, stage, substr, mutator=None, **over):
        d = outdir / 'synthetic_media' / 'cases' / name
        cfg = syn_cfg(fx, **over) if not mutator else mutator()
        r = evaluate(cfg, d, 'synthetic', False)
        rej(name, substr, r['stages'][stage])
        return r

    def with_report(mod, cid='right', mode='synthetic-fixture', name='x'):
        rep = syn_intrinsics_report(mode=mode)
        mod(rep)
        f = outdir / 'synthetic_media' / 'cases' / f'{name}_report.json'
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rep), encoding='utf-8')
        return syn_cfg(fx, **{f'cameras.{cid}.intrinsics_report': str(f), f'cameras.{cid}.intrinsics_report_sha256': sha256_file(f)})

    pipe('missing_intrinsics_report', 'intrinsics_gate', 'missing_input', **{'cameras.left.intrinsics_report': None})
    pipe('intrinsics_report_file_absent', 'intrinsics_gate', 'missing_input', **{'cameras.left.intrinsics_report': str(outdir / 'nope.json')})
    pipe('failed_intrinsics', 'intrinsics_gate', 'intrinsics_not_usable',
         mutator=lambda: with_report(lambda r: r['cameras']['right'].update({'status': 'rejected', 'intrinsics_usable': False, 'K': None, 'D': None}), name='failed'))
    pipe('report_not_valid_for_both_cameras', 'intrinsics_gate', 'intrinsics_report_not_valid_for_both_cameras',
         mutator=lambda: with_report(lambda r: r['status'].update({'real_material_verified': False}), name='notboth'))
    pipe('report_mode_not_real', 'intrinsics_gate', 'intrinsics_report_not_real_mode', mutator=lambda: with_report(lambda r: None, mode='synthetic', name='mode'))
    pipe('wrong_report_sha', 'intrinsics_gate', 'intrinsics_report_sha256_mismatch', **{'cameras.left.intrinsics_report_sha256': '0' * 64})
    pipe('non_finite_K', 'intrinsics_gate', 'intrinsics_non_finite', mutator=lambda: with_report(lambda r: r['cameras']['right']['K'][0].__setitem__(0, float('nan')), name='nan'))
    pipe('camera_mode_mismatch', 'intrinsics_gate', 'camera_mode_mismatch', **{'cameras.left.camera_mode': 'other-mode'})
    pipe('stream_mode_mismatch', 'intrinsics_gate', 'camera_mode_mismatch', **{'cameras.left.stream_reference': {'camera_mode': 'other', 'resolution': list(SYN_SIZE)}})
    pipe('resolution_mismatch_report', 'intrinsics_gate', 'resolution_mismatch', **{'cameras.left.expected_resolution': [1280, 720]})
    pipe('device_mismatch', 'intrinsics_gate', 'intrinsics_camera_mismatch', **{'cameras.right.device': 'someone-else'})
    # (the report agrees with the config at 1280x720 only if the config says so too: set it, so the failure is the video size itself)
    cfg = with_report(lambda rep: rep['cameras']['left']['binding'].update({'expected_resolution': [1280, 720], 'stored_resolution': [1280, 720]}), cid='left', name='res720b')
    cfg['cameras']['left']['expected_resolution'] = [1280, 720]
    cfg['cameras']['left']['stream_reference'] = {'camera_mode': 'synthetic-mode', 'resolution': [1280, 720]}
    rv = evaluate(cfg, outdir / 'synthetic_media' / 'cases' / 'video_size', 'synthetic', False)
    rej('video_stored_resolution_mismatch', 'resolution_mismatch', rv['stages']['extrinsics'])
    # extrinsics prerequisite cases (intrinsics fine)
    pipe('wrong_family', 'extrinsics', 'family_not_36h11', **{'tag.family': '36h10'})
    pipe('missing_tag_family', 'extrinsics', 'tag.family', **{'tag.family': None})
    pipe('wrong_tag_id', 'extrinsics', 'insufficient_accepted_frames', **{'tag.id': 11})
    pipe('missing_tag_id', 'extrinsics', 'tag.id', **{'tag.id': None})
    pipe('missing_measured_tag_size', 'extrinsics', 'tag.black_border_side_m', **{'tag.black_border_side_m': None})
    pipe('missing_measurement_source', 'extrinsics', 'tag.measurement_source', **{'tag.measurement_source': None})
    pipe('setup_id_mismatch', 'extrinsics', 'setup_id_mismatch', **{'cameras.right.setup_id': 'another-setup'})
    pipe('missing_tag_video', 'extrinsics', 'video', **{'cameras.right.video': None})
    pipe('wrong_video_sha', 'extrinsics', 'sha256_mismatch', **{'cameras.left.sha256': '1' * 64})
    pipe('video_file_absent', 'extrinsics', 'missing_input', **{'cameras.left.video': str(outdir / 'nope.avi')})
    # blocked-by-order: a failed intrinsics stage stops extrinsics and tiles even when everything else is present
    r = pipe('order_intrinsics_blocks_extrinsics', 'extrinsics', 'blocked_by_intrinsics_gate', **{'cameras.left.intrinsics_report_sha256': '0' * 64})
    add('order_intrinsics_blocks_tiles', r['stages']['tiles']['status'] == 'not_run' and r['stages']['tiles']['max_holdout_error_m'] is None
        and r['stages']['tiles']['counts']['holdout'] == 0, 'tiles not_run, errors null, count 0', {'tiles': r['stages']['tiles']['status']})
    # tile prerequisites
    pipe('missing_tile_annotations', 'tiles', 'missing_input', **{'tile.annotations': None})
    pipe('missing_tile_annotations_sha', 'tiles', 'missing_input', **{'tile.annotations_sha256': None})
    pipe('missing_plane_relation', 'tiles', 'tile.plane_relation', **{'tile.plane_relation': {}})
    pipe('unknown_plane_relation', 'tiles', 'plane_relation_unknown', **{'tile.plane_relation': {'kind': 'unknown'}})
    pipe('unsourced_parallel_offset', 'tiles', 'plane_relation_unsourced', **{'tile.plane_relation': {'kind': 'parallel_offset', 'z_floor_in_tag_m': -0.01}})
    pipe('annotation_file_absent', 'tiles', 'missing_input', **{'tile.annotations': str(outdir / 'nope.json')})
    pipe('wrong_annotation_sha', 'tiles', 'annotations_sha256_mismatch', **{'tile.annotations_sha256': '2' * 64})
    badp = json.loads(fx['annotations'].read_text())
    badp['points'][0]['source_sha256'] = '3' * 64
    bf = outdir / 'synthetic_media' / 'cases' / 'bad_source_points.json'
    bf.write_text(json.dumps(badp))
    pipe('annotation_point_wrong_source_sha', 'tiles', 'source_sha256 does not match', **{'tile.annotations': str(bf), 'tile.annotations_sha256': sha256_file(bf)})
    # the same fixture annotation, offset plane: floor 3 cm below the tag plane but declared coplanar would be unknowable; declared offset must also match
    return {'cases': cases, 'passed': bool(all(c['passed'] for c in cases)), 'n_cases': len(cases), 'seeds_and_noise': SYN_SEEDS,
            'tolerances': {'exact': TOL_EXACT, 'image': TOL_IMAGE, 'tile_point_max_error_m': TILE_DEFAULTS['point_max_error_m']},
            'fixture': {'tag_side_m': SYN_SIDE, 'tag_id': SYN_ID, 'size': list(SYN_SIZE), 'true_T_right_from_left': truth.tolist(),
                        'note': 'fixture K/D, tag size and coordinates are invented test values, not Owner measurements and not real phone results'}}


def load_annotations_obj(doc, cams_sha):
    """In-memory variant of load_annotations for fixtures (same validation, no file)."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / 'a.json'
        f.write_text(json.dumps(doc))
        return load_annotations(f, None, {c: {cams_sha[c]} for c in CAMS}, {c: SYN_SIZE for c in CAMS})


# ---------- config ----------
def load_config(path: Path) -> dict:
    try:
        cfg = json.loads(path.read_text(encoding='utf-8'), parse_constant=_no_constant)
    except (OSError, json.JSONDecodeError) as e:
        raise StageError(f'config unreadable: {e}')
    return validate_config(cfg)


def _num(v, name, positive=True):
    if v is None:
        return
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or (positive and v <= 0):
        raise StageError(f'{name} must be null or a positive finite number')


def _check_num(name, v, kind, lo, hi, lo_open=False):
    """kind 'i' = integer (bool rejected), 'f' = finite real (bool rejected). Raises StageError on type, NaN/Inf or range violation."""
    if isinstance(v, bool) or v is None:
        raise StageError(f'{name} must be a number, got {v!r}')
    if kind == 'i':
        if not isinstance(v, int):
            raise StageError(f'{name} must be an integer, got {v!r}')
    elif not isinstance(v, (int, float)):
        raise StageError(f'{name} must be a number, got {v!r}')
    if not math.isfinite(v):
        raise StageError(f'{name} must be finite, got {v!r}')
    if v < lo or (lo_open and v <= lo) or v > hi:
        raise StageError(f'{name}={v!r} outside the allowed range {"(" if lo_open else "["}{lo}, {hi}]')


def _no_constant(c):
    raise StageError(f'config contains non-finite JSON constant {c}')


def validate_config(cfg: dict) -> dict:
    if not isinstance(cfg, dict) or cfg.get('schema') != CONFIG_SCHEMA:
        raise StageError(f'config schema must be {CONFIG_SCHEMA}')
    if not cfg.get('input_root'):
        raise StageError('input_root missing')
    tag = cfg.get('tag')
    if not isinstance(tag, dict):
        raise StageError('tag section missing')
    _num(tag.get('black_border_side_m'), 'tag.black_border_side_m')
    if tag.get('id') is not None and (not isinstance(tag['id'], int) or isinstance(tag['id'], bool)):
        raise StageError('tag.id must be null or an integer')
    if not isinstance(cfg.get('cameras'), dict) or set(cfg['cameras']) != set(CAMS):
        raise StageError('cameras must be exactly left and right')
    for cid, cam in cfg['cameras'].items():
        for forbidden in ('K', 'D', 'camera_matrix', 'intrinsics', 'reuse_from'):
            if forbidden in cam:
                raise StageError(f'cameras.{cid}.{forbidden}: K/D may only come from a sourced intrinsics report (intrinsics_report + sha256)')
        for k in ('sha256', 'intrinsics_report_sha256'):
            s = cam.get(k)
            if s is not None and not re.fullmatch(r'[0-9a-fA-F]{64}', str(s)):
                raise StageError(f'cameras.{cid}.{k} is not a 64-hex SHA256')
        er = cam.get('expected_resolution')
        if er is not None and not (isinstance(er, list) and len(er) == 2 and all(isinstance(x, int) and x > 0 for x in er)):
            raise StageError(f'cameras.{cid}.expected_resolution must be [w, h]')
    raw_p, raw_t = cfg.get('params') or {}, cfg.get('tile_params') or {}
    if not isinstance(raw_p, dict) or not isinstance(raw_t, dict):
        raise StageError('params and tile_params must be objects')
    for name, raw, base in (('params', raw_p, DEFAULTS), ('tile_params', raw_t, TILE_DEFAULTS)):
        extra = sorted(set(raw) - set(base))
        if extra:
            raise StageError(f'{name}: unknown field(s) {extra} (an unchecked override is not allowed)')
    params = {**DEFAULTS, **raw_p}
    tp = {**TILE_DEFAULTS, **raw_t}
    # (field, kind, lo, hi): every used numeric field is type / finite / range checked BEFORE any comparison. lo/hi inclusive unless noted.
    # The bounds only allow tightening relative to the fixed defaults.
    D, TD = DEFAULTS, TILE_DEFAULTS
    for k, kind, lo, hi, lo_open in (
            ('pixel_median_max_px', 'f', 0.0, D['pixel_median_max_px'], True), ('pixel_p95_max_px', 'f', 0.0, D['pixel_p95_max_px'], True),
            ('frame_max_corner_px', 'f', 0.0, D['frame_max_corner_px'], True), ('min_accepted_frames', 'i', D['min_accepted_frames'], 1000000, False),
            ('scan_stride', 'i', 1, 1000000, False), ('max_scan_frames', 'i', 1, 10000000, False),
            ('ambiguity_ratio_min', 'f', D['ambiguity_ratio_min'], 1e6, False), ('ambiguity_floor_px', 'f', 0.0, 5.0, True),
            ('min_quad_area_px', 'f', D['min_quad_area_px'], 1e9, False), ('min_side_ratio', 'f', D['min_side_ratio'], 1.0, False),
            ('consensus_rot_max_deg', 'f', 0.0, D['consensus_rot_max_deg'], True), ('consensus_trans_frac', 'f', 0.0, D['consensus_trans_frac'], True),
            ('consensus_kept_min_frac', 'f', D['consensus_kept_min_frac'], 1.0, False), ('max_overlays', 'i', 0, 100000, False)):
        _check_num(f'params.{k}', params[k], kind, lo, hi, lo_open)
    for k, kind, lo, hi, lo_open in (
            ('point_max_error_m', 'f', 0.0, TD['point_max_error_m'], True), ('min_cells_per_axis', 'i', TD['min_cells_per_axis'], 1000, False),
            ('min_anchors', 'i', TD['min_anchors'], 100000, False), ('min_holdout', 'i', TD['min_holdout'], 100000, False),
            ('min_cross_pairs', 'i', TD['min_cross_pairs'], 100000, False), ('spread_min_m', 'f', TD['spread_min_m'], 1000.0, False),
            ('min_grazing_deg', 'f', TD['min_grazing_deg'], 89.0, False)):
        _check_num(f'tile_params.{k}', tp[k], kind, lo, hi, lo_open)
    _check_num('tile_params.pitch_m', tp['pitch_m'], 'f', TD['pitch_m'], TD['pitch_m'], False)
    rr = tp['scale_ratio_range']
    if not isinstance(rr, (list, tuple)) or len(rr) != 2:
        raise StageError('tile_params.scale_ratio_range must be [lo, hi]')
    _check_num('tile_params.scale_ratio_range[0]', rr[0], 'f', TD['scale_ratio_range'][0], 1.0, False)
    _check_num('tile_params.scale_ratio_range[1]', rr[1], 'f', 1.0, TD['scale_ratio_range'][1], False)
    if not rr[0] < rr[1]:
        raise StageError('tile_params.scale_ratio_range must be ordered lo < hi')
    tp['scale_ratio_range'] = [rr[0], rr[1]]
    cfg.setdefault('tile', {})
    rel = cfg['tile'].get('plane_relation') or {}
    if rel.get('z_floor_in_tag_m') is not None:
        _check_num('tile.plane_relation.z_floor_in_tag_m', rel['z_floor_in_tag_m'], 'f', -10.0, 10.0)
    if rel.get('kind') == 'coplanar' and rel.get('z_floor_in_tag_m') not in (None, 0, 0.0):
        raise StageError('coplanar plane_relation cannot carry a non-zero z_floor_in_tag_m')
    cfg['params'], cfg['tile_params'] = params, tp
    return cfg


def mat_or_none(x):
    return None if x is None else x


def build_result(cfg, ev, context, config_path, synthetic=None):
    st = ev['stages']
    ex, tl, ig = st['extrinsics'], st['tiles'], st['intrinsics_gate']
    status = {'intrinsics_gate_passed': bool(ig['passed']), 'extrinsics_usable': bool(ex.get('usable')), 'tiles_check_passed': bool(tl['passed']),
              'real_material_verified': bool(ig['passed'] and ex.get('usable') and tl['passed']) if context == 'real' else False,
              'synthetic_passed': None, 'metric_calibration_passed': False, 'world_transform_enabled': False, 'physical_stop': 'mock'}
    return {'schema': SCHEMA, 'ticket': 'AIO-267', 'mode': context, 'head': git_head(), 'versions': versions(),
            'world_transform_enabled': False, 'metric_calibration_passed': False, 'physical_stop': 'mock',
            'meaning': 'diagnostic tool: extrinsics_usable / tiles_check_passed are pixel and 0.05 m point diagnostics of this one setup; '
                       'they do not enable any world transform or the 5 cm acceptance.',
            'config': str(config_path) if config_path else None, 'status': status, 'stages': st, 'missing': ev['missing'], 'synthetic': synthetic}


def run_real(config_path: Path, output_dir: Path) -> int:
    cfg = load_config(config_path)
    out = prepare_output(output_dir)
    ev = evaluate(cfg, out, 'real', True)
    res = build_result(cfg, ev, 'real', config_path)
    write_json(out / 'result.json', res)
    inputs = {'config': sha256_file(config_path), 'tool': sha256_file(Path(__file__))}
    for cid in CAMS:
        for s in res['stages']['extrinsics'].get('cameras', {}).get(cid, {}).get('media_sha256', []):
            inputs[f'media:{cid}:{s[:12]}'] = s
        if res['stages']['intrinsics_gate']['cameras'][cid].get('report_sha256'):
            inputs[f'intrinsics_report:{cid}'] = res['stages']['intrinsics_gate']['cameras'][cid]['report_sha256']
    write_json(out / 'manifest.json', build_manifest(out, inputs))
    print(json.dumps({'artifact_complete': True, 'mode': 'real', 'stage_status': {k: v['status'] for k, v in res['stages'].items()},
                      'extrinsics_usable': res['status']['extrinsics_usable'], 'tiles_check_passed': res['status']['tiles_check_passed'],
                      'metric_calibration_passed': False, 'world_transform_enabled': False}, ensure_ascii=False))
    return 0


def build_manifest(out: Path, inputs: dict) -> dict:
    files = {str(p.relative_to(out)): sha256_file(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    return {'schema': SCHEMA, 'note': 'manifest.json does not hash itself; its own SHA256 is recorded outside (evidence manifest)', 'inputs_sha256': inputs,
            'outputs_sha256': files}


def run_synthetic(output_dir: Path) -> int:
    out = prepare_output(output_dir)
    syn = run_synthetic_suite(out)
    res = {'schema': SCHEMA, 'ticket': 'AIO-267', 'mode': 'synthetic', 'head': git_head(), 'versions': versions(),
           'world_transform_enabled': False, 'metric_calibration_passed': False, 'physical_stop': 'mock',
           'status': {'synthetic_passed': syn['passed'], 'intrinsics_gate_passed': None, 'extrinsics_usable': None, 'tiles_check_passed': None,
                      'real_material_verified': False, 'metric_calibration_passed': False, 'world_transform_enabled': False, 'physical_stop': 'mock'},
           'stages': {}, 'missing': [], 'real_fields_note': 'synthetic run: no real camera evaluated; formal extrinsics / tile errors are not produced here',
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
