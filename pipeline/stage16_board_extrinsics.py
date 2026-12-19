"""Stage 16 slice 2 (AIO-274): tabletop 2x2 AprilTag 36h11 board, independent dual-camera extrinsics, external comparison, floor-tile rejection evidence.

Offline, bounded, diagnostic only. Reuses the Stage 14 geometry/gates (stage14_extrinsics_tiles) and the AIO-273 intrinsics report (bound by SHA256,
K/D never rewritten). world_transform_enabled and metric_calibration_passed are always false and the physical stop stays mock. Every pose here is in the
board (marker) frame and is NOT connected to the robot arm.

Board frame: origin = centre of the 2x2 board, x right, y up, z out of the board toward the viewer, metres. ids[row][col], row 0 = top (+y).
Per-tag corner order TL,TR,BR,BL (detectMarkers order at rotation 0). T_A_from_board maps board points to camera A (OpenCV camera: x right, y down, z forward).
    T_right_from_left = T_right_from_board @ inverse(T_left_from_board)

The tag/board dimensions (70 / 14 mm) come from an external JSON config plus image inference; they are NOT our measurement. While ``owner_measured`` is
false the formal gate rejects (a non-empty measurement_source string is not a measurement); a clearly labelled diagnostic_only / rejected_candidate pose
may still be reported, the formal T fields stay null.

Exit codes: 0 artifacts complete (NOT a calibration pass; read each status); 2 config error or existing output directory (nothing overwritten).
"""
import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage14_intrinsics import git_head, prepare_output, sha256_file, stats, versions, write_json, StageError  # noqa: E402
import stage14_extrinsics_tiles as X  # noqa: E402

SCHEMA = 'stage16-board-extrinsics/1'
CONFIG_SCHEMA = 'stage16-board-extrinsics-config/1'
CAMS = ('left', 'right')
FRAME_LABEL = '標記座標系（board frame），未連到手臂'
FIXED_BOARD = {'family': '36h11', 'ids': [[0, 1], [2, 3]], 'tag_rotations_deg': [[0, 0], [0, 0]]}
TIGHTEN_MAX = {'pixel_median_max_px': 3.0, 'pixel_p95_max_px': 8.0, 'frame_max_corner_px': 8.0, 'scale_agree_max_px': 2.0}
TIGHTEN_MIN = {'ambiguity_ratio_min': 2.0, 'min_accepted_frames': 10}
OTHER_PARAMS = {'scan_stride', 'max_scan_frames', 'min_tags_per_frame', 'min_scales_per_tag', 'max_overlays'}
DIAG_MIN_QUAD_AREA_PX = 100.0   # diagnostic-only pass (never formal): the formal gate is min_quad_area_px=400
MIN_SEPARATION = 0.5          # min tag-centre distance / mean tag side (image px); below -> tags_not_separable


# ---------- board geometry ----------
def board_layout(ids, side, gx, gy):
    """id -> (4,3) corner coordinates in the board frame (TL,TR,BR,BL), origin at the board centre, z=0 plane."""
    rows, cols = len(ids), len(ids[0])
    px, py = side + gx, side + gy
    h = side / 2.0
    out = {}
    for r in range(rows):
        for c in range(cols):
            cx, cy = (c - (cols - 1) / 2.0) * px, ((rows - 1) / 2.0 - r) * py
            out[int(ids[r][c])] = np.array([[cx - h, cy + h, 0], [cx + h, cy + h, 0], [cx + h, cy - h, 0], [cx - h, cy - h, 0]], np.float64)
    return out


def make_detector():
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), p)


def detect_board_roi(gray, roi_xywh, pad, scales, layout, params, detector, centre_in_roi=False):
    """Independent detectMarkers on the (padded) ROI at several up-scales; corners restored to full-image coordinates (pixel-centre convention).
    Returns dict: tags {id: {corners (4,2), n_scales, spread_px}}, dropped {id: reason}, duplicates [ids], foreign [ids], roi_full [x0,y0,x1,y1]."""
    H, W = gray.shape[:2]
    x, y, w, h = roi_xywh
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    crop = gray[y0:y1, x0:x1]
    seen, dups, foreign_cnt, outside = {}, set(), {}, {}
    for s in scales:
        img = crop if s == 1 else cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        cs, ids, _ = detector.detectMarkers(img)
        ids = [] if ids is None else [int(v) for v in ids.ravel()]
        fulls = [(c.reshape(4, 2) - (s - 1) / 2.0) / s + np.array([x0, y0], float) for c in cs]
        if centre_in_roi:
            # AIO-337 (1215-1): the pad is only quiet-zone context for the detector, it does not widen the operator's
            # selection. A tag whose centre is outside the un-padded ROI is not selected: counted, never used, and it
            # is neither a duplicate nor a foreign id (same centre rule as the board preflight).
            keep = [bool(x <= f[:, 0].mean() <= x + w and y <= f[:, 1].mean() <= y + h) for f in fulls]
            for v, k in zip(ids, keep):
                if not k:
                    outside[v] = outside.get(v, 0) + 1
            ids, fulls = [v for v, k in zip(ids, keep) if k], [f for f, k in zip(fulls, keep) if k]
        for v in set(ids):
            if ids.count(v) > 1:
                dups.add(v)
        for full, v in zip(fulls, ids):
            if v in layout:
                seen.setdefault(v, []).append(full)
            else:
                foreign_cnt[v] = foreign_cnt.get(v, 0) + 1
    tags, dropped = {}, {}
    for v, lst in seen.items():
        if len(lst) < params['min_scales_per_tag']:
            dropped[v] = f'seen_at_{len(lst)}_scale(s)_need_{params["min_scales_per_tag"]}'
            continue
        med = np.median(np.array(lst), axis=0)
        spread = float(max(np.linalg.norm(c - med, axis=1).max() for c in lst))
        if spread > params['scale_agree_max_px']:
            dropped[v] = f'scale_disagreement_{spread:.2f}px'
            continue
        tags[v] = {'corners': med, 'n_scales': len(lst), 'spread_px': spread}
    foreign = sorted(v for v, n in foreign_cnt.items() if n >= params['min_scales_per_tag'])
    return {'tags': tags, 'dropped': dropped, 'duplicates': sorted(dups & set(layout)), 'foreign': foreign, 'outside_roi': outside, 'roi_full': [x0, y0, x1, y1]}


def tag_side_px(c):
    return float(np.mean(np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)))


def assemble_det(frame_index, det, layout, params):
    """Turn one ROI detection into an estimate_camera detection (corners/obj/ids) or a per-frame rejection note. Never picks 'the first' duplicate."""
    d = {'frame_index': frame_index, 'corners': None, 'note': None, 'ids_seen': sorted(det['tags']), 'obj': None}
    if det['duplicates']:
        d['note'] = f'duplicate_id_in_roi: {det["duplicates"]}'
        return d
    if det['foreign']:
        d['note'] = f'unexpected_id_in_roi: {det["foreign"]}'
        return d
    use, bad = {}, {}
    for v, t in sorted(det['tags'].items()):
        prob = X.quad_problem(t['corners'], params)
        if prob:
            bad[v] = prob
        else:
            use[v] = t['corners']
    if len(use) < params['min_tags_per_frame']:
        why = {**{str(k): v for k, v in det['dropped'].items()}, **{str(k): v for k, v in bad.items()}}
        d['note'] = f'insufficient_board_tags: usable ids {sorted(use)} need >= {params["min_tags_per_frame"]}; dropped {why}'
        return d
    ids = sorted(use)
    cen = np.array([use[v].mean(0) for v in ids])
    side = float(np.mean([tag_side_px(use[v]) for v in ids]))
    if len(ids) > 1:
        dmin = min(np.linalg.norm(cen[i] - cen[j]) for i in range(len(ids)) for j in range(i + 1, len(ids)))
        if dmin < MIN_SEPARATION * side:
            d['note'] = f'tags_not_separable: min centre distance {dmin:.1f}px < {MIN_SEPARATION} x tag side {side:.1f}px'
            return d
    d.update({'corners': np.vstack([use[v] for v in ids]), 'obj': np.vstack([layout[v] for v in ids]), 'ids': ids, 'tag_side_px': side,
              'tag_sides_px': {v: tag_side_px(use[v]) for v in ids}, 'dropped': {**det['dropped'], **bad}})
    return d


def solve_board_det(d, K, D, params):
    """One frame, whole-board IPPE with all visible tags in common board coordinates (never one tag treated as the centre). Same gates as the tag path."""
    row = {'status': 'rejected', 'reason': None, 'ids': d.get('ids'), 'tag_side_px': d.get('tag_side_px')}
    obj, corners = np.asarray(d['obj'], np.float64), np.asarray(d['corners'], np.float64)
    try:
        n, rvs, tvs, _ = cv2.solvePnPGeneric(obj, corners.reshape(-1, 1, 2), K, D, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error as e:
        row['reason'] = f'pnp_failed: {str(e).splitlines()[-1][:120]}'
        return row, None
    cand = []
    for rv, tv in zip(rvs[:n], tvs[:n]):
        R, _ = cv2.Rodrigues(rv)
        t = tv.reshape(3)
        if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
            continue
        err = X.project(obj, R, t, K, D) - corners
        cand.append({'R': R, 't': t, 'rms': float(np.sqrt(np.mean(np.sum(err ** 2, axis=1)))), 'front': bool(t[2] > 0), 'facing': bool(R[:, 2] @ (-t) > 0),
                     'res': np.linalg.norm(err, axis=1)})
    if not cand:
        row['reason'] = 'non_finite_pose'
        return row, None
    valid = sorted([c for c in cand if c['front'] and c['facing']], key=lambda c: c['rms'])
    row['branches'] = [{'rms_px': c['rms'], 'tz_m': float(c['t'][2]), 'in_front': c['front'], 'faces_camera': c['facing']} for c in cand]
    if not valid:
        row['reason'] = 'board_behind_camera' if not any(c['front'] for c in cand) else 'board_faces_away_from_camera'
        return row, None
    best = valid[0]
    row['ambiguity_ratio'] = None
    if len(valid) > 1:
        ratio = valid[1]['rms'] / max(best['rms'], params['ambiguity_floor_px'])
        row['ambiguity_ratio'] = ratio
        if ratio < params['ambiguity_ratio_min']:
            row['reason'] = f'pose_ambiguous: second valid planar branch only {ratio:.2f}x worse (< {params["ambiguity_ratio_min"]})'
            return row, None
    if float(best['res'].max()) > params['frame_max_corner_px']:
        row['reason'] = f'reprojection_outlier: max corner residual {float(best["res"].max()):.2f}px'
        return row, None
    row.update({'status': 'accepted', 'reason': None, 'rms_px': best['rms'], 'tz_m': float(best['t'][2])})
    return row, {'R': best['R'], 't': best['t']}


# ---------- scanning ----------
def draw_overlay(frame, roi_full, det, layout, path, outside=None):
    ov = frame.copy()
    x0, y0, x1, y1 = roi_full
    cv2.rectangle(ov, (x0, y0), (x1, y1), (255, 160, 0), 2)
    for v, t in det['tags'].items():
        c = t['corners']
        cv2.polylines(ov, [np.round(c).astype(np.int32).reshape(-1, 1, 2)], True, (0, 220, 0), 1)
        for k, p in enumerate(c):
            cv2.putText(ov, str(k), (int(p[0]) + 2, int(p[1]) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(ov, f'id{v}', (int(c[:, 0].min()), int(c[:, 1].min()) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    for v, c in (outside or {}).items():
        cv2.polylines(ov, [np.round(c).astype(np.int32).reshape(-1, 1, 2)], True, (0, 0, 255), 2)
        cv2.putText(ov, f'wall id{v}', (int(c[:, 0].min()), int(c[:, 1].min()) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), ov, [cv2.IMWRITE_JPEG_QUALITY, 88])
    crop = ov[max(0, y0 - 10):y1 + 10, max(0, x0 - 10):x1 + 10]
    if crop.size:
        crop = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(path.with_name(path.stem + '_roi4x.jpg')), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])


def scan_camera(cid, cam, cfg, params, layout, outdir):
    """Decode the scene video (stride), detect the board in the ROI per frame. Returns (size, dets, frame0_info, why)."""
    root = (ROOT / cfg['input_root']).resolve()
    rp = (Path(cam['video']) if Path(cam['video']).is_absolute() else ROOT / cam['video']).resolve()
    if not rp.is_relative_to(root):
        return None, [], None, [f'media_outside_input_root: {cam["video"]}'], []
    if not rp.is_file():
        return None, [], None, [f'missing_input: video file {cam["video"]}'], []
    if sha256_file(rp) != str(cam['sha256']).lower():
        return None, [], None, [f'sha256_mismatch: {cam["video"]}'], []
    cap = cv2.VideoCapture(str(rp))
    if not cap.isOpened():
        return None, [], None, [f'video_unreadable: {rp.name}'], []
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    except Exception:
        pass
    detector = make_detector()
    roi = cfg['roi'][cid]['xywh']
    dets, raws, size, frame0, written, n = [], [], None, None, 0, 0
    ovdir = outdir / 'overlays' / cid
    while n < params['max_scan_frames'] * params['scan_stride']:
        ok, fr = cap.read()
        if not ok:
            break
        if n % params['scan_stride'] == 0:
            size = (fr.shape[1], fr.shape[0])
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            det = detect_board_roi(gray, roi, cfg['roi']['pad_px'], cfg['roi']['scales'], layout, params, detector)
            d = assemble_det(n, det, layout, params)
            dets.append(d)
            raws.append((n, det))
            if n == 0:
                cs, ids, _ = detector.detectMarkers(gray)
                full = {} if ids is None else {}
                allids = [] if ids is None else [int(v) for v in ids.ravel()]
                x0, y0, x1, y1 = det['roi_full']
                outside, inside_full = {}, []
                for c, v in zip(cs, allids):
                    cen = c.reshape(4, 2).mean(0)
                    if x0 <= cen[0] <= x1 and y0 <= cen[1] <= y1:
                        inside_full.append(v)
                    else:
                        outside[v] = c.reshape(4, 2)
                frame0 = {'roi_xywh': roi, 'roi_padded_full_image_xyxy': det['roi_full'], 'full_frame_ids': allids,
                          'full_frame_ids_inside_roi': sorted(inside_full), 'full_frame_ids_outside_roi': sorted(outside),
                          'board_ids_repeated_outside_roi': sorted(v for v in outside if v in layout),
                          'isolation_note': 'full-frame detection is used only on frame 0 to show wall / background tags; every frame uses ROI detection only',
                          'tags': {int(v): {'corners': t['corners'], 'n_scales': t['n_scales'], 'spread_px': t['spread_px']} for v, t in det['tags'].items()},
                          'dropped': {int(k): v for k, v in det['dropped'].items()}, 'duplicates': det['duplicates'], 'foreign': det['foreign']}
                draw_overlay(fr, det['roi_full'], det, layout, ovdir / 'frame_000000_full.jpg', outside)
                written += 1
            elif d['corners'] is not None and written < params['max_overlays'] and (len(dets) % 97 == 0):
                draw_overlay(fr, det['roi_full'], det, layout, ovdir / f'frame_{n:06d}.jpg')
                written += 1
        n += 1
    cap.release()
    if not dets:
        return None, [], None, ['video_unreadable_or_no_frames'], []
    return size, dets, frame0, [], raws


# ---------- estimation ----------
def compact_frames(frames, keep_corner_idx=(0,)):
    out = []
    for f in frames:
        g = {k: f.get(k) for k in ('frame_index', 'status', 'reason', 'ids', 'tag_side_px', 'rms_px', 'ambiguity_ratio', 'dev_rot_deg', 'dev_trans_m')}
        if f.get('frame_index') in keep_corner_idx:
            g['corners'] = f.get('corners')
        out.append(g)
    return out


def candidate_pose(est):
    """(T_cam_from_board, kind) of the best available pose for comparison: usable -> 'usable_gates'; pixel-gate failure -> 'rejected_candidate'."""
    if est.get('usable') and est.get('T_cam_from_tag'):
        return est['T_cam_from_tag'], 'gates_passed'
    if est.get('rejected_candidate'):
        return est['rejected_candidate']['T_cam_from_tag'], 'rejected_candidate'
    return None, None


def camera_stage(cid, cam, cfg, params, layout, K, D, outdir):
    size, dets, frame0, why, raws = scan_camera(cid, cam, cfg, params, layout, outdir)
    entry = {'camera': cid, 'size': list(size) if size else None, 'status': 'rejected', 'usable': False, 'reasons': list(why), 'frame0': None,
             'T_cam_from_board': None, 'candidate': {'T_cam_from_board': None, 'kind': None, 'frame0_T_cam_from_board': None}, 'counts': {}, 'pixel': stats([]),
             'frames': [], 'media_sha256': [str(cam['sha256']).lower()] if not why or not any(w.startswith('sha256') for w in why) else []}
    if why:
        return entry
    if list(size) != list(cam['expected_resolution']):
        entry['reasons'] = [f'resolution_mismatch stored={list(size)} expected={cam["expected_resolution"]}']
        return entry
    est = X.estimate_camera(dets, K, D, cfg['board']['black_border_side_m'], params, solver=solve_board_det)
    f0 = est['frames'][0] if est['frames'] and est['frames'][0]['frame_index'] == 0 else None
    f0_T = None
    f0pose = None
    if dets and dets[0]['corners'] is not None:
        _, f0pose = solve_board_det(dets[0], K, D, params)
        if f0pose is not None:
            f0_T = X.T_of(f0pose['R'], f0pose['t']).tolist()
    cons = est.get('consensus')
    T_c, kind = candidate_pose(est)
    if T_c is None and cons:
        T_c, kind = cons['T_cam_from_tag'], 'rejected_candidate'
    diag = None
    if T_c is None or f0_T is None:
        # clearly labelled diagnostic: ONLY the quad-area gate is relaxed (formal gates untouched, formal T stays null)
        Pd = {**params, 'min_quad_area_px': DIAG_MIN_QUAD_AREA_PX}
        ddets = [assemble_det(i, r, layout, Pd) for i, r in raws]
        dest = X.estimate_camera(ddets, K, D, cfg['board']['black_border_side_m'], Pd, solver=solve_board_det)
        diag = {'relaxed': {'min_quad_area_px': DIAG_MIN_QUAD_AREA_PX, 'formal_value': params['min_quad_area_px']}, 'status': dest['status'],
                'reasons': dest['reasons'], 'counts': dest['counts'], 'pixel': dest['pixel']}
        if T_c is None:
            T_d, k_d = candidate_pose(dest)
            if T_d is None and dest.get('consensus'):
                T_d, k_d = dest['consensus']['T_cam_from_tag'], 'rejected_candidate'
            if T_d is not None:
                T_c, kind = T_d, 'diagnostic_relaxed_area_gate' if k_d == 'gates_passed' else 'rejected_candidate_relaxed_area_gate'
        if f0_T is None and ddets and ddets[0]['corners'] is not None:
            _, p0 = solve_board_det(ddets[0], K, D, Pd)
            if p0 is not None:
                f0_T = X.T_of(p0['R'], p0['t']).tolist()
                diag['frame0_from_relaxed_gate'] = True
    det_n = sum(1 for d in dets if d['corners'] is not None)
    rej = {}
    for f in est['frames']:
        if f['status'] == 'rejected':
            k = (f['reason'] or 'unknown').split(':')[0].split(' ')[0]
            rej[k] = rej.get(k, 0) + 1
    sides = [v for d in dets if d['corners'] is not None for v in d['tag_sides_px'].values()]
    ids_count = {}
    for d in dets:
        for v in (d.get('ids') or []):
            ids_count[str(v)] = ids_count.get(str(v), 0) + 1
    entry.update({'status': est['status'], 'usable': est['usable'], 'reasons': est['reasons'], 'pixel': est['pixel'], 'consensus': est['consensus'],
                  'T_cam_from_board': est['T_cam_from_tag'], 'candidate': {'T_cam_from_board': T_c, 'kind': kind, 'frame0_T_cam_from_board': f0_T, 'diagnostic_relaxed_pass': diag},
                  'counts': {**est['counts'], 'frames_with_board_detection': det_n, 'rejected_by_reason': rej, 'frames_per_tag_id': ids_count},
                  'tag_side_px': stats(sides) if sides else {'n': 0, 'median_px': None, 'p95_px': None, 'rms_px': None, 'reason': 'no board detection'},
                  'frames': compact_frames(est['frames']),
                  'frame0': {**(frame0 or {}), 'frame_row': None if f0 is None else {k: f0.get(k) for k in ('status', 'reason', 'ids', 'tag_side_px', 'rms_px', 'ambiguity_ratio')},
                             'T_cam_from_board': f0_T, 'T_semantics': 'single-frame pose (frame 0 only), same gates; diagnostic'}})
    return entry


# ---------- intrinsics gate ----------
def intrinsics_gate(cfg):
    ic, out = cfg['intrinsics'], {}
    limits = {}
    for cid in CAMS:
        cam = cfg['cameras'][cid]
        pseudo = {'intrinsics_report': ic['report'], 'intrinsics_report_sha256': ic['report_sha256'], 'device': cam['device'], 'camera_mode': cam['camera_mode'],
                  'expected_resolution': cam['expected_resolution'], 'stream_reference': cam['stream_reference']}
        r = X.check_intrinsics(cid, pseudo, 'real', ROOT)
        if r['passed'] or r['report_sha256']:
            p = Path(ic['report'])
            p = p if p.is_absolute() else ROOT / p
            try:
                rep = json.loads(p.read_text(encoding='utf-8'))
                b = (rep.get('cameras') or {}).get(cid, {}).get('binding') or {}
                sv = (b.get('scene_video') or {})
                lim = {'stream_scope': b.get('stream_scope'), 'future_stream_verified': b.get('future_stream_verified'), 'mount_id': b.get('mount_id'),
                       'mount_id_role': b.get('mount_id_role'), 'scene_video_sha256': sv.get('sha256'), 'camera_mode': b.get('camera_mode'),
                       'report_claims': (rep.get('cameras') or {}).get(cid, {}).get('claims')}
                limits[cid] = lim
                if r['passed']:
                    why = []
                    if lim['stream_scope'] != 'recorded_scene' or lim['future_stream_verified'] is not False or lim['mount_id_role'] != 'session_label_correlation_only':
                        why.append(f'intrinsics_scope_not_recorded_scene: scope={lim["stream_scope"]!r} future_stream_verified={lim["future_stream_verified"]!r} '
                                   f'mount_id_role={lim["mount_id_role"]!r}')
                    if str(sv.get('sha256') or '').lower() != str(cam['sha256']).lower():
                        why.append('scene_video_sha256_mismatch: the AIO-273 report was not bound to this recording')
                    if why:
                        r.update({'status': 'rejected', 'passed': False, 'reasons': r['reasons'] + why, 'K': None, 'D': None})
            except (OSError, json.JSONDecodeError):
                pass
        out[cid] = r
    ok = all(out[c]['passed'] for c in CAMS)
    return {'status': 'passed' if ok else 'rejected', 'passed': ok, 'cameras': out, 'limits': limits,
            'report': ic['report'], 'report_sha256_declared': ic['report_sha256'],
            'note': 'K/D are read from the SHA-bound AIO-273 report only; never rewritten, never taken from external left.json/right.json'}


# ---------- external comparison ----------
def rot_diff(Ra, Rb):
    return X.rot_angle_deg(Ra.T @ Rb)


def compare_T_left_from_right(T_rl_ours, T_ext_left_from_right):
    """ours is T_right_from_left (X_right = T X_left); the external matrix maps Right -> Left, so invert ours first."""
    ours = X.T_inv(np.asarray(T_rl_ours, float))
    ext = np.asarray(T_ext_left_from_right, float)
    to, te = ours[:3, 3], ext[:3, 3]
    return {'compared_matrix': 'T_left_from_right (ours = inverse of T_right_from_left)', 'rotation_diff_deg': rot_diff(ours[:3, :3], ext[:3, :3]),
            'translation_diff_m': float(np.linalg.norm(to - te)), 'baseline_ours_m': float(np.linalg.norm(to)), 'baseline_external_m': float(np.linalg.norm(te)),
            'baseline_diff_m': float(np.linalg.norm(to) - np.linalg.norm(te)),
            'ours_translation_m': to.tolist(), 'external_translation_m': te.tolist()}


def external_checks(doc):
    """Internal consistency of the external phone_positions.json (read only)."""
    out = {}
    try:
        TL, TR = np.array(doc['left']['T_board_phone'], float), np.array(doc['right']['T_board_phone'], float)
        T_lr = np.array(doc['T_left_right'], float)
        chain = X.T_inv(TL) @ TR
        orth = {n: float(np.abs(M[:3, :3] @ M[:3, :3].T - np.eye(3)).max()) for n, M in (('left', TL), ('right', TR), ('T_left_right', T_lr))}
        out = {'T_left_right_maps': 'Right -> Left (T_left_from_right) per the issue statement; checked against inv(T_board_left) @ T_board_right',
               'chain_rotation_diff_deg': rot_diff(chain[:3, :3], T_lr[:3, :3]), 'chain_translation_diff_m': float(np.linalg.norm(chain[:3, 3] - T_lr[:3, 3])),
               'rotation_orthonormality_max_abs': orth, 'det_R': {n: float(np.linalg.det(M[:3, :3])) for n, M in (('left', TL), ('right', TR), ('T_left_right', T_lr))},
               'baseline_from_T_left_right_m': float(np.linalg.norm(T_lr[:3, 3])), 'baseline_declared_m': doc.get('baseline_m'),
               'position_board_matches_T_board_phone_translation': {'left': float(np.linalg.norm(np.array(doc['left']['position_board_m']) - TL[:3, 3])),
                                                                     'right': float(np.linalg.norm(np.array(doc['right']['position_board_m']) - TR[:3, 3]))},
               'optical_axis_toward_board_origin_dot': {'left': float(np.dot(-TL[:3, 3] / np.linalg.norm(TL[:3, 3]), TL[:3, 2])),
                                                        'right': float(np.dot(-TR[:3, 3] / np.linalg.norm(TR[:3, 3]), TR[:3, 2]))},
               'phone_frame_assumption': 'phone frame treated as OpenCV camera frame (z forward) only because the optical axis points at the board origin; not confirmed by the source',
               'board_origin_and_corners': 'unconfirmed: the JSON states pose_convention opencv_board_xright_yup_zout and tag_size/gap/ids but not the origin position; '
                                           'tag corner order in tag_corners_px matches TL,TR,BR,BL only as far as frame-0 comparison shows',
               'origin_confirmed': False}
        out['consistent'] = bool(out['chain_rotation_diff_deg'] < 0.5 and out['chain_translation_diff_m'] < 0.01)
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as e:
        out = {'consistent': None, 'error': f'external_json_unreadable: {e}'}
    return out


def frame0_corner_compare(cams, doc):
    out = {}
    for cid in CAMS:
        f0 = (cams[cid].get('frame0') or {})
        ours = {str(k): v for k, v in (f0.get('tags') or {}).items()}
        ext = ((doc.get(cid) or {}).get('tag_corners_px')) or {}
        rows = {}
        for k in sorted(set(ours) | set(ext)):
            if k in ours and k in ext:
                dd = np.linalg.norm(np.array(ours[k]['corners'], float) - np.array(ext[k], float), axis=1)
                rows[k] = {'corner_diff_px': dd.tolist(), 'mean_px': float(dd.mean()), 'max_px': float(dd.max())}
            else:
                rows[k] = {'only_in': 'external' if k in ext else 'ours', 'corner_diff_px': None}
        out[cid] = {'ours_ids': sorted(int(v) for v in ours), 'external_ids': sorted(int(v) for v in ext), 'per_id': rows,
                    'note': 'external corners are read only here, after our own detection; not a pipeline input'}
    return out


def combined_kind(kinds):
    if any('relaxed' in (k or '') for k in kinds):
        return 'diagnostic_only_relaxed_area_gate' if all(k in ('gates_passed', 'diagnostic_relaxed_area_gate') for k in kinds) else 'rejected_candidate_relaxed_area_gate'
    return 'diagnostic_only' if all(k == 'gates_passed' for k in kinds) else 'rejected_candidate'


def build_comparison(cams, cfg, ext_doc, ext_sha):
    out = {'phone_positions_sha256': ext_sha, 'phone_positions_sha256_declared': cfg['external_reference']['phone_positions_sha256'],
           'external_internal_checks': external_checks(ext_doc), 'frame0_corners': frame0_corner_compare(cams, ext_doc),
           'board_camera_position_compared': False,
           'board_camera_position_note': 'not compared: external board origin is unconfirmed; the external camera height is never used to pass the floor tiles',
           'external_baseline_m': ext_doc.get('baseline_m')}
    # per-camera board-axes check: the rotation of the camera relative to the board axes does not depend on where the board origin is
    rot = {}
    for cid, k in (('left', 'left'), ('right', 'right')):
        ext_T = (ext_doc.get(k) or {}).get('T_board_phone')
        row = {}
        for label, T in (('multi_frame', cams[cid]['candidate']['T_cam_from_board']), ('frame0', cams[cid]['candidate']['frame0_T_cam_from_board'])):
            if T is None or ext_T is None:
                row[label] = {'rotation_diff_deg': None, 'reason': 'no own pose for this camera' if T is None else 'external pose missing'}
            else:
                Re = np.array(ext_T, float)[:3, :3].T                  # external T_board_phone maps phone -> board, so R_cam_from_board = R^T
                row[label] = {'rotation_diff_deg': rot_diff(np.array(T, float)[:3, :3], Re), 'candidate_kind': cams[cid]['candidate']['kind'],
                              'note': 'rotation only (independent of the unconfirmed board origin); phone frame assumed OpenCV'}
        rot[cid] = row
    out['single_camera_rotation_vs_external'] = rot
    for key, picker in (('multi_frame', lambda c: c['candidate']['T_cam_from_board']), ('frame0', lambda c: c['candidate']['frame0_T_cam_from_board'])):
        tl, tr = picker(cams['left']), picker(cams['right'])
        if tl is None or tr is None:
            out[key] = {'compared': False, 'difference': None, 'reason': 'no candidate pose from our own detection for both cameras (difference null; external pose not substituted)'}
            continue
        comb = X.combine_extrinsics(tl, tr)
        if comb is None:
            out[key] = {'compared': False, 'difference': None, 'reason': 'extrinsics_not_a_rigid_transform'}
            continue
        kinds = [cams[c]['candidate']['kind'] for c in CAMS]
        out[key] = {'compared': True, 'candidate_kind': combined_kind(kinds) if key == 'multi_frame' else 'diagnostic_only_frame0_single_frame',
                    'T_right_from_left_candidate': comb['T_right_from_left'], 'baseline_candidate_m': comb['baseline_m'], 'rotation_candidate_deg': comb['rotation_deg'],
                    'difference': compare_T_left_from_right(comb['T_right_from_left'], ext_doc['T_left_right']),
                    'formal': False, 'frame_label': FRAME_LABEL}
    return out


# ---------- tiles ----------
def tiles_stage(cfg, upstream_ok, upstream_reasons, poses=None, intr=None, points=None):
    """Floor-tile check. The board is on a table: never coplanar. Needs a sourced board-to-floor plane relation and independent tile points."""
    t = cfg['tile']
    rel = t.get('plane_relation') or {}
    miss = []
    if not rel.get('kind'):
        miss.append('board_to_floor_plane_relation (measured z of the floor in the board frame + measurement_source; the board is on a tabletop)')
    if not t.get('annotations'):
        miss.append('independent_tile_correspondences (stage14-tile-points/1, anchors + holdout + both cameras, source SHA, pitch 0.60 m)')
    z_plane, why = None, []
    if rel.get('kind') == 'coplanar':
        why.append('coplanar_forbidden: the board is on a table; it cannot be declared coplanar with the floor')
    elif rel.get('kind') == 'parallel_offset':
        z = rel.get('z_floor_in_board_m')
        if not isinstance(z, (int, float)) or isinstance(z, bool) or not math.isfinite(z) or not rel.get('measurement_source'):
            why.append('plane_relation_unsourced: parallel_offset needs a finite z_floor_in_board_m and measurement_source')
        else:
            z_plane = float(z)
    elif rel.get('kind'):
        why.append(f'plane_relation_unknown: {rel.get("kind")!r}')
    base = {**X.empty_tiles([]), 'declared_missing': miss, 'frame_label': FRAME_LABEL}
    if not upstream_ok:
        return {**base, 'status': 'not_run', 'reasons': ['blocked_by_upstream (order: intrinsics -> extrinsics -> tiles)'] + upstream_reasons + why +
                [f'missing_input: {m}' for m in miss]}
    if miss or why:
        return {**base, 'status': 'missing_input' if miss and not why else 'rejected', 'reasons': why + [f'missing_input: {m}' for m in miss]}
    res = X.evaluate_tiles(points, poses, intr, None, z_plane, {**X.TILE_DEFAULTS, **cfg['tile_params']})
    res['z_floor_in_board_m'] = z_plane
    return {**base, **res}


# ---------- config ----------
def _no_constant(c):
    raise ValueError(f'non-finite JSON constant {c}')


def finite_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load_config(path: Path) -> dict:
    try:
        cfg = json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=_no_constant)
    except (OSError, ValueError) as e:
        raise StageError(f'config unreadable: {e}')
    return validate_config(cfg)


def validate_config(cfg):
    def bad(m):
        raise StageError(f'config: {m}')
    if not isinstance(cfg, dict) or cfg.get('schema') != CONFIG_SCHEMA:
        bad(f'schema must be {CONFIG_SCHEMA}')
    for forbidden in ('K', 'D', 'reuse_from'):
        if forbidden in cfg or any(forbidden in (cfg.get('cameras') or {}).get(c, {}) for c in CAMS):
            bad(f'{forbidden} is not allowed: K/D come only from the SHA-bound intrinsics report')
    for k in ('input_root', 'intrinsics', 'board', 'roi', 'params', 'tile', 'tile_params', 'external_reference', 'cameras'):
        if k not in cfg:
            bad(f'missing key {k}')
    b = cfg['board']
    for k, v in FIXED_BOARD.items():
        if b.get(k) != v:
            bad(f'board.{k} must be {v}')
    for k in ('black_border_side_m', 'gap_x_m', 'gap_y_m'):
        if not finite_num(b.get(k)) or b[k] <= 0:
            bad(f'board.{k} must be a finite positive number')
    if not isinstance(b.get('owner_measured'), bool) or not b.get('measurement_source'):
        bad('board.owner_measured (bool) and board.measurement_source are required')
    pr = cfg['params']
    scales = cfg['roi'].get('scales')
    if not (isinstance(scales, list) and scales and all(isinstance(s, int) and not isinstance(s, bool) and 1 <= s <= 8 for s in scales)):
        bad('roi.scales must be a list of ints 1..8')
    if not (isinstance(cfg['roi'].get('pad_px'), int) and 0 <= cfg['roi']['pad_px'] <= 200):
        bad('roi.pad_px must be an int 0..200')
    for cid in CAMS:
        r = cfg['roi'].get(cid, {}).get('xywh')
        if not (isinstance(r, list) and len(r) == 4 and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in r) and r[2] > 0 and r[3] > 0):
            bad(f'roi.{cid}.xywh must be 4 ints with positive w,h')
        if not cfg['roi'][cid].get('source'):
            bad(f'roi.{cid}.source is required')
    for k, v in pr.items():
        if k in TIGHTEN_MAX:
            if not finite_num(v) or not (0 < v <= TIGHTEN_MAX[k]):
                bad(f'params.{k} may only be tightened (0 < v <= {TIGHTEN_MAX[k]})')
        elif k in TIGHTEN_MIN:
            if not finite_num(v) or v < TIGHTEN_MIN[k] or (k == 'min_accepted_frames' and not isinstance(v, int)):
                bad(f'params.{k} may only be tightened (>= {TIGHTEN_MIN[k]})')
        elif k in OTHER_PARAMS:
            if not isinstance(v, int) or isinstance(v, bool):
                bad(f'params.{k} must be an int')
        else:
            bad(f'params.{k} unknown (no unchecked overrides)')
    if not (1 <= pr.get('scan_stride', 3) <= 60 and 1 <= pr.get('max_scan_frames', 2000) <= 2000 and 2 <= pr.get('min_tags_per_frame', 2) <= 4
            and 2 <= pr.get('min_scales_per_tag', 2) <= len(scales) and 0 <= pr.get('max_overlays', 10) <= 40):
        bad('params out of range (scan_stride 1..60, max_scan_frames 1..2000, min_tags_per_frame 2..4, min_scales_per_tag 2..#scales, max_overlays 0..40)')
    tp = cfg['tile_params']
    if set(tp) - {'pitch_m', 'point_max_error_m'} or tp.get('pitch_m') != 0.6 or not finite_num(tp.get('point_max_error_m')) or not (0 < tp['point_max_error_m'] <= 0.05):
        bad('tile_params: pitch_m fixed 0.6, point_max_error_m 0 < v <= 0.05, no other keys')
    for cid in CAMS:
        c = cfg['cameras'].get(cid) or {}
        for k in ('device', 'video', 'sha256', 'camera_mode', 'expected_resolution', 'mount_id', 'stream_reference'):
            if not c.get(k):
                bad(f'cameras.{cid}.{k} missing')
    return cfg


def merged_params(cfg):
    return {**X.DEFAULTS, **cfg['params']}


# ---------- orchestration ----------
def evaluate(cfg, outdir: Path):
    P = merged_params(cfg)
    b = cfg['board']
    layout = board_layout(b['ids'], b['black_border_side_m'], b['gap_x_m'], b['gap_y_m'])
    ig = intrinsics_gate(cfg)
    ext_path = Path(cfg['external_reference']['phone_positions'])
    ext_path = ext_path if ext_path.is_absolute() else ROOT / ext_path
    ext_sha = sha256_file(ext_path) if ext_path.is_file() else None
    ext_doc = json.loads(ext_path.read_text(encoding='utf-8')) if ext_path.is_file() else {}
    size_reason = None if b['owner_measured'] else (
        'tag_size_not_owner_measured: 70/14 mm are external JSON config + image inference, not a measurement (non-empty measurement_source does not count); '
        'metric scale and 5 cm are not claimed')
    stages = {'intrinsics_gate': ig}
    missing = []
    if not ig['passed']:
        ex = {'status': 'not_run', 'usable': False, 'reasons': ['blocked_by_intrinsics_gate'] + [f'{c}: {r}' for c in CAMS for r in ig['cameras'][c]['reasons']],
              'cameras': {}, 'T_right_from_left': None, 'T_left_from_right': None, 'candidate': None}
        cams = None
    else:
        cams = {}
        for cid in CAMS:
            K, D = np.array(ig['cameras'][cid]['K']), np.array(ig['cameras'][cid]['D'])
            cams[cid] = camera_stage(cid, cfg['cameras'][cid], cfg, P, layout, K, D, outdir)
        both = all(cams[c]['usable'] for c in CAMS)
        reasons = [f'{c}: {r}' for c in CAMS for r in cams[c]['reasons']]
        if size_reason:
            reasons.append(size_reason)
        ex = {'status': 'rejected', 'usable': False, 'reasons': reasons, 'cameras': cams, 'T_right_from_left': None, 'T_left_from_right': None, 'candidate': None,
              'pixel_gates_passed_both_cameras': both, 'size_gate': {'owner_measured': b['owner_measured'], 'reason': size_reason}}
        tl = [cams[c]['candidate']['T_cam_from_board'] for c in CAMS]
        if tl[0] is not None and tl[1] is not None:
            comb = X.combine_extrinsics(tl[0], tl[1])
            if comb:
                kind = combined_kind([cams[c]['candidate']['kind'] for c in CAMS])
                ex['candidate'] = {'kind': kind, 'formal': False, 'T_right_from_left': comb['T_right_from_left'], 'T_left_from_right': comb['T_left_from_right'],
                                   'baseline_m': comb['baseline_m'], 'rotation_deg': comb['rotation_deg'], 'convention': comb['convention'],
                                   'scale_assumption': f'board side {b["black_border_side_m"]} m is an external-config assumption: baseline/translation are NOT metric',
                                   'frame_label': FRAME_LABEL}
        if both and b['owner_measured']:
            comb = X.combine_extrinsics(cams['left']['T_cam_from_board'], cams['right']['T_cam_from_board'])
            if comb is None:
                ex['reasons'].append('extrinsics_not_a_rigid_transform')
            else:
                ex.update({'status': 'usable', 'usable': True, 'reasons': [], 'T_right_from_left': comb['T_right_from_left'], 'T_left_from_right': comb['T_left_from_right'],
                           'baseline_m': comb['baseline_m'], 'rotation_deg': comb['rotation_deg'], 'convention': comb['convention'], 'frame_label': FRAME_LABEL})
    stages['extrinsics'] = ex
    if cams is not None:
        stages['external_comparison'] = build_comparison(cams, cfg, ext_doc, ext_sha)
    else:
        stages['external_comparison'] = {'compared': False, 'difference': None, 'phone_positions_sha256': ext_sha,
                                         'reason': 'intrinsics gate failed: no own pose; external pose not substituted',
                                         'external_internal_checks': external_checks(ext_doc)}
    up_ok = bool(ig['passed'] and ex['usable'])
    poses = intr = pts = None
    if up_ok and cfg['tile'].get('annotations'):
        ap = Path(cfg['tile']['annotations'])
        ap = ap if ap.is_absolute() else ROOT / ap
        if ap.is_file():
            pts, why = X.load_annotations(ap, cfg['tile'].get('annotations_sha256'), {c: set(ex['cameras'][c]['media_sha256']) for c in CAMS},
                                          {c: ex['cameras'][c]['size'] for c in CAMS})
            if why:
                stages['tiles'] = {**X.empty_tiles(['annotation_invalid'] + why), 'declared_missing': []}
            else:
                poses = {c: (np.array(ex['cameras'][c]['T_cam_from_board'])[:3, :3], np.array(ex['cameras'][c]['T_cam_from_board'])[:3, 3]) for c in CAMS}
                intr = {c: (np.array(ig['cameras'][c]['K']), np.array(ig['cameras'][c]['D'])) for c in CAMS}
    if 'tiles' not in stages:
        stages['tiles'] = tiles_stage(cfg, up_ok, [] if up_ok else ['intrinsics/extrinsics not formally passed'] + ex['reasons'][:6], poses, intr, pts)
    missing = list(stages['tiles'].get('declared_missing') or [])
    if not b['owner_measured']:
        missing.insert(0, 'owner_measured_tag_black_border_side_m (physical measurement of the printed board; 70/14 mm are external config)')
    return {'stages': stages, 'missing': missing}


def build_result(cfg, ev, config_path):
    st = ev['stages']
    ex, tl, ig = st['extrinsics'], st['tiles'], st['intrinsics_gate']
    status = {'intrinsics_gate_passed': bool(ig['passed']), 'extrinsics_usable': bool(ex.get('usable')), 'tiles_check_passed': bool(tl['passed']),
              'real_material_verified': bool(ig['passed'] and ex.get('usable') and tl['passed']),
              'metric_calibration_passed': False, 'world_transform_enabled': False, 'physical_stop': 'mock'}
    lim = ig.get('limits') or {}
    return {'schema': SCHEMA, 'ticket': 'AIO-274', 'mode': 'real', 'head': git_head(), 'versions': versions(), 'frame_label': FRAME_LABEL,
            'world_transform_enabled': False, 'metric_calibration_passed': False, 'physical_stop': 'mock',
            'meaning': 'tabletop-board extrinsics diagnostic for one recorded scene: pixel / consistency gates and external comparison; no world transform, no metric scale, no 5 cm claim, '
                       'poses are in the board (marker) frame and not connected to the robot arm',
            'config': str(config_path), 'status': status,
            'claims': {'future_stream_verified': False, 'fixed_mount_measured': False, 'metric_5cm_validated': False, 'scale_source': 'external JSON config + image inference (not measured)'},
            'scope_limits': {c: {k: lim.get(c, {}).get(k) for k in ('stream_scope', 'future_stream_verified', 'mount_id', 'mount_id_role')} for c in CAMS},
            'board': {**{k: v for k, v in cfg['board'].items()}, 'frame': 'origin=board centre, x right, y up, z out toward viewer; corner order TL,TR,BR,BL per tag; '
                      'visible face = +z side (facing gate: board z axis must point toward the camera); planar IPPE ambiguity gate ratio >= 2',
                      'layout_m': {str(k): v.tolist() for k, v in board_layout(cfg['board']['ids'], cfg['board']['black_border_side_m'], cfg['board']['gap_x_m'],
                                                                              cfg['board']['gap_y_m']).items()}},
            'roi': cfg['roi'], 'params': merged_params(cfg), 'stages': st, 'missing': ev['missing']}


def run_real(config_path: Path, output_dir: Path) -> int:
    cfg = load_config(config_path)
    out = prepare_output(output_dir)
    ev = evaluate(cfg, out)
    res = build_result(cfg, ev, config_path)
    write_json(out / 'result.json', res)
    inputs = {'config': sha256_file(config_path), 'tool': sha256_file(Path(__file__)), 'intrinsics_report': cfg['intrinsics']['report_sha256'],
              'phone_positions': cfg['external_reference']['phone_positions_sha256']}
    for cid in CAMS:
        inputs[f'video:{cid}'] = cfg['cameras'][cid]['sha256']
    write_json(out / 'manifest.json', X.build_manifest(out, inputs))
    cmp_ = res['stages']['external_comparison']
    print(json.dumps({'artifact_complete': True, 'mode': 'real', 'stage_status': {k: v.get('status') for k, v in res['stages'].items() if k != 'external_comparison'},
                      'extrinsics_usable': res['status']['extrinsics_usable'], 'tiles_check_passed': res['status']['tiles_check_passed'],
                      'metric_calibration_passed': False, 'world_transform_enabled': False}, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', required=True, type=Path)
    ap.add_argument('--output-dir', required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        return run_real(a.config, a.output_dir)
    except StageError as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
