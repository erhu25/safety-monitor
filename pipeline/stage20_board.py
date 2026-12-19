"""Stage 20 board calibration helper (AIO-303): T_base_phone recomputed from the AprilTag board seen in THIS run's frames.

The fixed board (2x2 tag36h11, ids 0-3, 70 mm, T_base_board never changed) is found in the recorded frames of each phone; every tag keeps its
own place in the board frame (a single tag is placed by its id, the board origin is never an arbitrary tag origin). Several tag groups with
the same ids can be in view (door sticker, stool, wall ...): nothing is guessed. Without an explicit selection a camera with more than one
candidate board is refused with the candidate list; the operator selects tag ids (--tags) and / or a pixel region (--roi). The existing
quality gates (stage 14 / 16 values) stay: reprojection corner residual, planar-pose ambiguity, quad shape. Nothing is relaxed here.
T_base_phone = T_base_board @ T_board_phone; T_board_phone = inverse of the OpenCV pose of the board in the phone camera.
"""
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

import stage14_extrinsics_tiles as X
import stage16_board_extrinsics as B16
import stage21_orientation as OR

BOARD_IDS = (0, 1, 2, 3)
SCHEMA = 'stage20-live/1/board-pose'
CLUSTER_SIDES = 2.5          # tag centres closer than this many tag sides (mean of the two) are one board group; same-board neighbours are 1.2-1.7 sides apart
PARAMS = {**X.DEFAULTS}      # quality gates exactly as the stage 14 / 16 tools (frame_max_corner_px 8, ambiguity_ratio_min 2, min_quad_area_px 400, ...)
DEFAULT_FRAMES = 60          # frames examined; the stage 16 gate needs >= min_accepted_frames (10) accepted ones


class BoardError(Exception):
    pass


def parse_ids(text):
    """'0,1,2,3' -> sorted unique ids. Rejects anything that is not an id of this board (no silent drop)."""
    try:
        ids = sorted({int(x) for x in str(text).replace(' ', '').split(',') if x != ''})
    except ValueError:
        raise BoardError(f'tag ids must be integers separated by commas, got {text!r}')
    if not ids:
        raise BoardError('tag ids: empty list')
    bad = [i for i in ids if i not in BOARD_IDS]
    if bad:
        raise BoardError(f'tag ids {bad} are not on this board (valid ids: 0,1,2,3)')
    missing = [i for i in BOARD_IDS if i not in ids]
    if missing:      # AIO-306: the board is only accepted with all four tags
        raise BoardError(f'--tags must be exactly 0,1,2,3 (all four board tags are required); missing {missing}')
    return ids


def parse_roi(text):
    try:
        v = [float(x) for x in str(text).replace(' ', '').split(',')]
    except ValueError:
        raise BoardError(f'roi must be x,y,w,h in pixels, got {text!r}')
    if len(v) != 4 or not all(math.isfinite(x) for x in v) or v[2] <= 0 or v[3] <= 0 or v[0] < 0 or v[1] < 0:
        raise BoardError(f'roi must be 4 finite numbers x,y,w,h with w,h > 0 and x,y >= 0, got {text!r}')
    return v


def parse_selector(items, parser, what):
    """['left=0,1,2,3', ...] -> {'left': parsed}. Camera names are checked by the caller."""
    out = {}
    for it in items or []:
        cam, sep, val = str(it).partition('=')
        if not sep or cam not in ('left', 'right'):
            raise BoardError(f'{what}: use left=<value> or right=<value>, got {it!r}')
        if cam in out:
            raise BoardError(f'{what}: {cam} given twice')
        out[cam] = parser(val)
    return out


# ---------------------------------------------------------------- frames
def frame_rows(index_path):
    rows = []
    for line in Path(index_path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get('type') == 'frame':
                rows.append(r)
    return rows


def read_jpeg(blob, row, rotation_deg=0):
    with open(blob, 'rb') as fh:
        fh.seek(row['offset'])
        data = fh.read(row['size'])
    try:
        img = OR.decode(data, rotation_deg)       # AIO-311: upright picture; 0 = unchanged
    except OR.OrientationError as e:
        raise BoardError(str(e))
    if img is None:
        raise BoardError(f"frame seq {row['seq']}: JPEG does not decode")
    return img


def pick_rows(rows, n):
    """n frames spread evenly over the recording (first and last included)."""
    if len(rows) <= n:
        return list(rows)
    return [rows[round(i * (len(rows) - 1) / (n - 1))] for i in range(n)]


# ---------------------------------------------------------------- detection and candidates
def tag_side(c):
    return B16.tag_side_px(c)


def detect_all(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = B16.make_detector().detectMarkers(gray)
    out = []
    for c, i in zip(corners or [], [] if ids is None else ids.reshape(-1)):
        c = np.asarray(c, np.float64).reshape(4, 2)
        out.append({'id': int(i), 'corners': c, 'centre': c.mean(0), 'side_px': tag_side(c)})
    return out


def probe_roi(img, roi, scales=(1, 2, 3), pad=30):
    """DIAGNOSTIC ONLY (never used for a pose): detect again on the padded ROI crop at several up-scales, to tell the operator whether a re-detection
    inside the ROI could find tags the full-frame detector missed. -> {'ids': sorted ids seen at any scale, 'by_scale': {scale: n tags}}."""
    x, y, w, h = roi
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    crop = g[max(0, int(y - pad)):min(H, int(y + h + pad)), max(0, int(x - pad)):min(W, int(x + w + pad))]
    det, ids_all, by = B16.make_detector(), set(), {}
    for s in scales:
        im = crop if s == 1 else cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        _, ids, _ = det.detectMarkers(im)
        got = [] if ids is None else [int(v) for v in ids.reshape(-1)]
        by[str(s)] = len(got)
        ids_all |= set(got)
    return {'ids': sorted(ids_all), 'by_scale': by}


def cluster(tags):
    """Single-linkage groups of tags whose centres are within CLUSTER_SIDES tag sides of each other."""
    n = len(tags)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            lim = CLUSTER_SIDES * 0.5 * (tags[i]['side_px'] + tags[j]['side_px'])
            if np.linalg.norm(tags[i]['centre'] - tags[j]['centre']) <= lim:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(tags[i])
    return sorted(groups.values(), key=lambda g: (-len(g), min(t['centre'][0] for t in g)))


def describe(group, k=None):
    ids = sorted(t['id'] for t in group)
    pts = np.vstack([t['corners'] for t in group])
    return {'candidate': k, 'ids': ids, 'duplicate_ids': sorted({i for i in ids if ids.count(i) > 1}),
            'centre_px': [round(float(x), 1) for x in pts.mean(0)], 'bbox_xywh_px': [round(float(v), 1) for v in (*pts.min(0), *(pts.max(0) - pts.min(0)))],
            'tag_side_px': {str(t['id']): round(t['side_px'], 2) for t in sorted(group, key=lambda t: t['id'])},
            'corners_px': {str(t['id']): np.round(t['corners'], 2).tolist() for t in sorted(group, key=lambda t: t['id'])}}


def resolve(tags, tags_sel=None, roi=None):
    """-> dict(status, group (list of tags) or None, candidates [...], excluded [...], reason, mode).
    status: 'selected' | 'ambiguous' | 'incomplete' | 'none'. Foreign ids (not 0-3) never count as a board candidate."""
    board = [t for t in tags if t['id'] in BOARD_IDS]
    foreign = [t for t in tags if t['id'] not in BOARD_IDS]
    excl = [{'id': t['id'], 'centre_px': [round(float(x), 1) for x in t['centre']], 'why': 'id_not_on_board'} for t in foreign]
    mode = 'auto_single_candidate'
    pool = board
    if roi is not None:
        x, y, w, h = roi
        inside = [t for t in pool if x <= t['centre'][0] <= x + w and y <= t['centre'][1] <= y + h]
        excl += [{'id': t['id'], 'centre_px': [round(float(v), 1) for v in t['centre']], 'why': 'outside_roi'} for t in pool if not any(t is u for u in inside)]
        pool, mode = inside, 'roi'
    if tags_sel is not None:
        keep = [t for t in pool if t['id'] in tags_sel]
        excl += [{'id': t['id'], 'centre_px': [round(float(v), 1) for v in t['centre']], 'why': 'id_not_selected'} for t in pool if not any(t is u for u in keep)]
        pool, mode = keep, ('roi+tags' if roi is not None else 'tags')
    groups = cluster(pool)
    cands = [describe(g, k) for k, g in enumerate(groups)]
    if not groups:
        return {'status': 'none', 'group': None, 'candidates': cands, 'excluded': excl, 'mode': mode,
                'reason': 'no_board_tag_in_selection' if (board and (roi is not None or tags_sel is not None)) else 'no_board_tag_detected'}
    if len(groups) > 1:
        return {'status': 'ambiguous', 'group': None, 'candidates': cands, 'excluded': excl, 'mode': mode,
                'reason': f'{len(groups)} candidate boards: select one with --tags and / or --roi (nothing is guessed)'}
    g = groups[0]
    dup = cands[0]['duplicate_ids']
    if dup:
        return {'status': 'ambiguous', 'group': None, 'candidates': cands, 'excluded': excl, 'mode': mode,
                'reason': f'tag id {dup} appears more than once inside one group: give a --roi around the real board'}
    missing = [i for i in BOARD_IDS if i not in {t['id'] for t in g}]
    if missing:      # AIO-306: all of ids 0,1,2,3 must be seen in the selected group, otherwise no pose at all
        return {'status': 'incomplete', 'group': None, 'candidates': cands, 'excluded': excl, 'mode': mode, 'missing_ids': missing,
                'reason': f'board incomplete: tag id(s) {missing} not detected in the selection (all of 0,1,2,3 are required; found {sorted(t["id"] for t in g)})'}
    return {'status': 'selected', 'group': g, 'candidates': cands, 'excluded': excl, 'mode': mode, 'reason': None}


# ---------------------------------------------------------------- pose
def solve_group(group, K, D, layout, params=PARAMS):
    """Board pose of one group (every tag at its own board position). -> (row, pose|None); row carries rms / max corner residual / gate verdict."""
    use, bad = {}, {}
    for t in sorted(group, key=lambda t: t['id']):
        prob = X.quad_problem(t['corners'], params)
        if prob:
            bad[t['id']] = prob
        else:
            use[t['id']] = t['corners']
    row = {'status': 'rejected', 'reason': None, 'ids_used': sorted(use), 'ids_dropped': {str(k): v for k, v in bad.items()}}
    if not use:
        row['reason'] = f'no tag passes the quad gate: {row["ids_dropped"]}'
        return row, None
    ids = sorted(use)
    d = {'ids': ids, 'obj': np.vstack([layout[i] for i in ids]), 'corners': np.vstack([use[i] for i in ids]), 'tag_side_px': float(np.mean([tag_side(use[i]) for i in ids]))}
    r, pose = B16.solve_board_det(d, K, D, params)
    row.update({k: r.get(k) for k in ('status', 'reason', 'rms_px', 'tz_m', 'ambiguity_ratio', 'tag_side_px')})
    if pose is not None:
        err = X.project(d['obj'], pose['R'], pose['t'], K, D) - d['corners']
        row['max_corner_px'] = float(np.linalg.norm(err, axis=1).max())
        row['per_tag_rms_px'] = {str(i): float(np.sqrt(np.mean(np.sum(err[4 * n:4 * n + 4] ** 2, axis=1)))) for n, i in enumerate(ids)}
    return row, pose


def T_base_phone(T_base_board, pose):
    """pose = OpenCV pose of the board in the phone camera (X_cam = R X_board + t) -> T_base_phone (phone camera frame -> base_link)."""
    T_cam_board = np.eye(4)
    T_cam_board[:3, :3], T_cam_board[:3, 3] = pose['R'], pose['t']
    return np.asarray(T_base_board, float) @ np.linalg.inv(T_cam_board)


def pose_diff(Ta, Tb):
    """(translation difference m, rotation difference degrees) between two 4x4 transforms."""
    dR = Ta[:3, :3].T @ Tb[:3, :3]
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2))))
    return float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])), ang


def board_check(per, K, D, layout, T_base_board, T_phone, params=PARAMS):
    """AIO-326: do the extrinsics T_phone (phone camera -> base_link) explain where the fixed board is SEEN in this run's frames?
    The board model is projected through T_phone and compared with the detected tag corners of every frame whose selection is one single
    group (status selected / incomplete; an ambiguous frame may hold a decoy and is not used). The limits are the existing calibration pixel
    gates (pixel_median_max_px / pixel_p95_max_px): extrinsics that put the board elsewhere are not the extrinsics of this recording.
    -> {'verdict': 'consistent' | 'contradicted' | 'not_observed', ...}. A measurement only: no pose is derived from it."""
    K, D = np.array(K, np.float64).reshape(3, 3), np.array(D, np.float64).reshape(-1)
    T_cam_board = np.linalg.inv(np.asarray(T_phone, float)) @ np.asarray(T_base_board, float)
    limits = {'median_px': params['pixel_median_max_px'], 'p95_px': params['pixel_p95_max_px']}
    err, frames, behind = [], 0, 0
    for e in per:
        if e['status'] not in ('selected', 'incomplete') or len(e['candidates']) != 1:
            continue
        used = False
        for i, c in e['candidates'][0]['corners_px'].items():
            obj = layout[int(i)]
            if np.any((T_cam_board[:3, :3] @ obj.T).T[:, 2] + T_cam_board[2, 3] <= 0.1):      # these extrinsics put the board behind the camera, yet it is seen
                behind += 4
                used = True
                continue
            d = np.linalg.norm(X.project(obj, T_cam_board[:3, :3], T_cam_board[:3, 3], K, D) - np.asarray(c, float), axis=1)
            err += [float(v) if math.isfinite(v) else float('inf') for v in d]
            used = True
        frames += used
    out = {'frames': frames, 'corners': len(err) + behind, 'corners_board_behind_camera': behind, 'limits': limits,
           'meaning': 'pixel distance between the detected board tag corners and the board model projected through the historical T_base_phone'}
    if not out['corners']:
        return {**out, 'verdict': 'not_observed', 'median_px': None, 'p95_px': None, 'max_px': None}
    a = np.sort(np.array(err + [float('inf')] * behind))      # inf = a seen corner that these extrinsics put behind the camera
    n = len(a)
    lo, hi = a[(n - 1) // 2], a[n // 2]
    med = float(hi if math.isinf(hi) else 0.5 * (lo + hi))
    p95, mx = float(a[min(n - 1, math.ceil(0.95 * n) - 1)]), float(a[-1])      # nearest rank: no arithmetic on inf
    bad = med > limits['median_px'] or p95 > limits['p95_px']
    fin = lambda v: v if math.isfinite(v) else None  # noqa: E731
    return {**out, 'verdict': 'contradicted' if bad else 'consistent', 'median_px': fin(med), 'p95_px': fin(p95), 'max_px': fin(mx)}


def _det(seq, group, layout):
    """One frame's selected group -> the detection dict of stage16 (corners / obj / ids); corners None + note when no tag passes the quad gate."""
    use, bad = {}, {}
    for t in sorted(group, key=lambda t: t['id']):
        prob = X.quad_problem(t['corners'], PARAMS)
        if prob:
            bad[t['id']] = prob
        else:
            use[t['id']] = t['corners']
    if not use:
        return {'frame_index': seq, 'corners': None, 'note': f'no tag passes the quad gate: {bad}'}
    ids = sorted(use)
    return {'frame_index': seq, 'ids': ids, 'obj': np.vstack([layout[i] for i in ids]), 'corners': np.vstack([use[i] for i in ids]),
            'tag_side_px': float(np.mean([tag_side(use[i]) for i in ids])), 'note': None}


# ---------------------------------------------------------------- ROI multi-frame calibration with the upright physical branch (AIO-344)
ROI_SCALES = (1, 2, 3, 4)       # detect_board_roi up-scales: a tag counts only when >= 2 of them agree within 2 px
ROI_PARAMS = {**PARAMS, 'min_tags_per_frame': 4, 'min_scales_per_tag': 2, 'scale_agree_max_px': 2.0}
ROI_PAD_PX = 30
CORNER_MOVE_MAX_PX = PARAMS['frame_max_corner_px']      # the same tag corner may not move more than this between any two frames (existing 8 px value)
UPRIGHT_DOT_MAX = 0.0           # phone upright: camera +y (image down) . base +z must be < 0


def physical_branches(corners_by_id, K, D, layout, T_base_board, params=PARAMS):
    """BOTH IPPE solutions of one board (corners_by_id: {id: (4,2)}), each with its residuals, the phone position in base_link and the
    camera +y . base +z inner product. -> [dict]; nothing is selected or ordered by residual here."""
    ids = sorted(corners_by_id)
    obj, cc = np.vstack([layout[i] for i in ids]), np.vstack([np.asarray(corners_by_id[i], np.float64) for i in ids])
    out = []
    try:
        n, rvs, tvs, _ = cv2.solvePnPGeneric(obj, cc.reshape(-1, 1, 2), np.asarray(K, np.float64), np.asarray(D, np.float64), flags=cv2.SOLVEPNP_IPPE)
    except cv2.error as e:
        return [{'finite': False, 'error': f'pnp_failed: {str(e).splitlines()[-1][:120]}'}]
    for k, (rv, tv) in enumerate(zip(rvs[:n], tvs[:n])):
        R, _ = cv2.Rodrigues(rv)
        t = tv.reshape(3)
        b = {'index': k, 'finite': bool(np.all(np.isfinite(R)) and np.all(np.isfinite(t)))}
        if b['finite']:
            err = np.linalg.norm(X.project(obj, R, t, K, D) - cc, axis=1)
            T = T_base_phone(T_base_board, {'R': R, 't': t})
            b.update(R=R, t=t, T_base_phone=T, rms_px=float(np.sqrt(np.mean(err ** 2))), median_px=float(np.median(err)), p95_px=float(np.percentile(err, 95)),
                     max_corner_px=float(err.max()), tz_m=float(t[2]), phone_position_base_m=T[:3, 3].tolist(), cam_y_dot_base_z=float(T[2, 1]))
            b['finite'] = bool(np.all(np.isfinite(T)) and math.isfinite(b['rms_px']))
        out.append(b)
    return out


def select_physical(branches):
    """-> (index | None, basis). Only a branch with the phone upright (camera +y . base +z < 0) is physical; exactly one must be. Never the IPPE
    order, never the lower residual. Both, none, fewer than two solutions or a non-finite value: refused."""
    if len(branches) != 2:
        return None, f'refused: IPPE returned {len(branches)} solution(s), two are needed to decide'
    if not all(b['finite'] for b in branches):
        return None, 'refused: a branch is non_finite'
    up = [b['index'] for b in branches if b['cam_y_dot_base_z'] < UPRIGHT_DOT_MAX]
    if len(up) == 1:
        return up[0], f'selected branch {up[0]}: the only branch with the phone upright (camera +y . base +z < 0); the other one is a mirror (phone upside down)'
    return None, ('refused: both branches are upright (camera +y . base +z < 0), the picture does not decide' if up else 'refused: neither branch has the phone upright (camera +y . base +z < 0)')


def _branch_public(b, chosen):
    pub = {'index': b.get('index'), 'finite': b['finite'], 'upright': bool(b['finite'] and b['cam_y_dot_base_z'] < UPRIGHT_DOT_MAX), 'selected': b.get('index') == chosen}
    if b['finite']:
        pub.update({k: b[k] for k in ('rms_px', 'median_px', 'p95_px', 'max_corner_px', 'tz_m', 'phone_position_base_m', 'cam_y_dot_base_z')})
    else:
        pub['error'] = b.get('error', 'non_finite')
    return pub


def calibrate_camera_roi(cam, frames, K, D, layout, T_base_board, roi, historical=None):
    """AIO-344: the ROI is a detection region, not a filter. Every frame: detect_board_roi (crop, up-scales 1-4, >= 2 scales agree within 2 px,
    all four tags, no duplicates). The four tags' corners are taken as the MEDIAN over the usable frames (a corner moving more than 8 px between
    frames is refused: the median must not hide movement), the board pose is solved ONCE from them, both IPPE branches are evaluated and the
    physical one (phone upright) is selected. Residual gates unchanged: median 3 px, p95 8 px, single corner 8 px, all four tags, min_accepted_frames."""
    K, D = np.array(K, np.float64).reshape(3, 3), np.array(D, np.float64).reshape(-1)
    roi = [int(round(v)) for v in roi]
    det = B16.make_detector()
    usable, notes, imgs, per_frame, per_hist = [], {}, {}, [], []
    outside_seen = {}        # id -> frames in which a tag with that id was detected in the pad, centred outside the ROI (ignored)
    lists = {i: [] for i in BOARD_IDS}       # id -> [(seq, corners (4,2))] over the frames where that tag is clean
    for row, img in frames:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        dr = B16.detect_board_roi(gray, roi, ROI_PAD_PX, ROI_SCALES, layout, ROI_PARAMS, det, centre_in_roi=True)   # AIO-337: a tag centred outside the selection (in the pad) is ignored, as in the preflight
        for v, k in dr['outside_roi'].items():
            outside_seen[v] = outside_seen.get(v, 0) + 1
        note, used = None, {}
        if dr['duplicates']:
            note = f"duplicate_id_in_roi: {dr['duplicates']}"      # a second board / sticker inside the ROI: nothing is guessed
        elif dr['foreign']:
            note = f"unexpected_id_in_roi: {dr['foreign']}"
        else:
            bad = {}
            for v, t in sorted(dr['tags'].items()):
                prob = X.quad_problem(t['corners'], ROI_PARAMS)
                if prob:
                    bad[v] = prob
                else:
                    used[v] = t['corners']
            if not used:
                note = f"no_clean_tag: dropped {dict(dr['dropped'], **bad)}"
        if note:
            notes[note.split(':')[0]] = notes.get(note.split(':')[0], 0) + 1
        for v, c in used.items():
            lists[v].append((row['seq'], c))
        if used:
            usable.append((row, used))
            imgs[row['seq']] = img
        if len(used) == len(BOARD_IDS):
            per_hist.append({'status': 'selected', 'candidates': [{'corners_px': {str(i): used[i].tolist() for i in BOARD_IDS}}]})
        per_frame.append({'seq': row['seq'], 'usable': bool(used), 'ids_used': sorted(used), 'note': note})
    out = {'camera': cam, 'frames_examined': len(per_frame), 'frames_accepted': len(usable), 'frames_kept': len(usable), 'frame_status_counts': {'usable': len(usable), 'unusable': len(per_frame) - len(usable)},
           'frames_per_tag': {str(i): len(lists[i]) for i in BOARD_IDS}, 'unusable_reasons': notes, 'ignored_outside_roi_frames_per_id': {str(k): v for k, v in sorted(outside_seen.items())}, 'per_frame': per_frame, 'roi_xywh': list(roi),
           'method': {'name': 'roi_multiframe_median_physical_branch', 'scales': list(ROI_SCALES), 'pad_px': ROI_PAD_PX, 'min_scales_per_tag': 2, 'scale_agree_max_px': ROI_PARAMS['scale_agree_max_px'],
                      'corner_move_max_px': CORNER_MOVE_MAX_PX, 'min_frames_per_tag': PARAMS['min_accepted_frames'],
                      'median': 'per tag id, over the frames where that tag is clean (all four tags are required, each with >= min_frames_per_tag frames)',
                      'selection_rule': 'both IPPE branches are evaluated; the one with camera +y . base +z < 0 is used only when exactly one has it (not the IPPE order, not the lower residual)',
                      'residual_gates': {k: PARAMS[k] for k in ('pixel_median_max_px', 'pixel_p95_max_px', 'frame_max_corner_px')}}}
    gates = {'params': {k: PARAMS[k] for k in ('min_accepted_frames', 'pixel_median_max_px', 'pixel_p95_max_px', 'frame_max_corner_px', 'min_quad_area_px')}, 'verdict': 'rejected', 'reasons': []}
    out['gates'] = gates
    if historical is not None:
        out['historical_board_check'] = board_check(per_hist, K, D, layout, T_base_board, historical)

    def fail(status, reason, **extra):
        gates['reasons'].append(reason)
        out.update(status=status, reason=reason, candidates=None, **extra)
        return out, None
    if not usable:
        first = next((p['note'] for p in per_frame if p['note']), 'no frames')
        return fail('none', f'no_board_detected_in_roi: no clean tag inside the ROI in any frame ({notes}); first: {first}')
    few = {i: len(lists[i]) for i in BOARD_IDS if len(lists[i]) < PARAMS['min_accepted_frames']}
    if few:
        return fail('rejected', f"too_few_usable_frames: tag id(s) {few} have fewer than {PARAMS['min_accepted_frames']} clean frames (all four tags are required; {notes})")
    cmed, dev_all = {}, []
    for i in BOARD_IDS:
        st = np.stack([c for _, c in lists[i]])
        cmed[i] = np.median(st, axis=0)
        # movement = the largest distance between ANY two frames for the same corner (a deviation from the median would be only half of it)
        dev_all.append(np.array([np.linalg.norm(st[:, k, None, :] - st[None, :, k, :], axis=2).max() for k in range(4)]))
    dev = np.concatenate(dev_all)
    out['corner_motion'] = {'max_px': float(dev.max()), 'p95_px': float(np.percentile(dev, 95)), 'limit_px': CORNER_MOVE_MAX_PX}
    if float(dev.max()) > CORNER_MOVE_MAX_PX:
        return fail('rejected', f'corners_moved: a tag corner moved {float(dev.max()):.1f} px between frames (limit {CORNER_MOVE_MAX_PX} px): the board or the phone moved, '
                                'the median is not used to hide it')
    ids = list(BOARD_IDS)
    br = physical_branches(cmed, K, D, layout, T_base_board)
    sel, basis = select_physical(br)
    out['physical_selection'] = {'rule': out['method']['selection_rule'], 'basis': basis, 'selected_index': sel, 'branches': [_branch_public(b, sel) for b in br],
                                 'frames_per_tag': out['frames_per_tag']}
    if sel is None:
        return fail('rejected', 'physical_branch_not_unique: ' + basis)
    b = br[sel]
    bad = []
    if b['median_px'] > PARAMS['pixel_median_max_px']:
        bad.append(f"median corner residual {b['median_px']:.2f} px > {PARAMS['pixel_median_max_px']}")
    if b['p95_px'] > PARAMS['pixel_p95_max_px']:
        bad.append(f"p95 corner residual {b['p95_px']:.2f} px > {PARAMS['pixel_p95_max_px']}")
    if b['max_corner_px'] > PARAMS['frame_max_corner_px']:
        bad.append(f"single corner residual {b['max_corner_px']:.2f} px > {PARAMS['frame_max_corner_px']}")
    T = b['T_base_phone']
    r0 = max((u for u in usable), key=lambda u: len(u[1]))[0]
    solve = {'status': 'accepted' if not bad else 'rejected', 'reason': '; '.join(bad) or None, 'ids_used': ids, 'rms_px': b['rms_px'], 'median_px': b['median_px'], 'p95_px': b['p95_px'],
             'max_corner_px': b['max_corner_px'], 'tz_m': b['tz_m'], 'frames_in_median': out['frames_per_tag']}
    out.update(chosen={'seq': r0['seq'], 't_wall_ns': r0['t_wall_ns'], 'selection_mode': 'roi_multiframe_median', 'solve': solve, 'candidates': None, 'excluded': []},
               position_base_m=T[:3, 3].tolist(), frame_to_frame_spread={'frames': len(usable), 'max_translation_m': None, 'max_rotation_deg': None})
    if historical is not None:
        dt, dr = pose_diff(np.asarray(historical, float), T)
        out['vs_historical_T_base_phone'] = {'translation_m': dt, 'rotation_deg': dr}
    gates['pixel'] = {'median_px': b['median_px'], 'p95_px': b['p95_px'], 'max_px': b['max_corner_px']}
    group = [{'id': i, 'corners': cmed[i], 'centre': cmed[i].mean(0), 'side_px': tag_side(cmed[i])} for i in ids]
    aux = {'image': imgs[r0['seq']], 'tags': group, 'group': group, 'pose': {'R': b['R'], 't': b['t']}, 'entry': {'seq': r0['seq']}}
    if bad:
        gates['reasons'] += bad
        out.update(status='rejected', reason='; '.join(bad), candidate_diagnostic={'note': '候選位姿診斷、未過殘差門檻：evaluate 不會採用', 'T_base_phone': T.tolist(), 'position_base_m': T[:3, 3].tolist()})
        return out, aux
    gates['verdict'] = 'ok'
    out.update(status='ok', reason=None, T_base_phone=T.tolist(), T_board_phone=np.linalg.inv(np.vstack([np.hstack([b['R'], b['t'].reshape(3, 1)]), [0, 0, 0, 1]])).tolist())
    return out, aux


def calibrate_camera(cam, frames, K, D, layout, T_base_board, tags_sel=None, roi=None, historical=None):
    """frames: [(row, image)]. Every frame is resolved (selection), then ALL the existing stage 14 / 16 gates decide, unchanged: per frame
    (quad shape, planar-pose ambiguity, corner residual) and over the frames (min_accepted_frames, consensus with the other frames, pixel median / p95).
    status 'ok' only when every gate passes; the pose is the consensus pose of the kept frames. A failed gate gives status 'rejected' with a
    diagnostic candidate that evaluate never uses. -> (result dict, aux for drawing | None). Never raises for a data problem."""
    if roi is not None:      # AIO-344: an explicit ROI is a detection region (crop, up-scales, multi-frame corners, physical branch), not a filter of full-frame detections
        return calibrate_camera_roi(cam, frames, K, D, layout, T_base_board, roi, historical)
    K, D = np.array(K, np.float64).reshape(3, 3), np.array(D, np.float64).reshape(-1)
    per, dets, imgs = [], [], {}
    for row, img in frames:
        tags = detect_all(img)
        rs = resolve(tags, tags_sel, roi)
        per.append({'seq': row['seq'], 't_wall_ns': row['t_wall_ns'], 'detected_ids': sorted(t['id'] for t in tags), 'status': rs['status'], 'reason': rs['reason'],
                    'candidates': rs['candidates'], 'excluded': rs['excluded'], 'mode': rs['mode'], '_group': rs['group'], '_tags': tags})
        imgs[row['seq']] = img
        dets.append(_det(row['seq'], rs['group'], layout) if rs['status'] == 'selected'
                    else {'frame_index': row['seq'], 'corners': None, 'note': f"selection_{rs['status']}: {rs['reason']}"})
    counts = {s: sum(e['status'] == s for e in per) for s in ('selected', 'ambiguous', 'incomplete', 'none')}
    est = X.estimate_camera(dets, K, D, 0.07, PARAMS, solver=B16.solve_board_det)
    kept = {f['frame_index'] for f in est['frames'] if f['status'] == 'accepted'}
    pub = []
    for e in per:
        f = next(f for f in est['frames'] if f['frame_index'] == e['seq'])
        pub.append({k: v for k, v in e.items() if not k.startswith('_')} | {'gate': {k: f.get(k) for k in ('status', 'reason', 'ids', 'rms_px', 'ambiguity_ratio', 'dev_rot_deg', 'dev_trans_m')}})
    out = {'camera': cam, 'frames_examined': len(per), 'frame_status_counts': counts, 'frames_accepted': est['counts']['frames_accepted'],
           'frames_kept': est['counts']['frames_kept'], 'gates': {'params': {k: PARAMS[k] for k in ('min_accepted_frames', 'consensus_rot_max_deg', 'consensus_trans_frac', 'consensus_kept_min_frac',
                                                                                              'pixel_median_max_px', 'pixel_p95_max_px', 'frame_max_corner_px', 'ambiguity_ratio_min', 'min_quad_area_px')},
                                                                  'verdict': est['status'], 'reasons': est['reasons'], 'pixel': est['pixel']}, 'per_frame': pub}
    if historical is not None:      # AIO-326: measured for every outcome, so evaluate can refuse historical extrinsics that this run contradicts
        out['historical_board_check'] = board_check(per, K, D, layout, T_base_board, historical)
    T_cam = est['T_cam_from_tag'] or (est.get('rejected_candidate') or {}).get('T_cam_from_tag') or ((est.get('consensus') or {}).get('T_cam_from_tag'))
    if T_cam is None:      # gates failed before a consensus exists (e.g. too few frames): a single-frame candidate is kept as a diagnostic only
        cand = None
        for e in per:
            if e['status'] == 'selected' and e['_group']:
                q, pz = solve_group(e['_group'], K, D, layout)
                if pz is not None and (cand is None or (-len(q['ids_used']), q['rms_px']) < cand[0]):
                    cand = ((-len(q['ids_used']), q['rms_px']), pz)
        if cand is not None:
            T_cam = np.vstack([np.hstack([cand[1]['R'], cand[1]['t'].reshape(3, 1)]), [0, 0, 0, 1]]).tolist()
    if T_cam is None:
        if counts['ambiguous'] and not kept:
            first = next(e for e in per if e['status'] == 'ambiguous')
            out.update(status='ambiguous', reason=first['reason'], candidates=first['candidates'], excluded=first['excluded'], example_seq=first['seq'])
        elif counts['incomplete'] and not counts['selected']:
            first = next(e for e in per if e['status'] == 'incomplete')
            out.update(status='incomplete', reason=first['reason'], candidates=first['candidates'], excluded=first['excluded'], example_seq=first['seq'])
        elif counts['selected']:
            out.update(status='rejected', reason='; '.join(est['reasons']) or 'no frame passes the per-frame gates', candidates=None)
        else:
            total = sum(len(e['_tags']) for e in per)
            out.update(status='none', reason=per[0]['reason'] if per else 'no frames', candidates=None, tags_detected_in_frames={'total_tags': total, 'frames_with_any_tag': sum(bool(e['_tags']) for e in per)})
            if roi is not None:
                # --roi / --tags only FILTER the full-frame detections: they cannot create a detection. Say so, and probe the crop (diagnostic, not a pose).
                out['selection_semantics'] = 'roi_and_tags_filter_the_full_frame_detections_they_do_not_create_detections'
                out['roi_probe_diagnostic'] = probe_roi(imgs[per[0]['seq']], roi)
                if total == 0 and not out['roi_probe_diagnostic']['ids']:
                    out['reason'] = 'no_board_tag_detected: the detector found 0 tags in the examined frames, inside or outside the ROI (a ROI only filters detections; it is not a detection)'
        return out, None
    Tc = np.array(T_cam, float)
    pose = {'R': Tc[:3, :3], 't': Tc[:3, 3]}
    T = T_base_phone(T_base_board, pose)
    cons = est.get('consensus') or {}
    # representative frame for the picture / the chosen-record: most tags among the kept frames, then lowest rms
    pool = [e for e in per if e['seq'] in kept] or [e for e in per if e['status'] == 'selected' and e['_group']]
    best = None
    for e in pool:
        q, _ = solve_group(e['_group'], K, D, layout)
        k = (-len(q['ids_used']), q.get('rms_px') if q.get('rms_px') is not None else 1e9)
        if best is None or k < best[0]:
            best = (k, e, q)
    e, q = best[1], best[2]
    out.update(chosen={'seq': e['seq'], 't_wall_ns': e['t_wall_ns'], 'selection_mode': e['mode'], 'solve': q, 'candidates': e['candidates'], 'excluded': e['excluded']},
               position_base_m=T[:3, 3].tolist(),
               frame_to_frame_spread={'frames': len(kept), 'max_translation_m': cons.get('max_dev_trans_m'), 'max_rotation_deg': cons.get('max_dev_rot_deg')})
    if historical is not None:
        dt, dr = pose_diff(np.asarray(historical, float), T)
        out['vs_historical_T_base_phone'] = {'translation_m': dt, 'rotation_deg': dr}
    if est['usable']:
        out.update(status='ok', reason=None, T_base_phone=T.tolist(),
                   T_board_phone=np.linalg.inv(np.vstack([np.hstack([pose['R'], pose['t'].reshape(3, 1)]), [0, 0, 0, 1]])).tolist())
    else:
        out.update(status='rejected', reason='; '.join(est['reasons']), candidate_diagnostic={
            'note': '候選位姿診斷、未過完整校正門檻：evaluate 不會採用', 'T_base_phone': T.tolist(), 'position_base_m': T[:3, 3].tolist()})
    return out, {'image': imgs[e['seq']], 'tags': e['_tags'], 'group': e['_group'], 'pose': pose, 'entry': e}


# ---------------------------------------------------------------- initial visibility preflight (AIO-328)
PREFLIGHT_SCHEMA = 'stage26-board-preflight/3'
# Visibility of the board at the START of a session, judged on the FULL frame of BOTH cameras at several up-scales (AIO-346). It is a separate
# result from the calibration gates of calibrate_camera (ambiguity ratio, corner residual, min_accepted_frames ...), which stay unchanged and must pass as well.
# AIO-337 (Owner, 2026-12-14: "I drew the ROI, the AprilTags outside it must be ignored"): when the operator gave a ROI for a camera, only the tags whose
# centre is inside it take part in the checks of that camera; the tags outside are counted and reported (measured.outside_roi), never hidden. The ROI is the
# one the calibration of that camera uses, so a tag outside it cannot reach the extrinsics. Detection stays full frame and every other rule is unchanged
# (45 per id, one candidate and no duplicate id INSIDE the ROI, 8 px, shapes). Without a ROI nothing changes: any second board in the picture refuses.
# This replaces the AIO-328 rule "no ROI reaches this code". A tag selection (--tags) still does not reach it.
# v3 (AIO-348, Owner decision 2026-12-14 "accumulate"): frames are taken from the start of the run until every id 0-3 has min_qualified_per_id qualified
# observations (or max_frames frames / the grab timeout are reached = conservative refusal). The v2 rule "presence >= 50 % of the first 90 frames" was
# refused for real1 Right because its first 90 frames hold 48/60/21/28 qualified observations per id (AIO-343 God diagnosis: frame selection, not the
# detector; the 57/90 = 63 % figure of v2 was an average over 90 frames spread over the whole 120 s, NOT a contiguous window). Safety checks (one candidate
# board, 8 px movement, shapes) run over ALL received frames, not over a window and not only until the count is reached.
PREFLIGHT = {
    'min_qualified_per_id': 45,      # AIO-348: every id 0-3 needs this many frames with a qualified observation (main candidate, scale-agreed, good shape)
    'max_frames': 600,               # at most this many frames are received per camera; fewer than 45 per id by then = refused. AIO-348: 240; AIO-337: 600 = grab_timeout_s x 15 fps
    'grab_timeout_s': 40.0,          # AIO-348: LIVE only: time allowed to RECEIVE the frames from the phone stream; detection time is measured apart and never counts
    'scales': (1, 2, 3, 4),          # AIO-346: detection at these up-scales; AIO-347: scale 1 on the whole frame, scales 2-4 on overlapping tiles covering the whole frame
    'tile_px': (640, 360), 'tile_overlap_px': 160, 'tile_edge_margin_px': 2.0,     # AIO-347: tile size, overlap (>= any tag side), cut-off margin
    'min_scales_per_tag': 2, 'scale_agree_max_px': 2.0,      # same-tag detections of one frame must agree within 2 px at >= 2 scales (existing stage 16 ROI values)
    'max_corner_shift_px': PARAMS['frame_max_corner_px'],     # existing 8 px value: max distance between ANY two observations of a tag corner (gaps do not hide movement)
    'min_quad_area_px': PARAMS['min_quad_area_px'], 'min_side_ratio': PARAMS['min_side_ratio'],      # EXISTING stage 14 quad gate, unchanged
    'same_tag_track_sides': 0.75,    # AIO-346: same id within 0.75 tag sides of the track = same tag (further = another tag, i.e. another board)
    'min_reliable_frames': 3,        # AIO-346: a tag location seen (scale-agreed) in >= 3 frames is real evidence; a second board made of such tags is refused at any count
}
PREFLIGHT_ORIGIN = {
    'min_qualified_per_id': 'supervisor contract AIO-348 (Owner decision card 2b534ec3, 2026-12-14, option accumulate); a design value, not derived from a measurement',
    'max_frames': 'AIO-337 (God, 2026-12-14): 600 = grab_timeout_s (40 s) x the stream limit of 15 fps, so the frame cap never ends the count before the 40 s time budget. '
                  'It replaces the AIO-348 value 240 (real1 worst start 212 frames at 8.8 fps = 22.7 s): with the Right phone at 15 fps, 240 frames are only 16 s, and a live probe '
                  '(evidence/AIO-337/run1214-3/live_probe.json) needed 371 frames (24.7 s) for id 0, which had 27 of 45 at frame 240. The 45 per id is unchanged. '
                  'The 40 s budget is a design value, NOT measured',
    'grab_timeout_s': 'supervisor design AIO-348: real1 worst case 212 frames = 22.7 s at the measured 8.8 fps (longest gap 2.44 s); 40 s leaves 17.3 s of margin. A design margin, NOT measured; '
                      'the old 20 s of AIO-328 is too short for it. Detection time is recorded separately and is not part of it',
    'scales': 'new (AIO-346), from AIO-337 real1 probe', 'min_scales_per_tag': 'existing stage 16 value', 'scale_agree_max_px': 'existing stage 16 value',
    'max_corner_shift_px': 'existing frame_max_corner_px value (AIO-328)', 'min_quad_area_px': 'existing stage 14 quad gate', 'min_side_ratio': 'existing stage 14 quad gate',
    'tile_px': 'new (AIO-347) implementation detail', 'tile_overlap_px': 'new (AIO-347): larger than the biggest tag side of the board (36 px in real1), not tuned to pass', 'tile_edge_margin_px': 'new (AIO-347) implementation detail',
    'same_tag_track_sides': 'new (AIO-346) implementation detail', 'min_reliable_frames': 'new (AIO-346) implementation detail',
    'required_ids': 'existing (AIO-306: all of 0,1,2,3)', 'single_candidate': 'existing rule (AIO-303), over all frames, never with a tag selection; AIO-337 (Owner, 2026-12-14): for a camera with an operator ROI only the tags whose centre is inside it are checked'}
PREFLIGHT_CAMERAS = ('left', 'right')
REASON_ORDER = ('camera_not_available', 'too_few_frames', 'undecodable_frames', 'multiple_candidates', 'no_board_detected', 'missing_ids', 'insufficient_presence',
                'tag_too_small_or_bad_shape', 'corner_shift')
HINTS = ['清空畫面：把其他 AprilTag／第二塊板（貼紙、椅子、牆上的 tag）移出兩支手機的畫面，只留一塊校正板；移不走時在校正步驟框選校正板，框外的 tag 不列入檢查',
         '調整手機：讓整塊板（id 0,1,2,3 四個 tag）都在畫面內、沒有被擋住，每個標記要累積足夠觀測（最久約 40 秒，不需要同一幀同時看到四個）、對焦清楚，必要時把手機移近或改角度讓 tag 變大',
         '固定手機與板後重新開始；每次開始都重新檢查，不沿用上一次的結果']


def _q(v):
    return round(float(v), 2)


def _spread(vals):
    a = np.sort(np.asarray(vals, float))
    return None if a.size == 0 else {'min': _q(a[0]), 'median': _q(np.median(a)), 'max': _q(a[-1]), 'n': int(a.size)}


def tile_origins(size, tile, step):
    """Start offsets (0 .. size-tile) of overlapping tiles that cover [0, size) completely; the last tile is flush with the far edge."""
    if size <= tile:
        return [0]
    xs = list(range(0, size - tile, step))
    xs.append(size - tile)
    return xs


def tiles_of(shape, P=None):
    """[(x0, y0, x1, y1)] overlapping tiles that cover the WHOLE frame (AIO-347). Any tag no larger than tile_overlap_px lies completely inside at least one tile."""
    P = P or PREFLIGHT
    H, W = shape[:2]
    tw, th, ov = P['tile_px'][0], P['tile_px'][1], P['tile_overlap_px']
    return [(x, y, min(W, x + tw), min(H, y + th)) for y in tile_origins(H, th, th - ov) for x in tile_origins(W, tw, tw - ov)]


def detect_multiscale(img, scales=None):
    """FULL-frame detection (no ROI) at several up-scales. -> [(scale, tag)] with corners in full-image pixel coordinates (pixel-centre convention).
    Scale 1 runs on the whole picture. Scales > 1 (AIO-347) run on overlapping tiles that together cover the whole frame, each tile enlarged on its own
    (the same crop-and-enlarge detection as the stage 16 ROI path, without any chosen region). A detection touching an inner tile edge is cut off by the tile
    and ignored there (the overlap contains the tag completely in a neighbouring tile); duplicates of the overlap are removed by merge_scales."""
    P = PREFLIGHT
    scales = scales or P['scales']
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    det, out = B16.make_detector(), []
    for s in scales:
        boxes = [(0, 0, W, H)] if s == 1 else tiles_of(gray.shape, P)
        for (x0, y0, x1, y1) in boxes:
            crop = gray[y0:y1, x0:x1]
            im = crop if s == 1 else cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            cs, ids, _ = det.detectMarkers(im)
            for c, i in zip(cs or [], [] if ids is None else ids.reshape(-1)):
                loc = (np.asarray(c, np.float64).reshape(4, 2) - (s - 1) / 2.0) / s
                lo, hi = loc.min(0), loc.max(0)
                cw, ch = x1 - x0, y1 - y0
                m = P['tile_edge_margin_px']
                if (x0 > 0 and lo[0] < m) or (y0 > 0 and lo[1] < m) or (x1 < W and hi[0] > cw - m) or (y1 < H and hi[1] > ch - m):
                    continue       # cut by an inner tile edge: the neighbouring tile holds it completely
                c = loc + np.array([x0, y0], np.float64)
                out.append((s, {'id': int(i), 'corners': c, 'centre': c.mean(0), 'side_px': tag_side(c)}))
    return out


def merge_scales(dets, P=None):
    """One frame's multi-scale detections -> (observations, dropped). Same id at nearly the same place = one observation, deduplicated over scales:
    it needs >= min_scales_per_tag DISTINCT scales that agree within scale_agree_max_px (corners = median over scales). The same id at another place
    (another board) stays a separate observation; ids are never merged or averaged across places."""
    P = P or PREFLIGHT
    groups = []
    for s, t in sorted(dets, key=lambda d: (d[1]['id'], d[0])):
        for g in groups:
            if g['id'] == t['id'] and np.linalg.norm(g['centre'] - t['centre']) <= 0.4 * g['side']:
                g['items'].append((s, t))
                break
        else:
            groups.append({'id': t['id'], 'centre': t['centre'], 'side': t['side_px'], 'items': [(s, t)]})
    obs, dropped = [], {}
    for g in groups:
        by_scale = {}
        for s, t in g['items']:
            by_scale.setdefault(s, t)
        if len(by_scale) < P['min_scales_per_tag']:
            dropped[f"id{g['id']}_seen_at_{len(by_scale)}_scale"] = dropped.get(f"id{g['id']}_seen_at_{len(by_scale)}_scale", 0) + 1
            continue
        arr = np.array([t['corners'] for t in by_scale.values()])
        med = np.median(arr, axis=0)
        spread = float(max(np.linalg.norm(c - med, axis=1).max() for c in arr))
        if spread > P['scale_agree_max_px']:
            dropped[f"id{g['id']}_scale_disagreement"] = dropped.get(f"id{g['id']}_scale_disagreement", 0) + 1
            continue
        obs.append({'id': g['id'], 'corners': med, 'centre': med.mean(0), 'side_px': tag_side(med), 'scales': sorted(by_scale), 'spread_px': _q(spread)})
    return obs, dropped


def max_pairwise_corner_px(corner_list):
    """Largest distance of one corner between ANY two observations (frames need not be adjacent: a missed detection in between cannot hide a move)."""
    a = np.asarray(corner_list, float)
    if len(a) < 2:
        return 0.0
    return float(max(np.linalg.norm(a[i + 1:] - a[i], axis=2).max() for i in range(len(a) - 1)))


def _frame_item(seq, row, img, P):
    if img is None:
        return {'seq': seq, 't_wall_ns': row.get('t_wall_ns'), 'undecodable': True, 'obs': [], 'dropped': {}}
    obs, dropped = merge_scales(detect_multiscale(img, P['scales']), P)
    return {'seq': seq, 't_wall_ns': row.get('t_wall_ns'), 'undecodable': False, 'obs': obs, 'dropped': dropped}


def _analyse(items, P):
    """Tracks (id + place), candidate boards and per-id statistics of the frames received so far. -> dict. Pure function of `items`: the stop rule while
    receiving and the final verdict use this same code, so the live and the offline rule cannot drift apart (AIO-348)."""
    n = len(items)
    tracks = []
    for it in items:
        for o in it['obs']:
            for tr in tracks:
                if tr['id'] == o['id'] and np.linalg.norm(tr['centre'] - o['centre']) <= P['same_tag_track_sides'] * tr['side']:
                    break
            else:
                tr = {'id': o['id'], 'idx': len(tracks), 'centre': o['centre'], 'side': o['side_px'], 'obs': []}
                tracks.append(tr)
            tr['obs'].append((it['seq'], o))
            o['_track'] = tr['idx']
    for tr in tracks:
        tr['frames'] = len({s for s, _ in tr['obs']})
        tr['good'] = [(s, o) for s, o in tr['obs'] if not X.quad_problem(o['corners'], PARAMS)]
        tr['bad'] = [(s, o, X.quad_problem(o['corners'], PARAMS)) for s, o in tr['obs'] if X.quad_problem(o['corners'], PARAMS)]
        tr['centre'] = np.median([o['centre'] for _, o in tr['obs']], axis=0)
        tr['side'] = float(np.median([o['side_px'] for _, o in tr['obs']]))
        tr['reliable'] = tr['frames'] >= P['min_reliable_frames']
    rel = [tr for tr in tracks if tr['reliable'] and tr['id'] in BOARD_IDS]
    pseudo = [{'id': tr['id'], 'centre': tr['centre'], 'side_px': tr['side'], 'corners': np.median([o['corners'] for _, o in tr['obs']], axis=0), '_tr': tr} for tr in rel]
    groups = cluster(pseudo) if pseudo else []
    cands = []
    for k, g in enumerate(groups):
        trs = [p['_tr'] for p in g]
        ids = sorted(t['id'] for t in trs)
        pts = np.vstack([p['corners'] for p in g])
        cands.append({'candidate': k, 'ids': ids, 'duplicate_ids': sorted({i for i in ids if ids.count(i) > 1}), 'tracks': [t['idx'] for t in trs],
                      'frames_per_id': {str(t['id']): t['frames'] for t in trs}, 'bbox_xywh_px': [_q(v) for v in (*pts.min(0), *(pts.max(0) - pts.min(0)))]})
    main = max(range(len(groups)), key=lambda k: (len(cands[k]['ids']), sum(len(p['_tr']['obs']) for p in groups[k]))) if groups else None
    tag_stats = {}
    for i in BOARD_IDS:
        mine = [tr for k in ([main] if main is not None else []) for tr in (p['_tr'] for p in groups[k]) if tr['id'] == i]
        good = sorted(mine, key=lambda t: -len(t['good']))[0]['good'] if mine else []
        bad = sum(len(tr['bad']) for tr in mine)
        frames_good = len({s for s, _ in good})
        # AIO-347: a same-id observation that is not part of the main track (a jump > same_tag_track_sides, e.g. the last 1-2 frames of a move, or a second board seen in < 3
        # frames) is too thin to make a candidate but it still shows where this id was: it takes part in the movement check instead of being dropped.
        stray = [o for tr in tracks if tr['id'] == i and not tr['reliable'] for _, o in tr['good']]
        corner_move = max_pairwise_corner_px([o['corners'] for _, o in good] + [o['corners'] for o in stray]) if (good or stray) else None
        tag_stats[str(i)] = {
            'qualified_frames': frames_good, 'frames_examined': n, 'presence_ratio': _q(frames_good / n) if n else 0.0, 'bad_shape_observations': bad,
            'corner_move_max_px': None if corner_move is None else _q(corner_move),
            'unreliable_same_id_observations': len(stray),
            'scales_histogram': {str(s): sum(s in o['scales'] for _, o in good) for s in P['scales']}, 'candidate_tracks_with_this_id': len([t for t in rel if t['id'] == i]),
            'side_px': _spread([o['side_px'] for _, o in good]), 'area_px2': _spread([X.shoelace(o['corners']) for _, o in good])}
    return {'tracks': tracks, 'rel': rel, 'cands': cands, 'main': main, 'tag_stats': tag_stats}


def _target_met(items, P):
    """True when every id 0-3 has >= min_qualified_per_id qualified frames in the main candidate (the count the verdict uses). A cheap per-id frame count
    runs first so the full analysis is only done once the target is plausible."""
    need = P['min_qualified_per_id']
    if len(items) < need:
        return False
    seen = {i: 0 for i in BOARD_IDS}
    for it in items:
        for i in {o['id'] for o in it['obs']}:
            if i in seen:
                seen[i] += 1
    if min(seen.values()) < need:
        return False
    return min(v['qualified_frames'] for v in _analyse(items, P)['tag_stats'].values()) >= need


def in_roi(centre, roi):
    x, y, w, h = roi
    return bool(x <= centre[0] <= x + w and y <= centre[1] <= y + h)      # the same rule as resolve()


def preflight_camera(cam, frames, settle=None, roi=None):
    """frames: iterable of (row, image | None) = the consecutive frames of this camera from the START of the session, taken lazily (None = the JPEG does not decode).
    -> (result, aux for the overlay | None). Full-frame multi-scale detection (no ROI); tags are tracked by id AND place. Frames are taken until every id 0-3 has
    min_qualified_per_id qualified observations (then no further frame is requested), max_frames frames are reached, or the source ends. Pass only when
    (a) that count is reached for every id, (b) exactly one candidate board exists (any second board with reliable tags refuses), (c) no tag corner moves more than
    max_corner_shift_px between any two observations, over ALL received frames. Never raises for a data problem.
    settle: optional callable (LIVE) -> (leftover [(row, image | None)], info). Called when the loop ends: it stops the receiver and returns the frames that were
    already received but not yet taken; they are measured too (reached target or not), so a move or a second board in the tail is never skipped.
    roi: optional [x, y, w, h] the operator drew for this camera (AIO-337): observations whose tag centre is outside it are set aside (reported in
    measured.outside_roi) and take no part in any check; (a)-(c) then hold for the tags inside the ROI. None = the whole frame, as before."""
    P, need, cap = PREFLIGHT, PREFLIGHT['min_qualified_per_id'], PREFLIGHT['max_frames']
    work_s = 0.0           # seconds spent detecting / analysing; the time spent waiting for the next frame of a live stream is NOT in it (AIO-348)
    items, best, reached_at, stop = [], None, None, 'source_ended'      # one picture kept (frames may be a generator of 1080p images)

    def take(row, img, post_target):
        nonlocal best, work_s
        t1 = time.monotonic()
        it = _frame_item(row['seq'], row, img, P)
        it['post_target'] = post_target
        it['outside'] = [] if roi is None else [o for o in it['obs'] if not in_roi(o['centre'], roi)]
        if it['outside']:
            it['obs'] = [o for o in it['obs'] if in_roi(o['centre'], roi)]
        items.append(it)
        if img is not None and (best is None or len(it['obs']) > len(best[0]['obs'])):
            best = (it, img)
        work_s += time.monotonic() - t1
    it_frames = iter(frames)
    while True:
        if len(items) >= cap:
            stop = 'max_frames'
            break
        try:
            row, img = next(it_frames)
        except StopIteration:
            break
        take(row, img, False)
        t1 = time.monotonic()
        met = _target_met(items, P)
        work_s += time.monotonic() - t1
        if met:
            reached_at, stop = len(items), 'target_met'
            break
    info = {}
    leftover = []
    if settle is not None:
        leftover, info = settle()
    for row, img in leftover:
        take(row, img, reached_at is not None)
    if reached_at is None and leftover and _target_met(items, P):
        reached_at, stop = len(items), 'target_met'
    elif reached_at is None and len(items) >= cap:
        stop = 'max_frames'
    elif reached_at is None and info.get('stop'):
        stop = info['stop']
    n = len(items)
    undecodable = sum(i['undecodable'] for i in items)
    an = _analyse(items, P)
    tracks, cands, main, tag_stats = an['tracks'], an['cands'], an['main'], an['tag_stats']
    t_ns = [i['t_wall_ns'] for i in items if i.get('t_wall_ns') is not None]
    measured = {
        'frames_examined': n, 'frames_received': n, 'frames_used': n, 'frame_seqs': [i['seq'] for i in items],
        'frame_seq_first_last': [items[0]['seq'], items[-1]['seq']] if items else None,
        'target_reached': reached_at is not None, 'target_reached_after_frames': reached_at,
        'frames_received_after_target': sum(1 for i in items if i['post_target']), 'stop_reason': stop,
        'qualified_per_id_needed': need, 'max_frames': cap,
        'frame_span_s': _q((t_ns[-1] - t_ns[0]) / 1e9) if len(t_ns) > 1 else None, 'undecodable_frames': undecodable,
        'detection': 'full_frame_multiscale_no_roi', 'scales': list(P['scales']), 'detect_seconds': _q(work_s),
        'grab_seconds': info.get('grab_seconds'), 'grab_timeout_s': P['grab_timeout_s'] if settle is not None else None,
        'candidate_count': len(cands), 'candidates': cands, 'main_candidate': main,
        'tags': tag_stats, 'frames_with_each_id': {k: v['qualified_frames'] for k, v in tag_stats.items()},
        'tag_side_px': {k: v['side_px'] for k, v in tag_stats.items()},
        'tag_area_px2_min': min((v['area_px2']['min'] for v in tag_stats.values() if v['area_px2']), default=None),
        'foreign_tag_ids_seen': sorted({tr['id'] for tr in tracks if tr['id'] not in BOARD_IDS}),
        'ignored_unreliable_tracks': [{'id': tr['id'], 'centre_px': [_q(v) for v in tr['centre']], 'frames': tr['frames']} for tr in tracks if not tr['reliable'] and tr['id'] in BOARD_IDS],
        'dropped_detections': {k: sum(it['dropped'].get(k, 0) for it in items) for k in sorted({k for it in items for k in it['dropped']})},
        'note': 'tag stats are of the main candidate; the detector gives no confidence value, none is reported'}
    if roi is not None:
        outs = [o for it in items for o in it['outside']]
        pts = np.vstack([o['corners'] for o in outs]) if outs else None
        measured.update(detection='full_frame_multiscale_checked_inside_roi', roi_xywh=[_q(v) for v in roi], outside_roi={
            'observations': len(outs), 'frames': sum(1 for it in items if it['outside']), 'ids': sorted({o['id'] for o in outs}),
            'bbox_xywh_px': None if pts is None else [_q(v) for v in (*pts.min(0), *(pts.max(0) - pts.min(0)))],
            'meaning': 'scale-agreed tag observations whose centre is outside the operator ROI: reported, not part of any check (AIO-337, Owner 2026-12-14)'})
    reasons = []

    def add(code, message, **extra):
        reasons.append({'code': code, 'message': message, **extra})
    counts = {k: v['qualified_frames'] for k, v in tag_stats.items()}
    if reached_at is None and stop != 'max_frames' and (n < need or stop in ('grab_timeout', 'stream_ended')):
        add('too_few_frames', f'收幀不足：只收到 {n} 幀就結束（原因：{stop}；上限 {cap} 幀' + (f'、收幀逾時 {P["grab_timeout_s"]:g} 秒' if settle is not None else '') + f'），各 id 合格觀測數 {counts}，每個 id 需要 {need}', frames=n, stop_reason=stop)
    if undecodable:
        add('undecodable_frames', f'{undecodable}/{n} 幀影像無法解碼', frames=undecodable)
    dup = [c for c in cands if c['duplicate_ids']]
    if len(cands) > 1 or dup:
        add('multiple_candidates', f'偵測到多於一組候選板（共 {len(cands)} 組，或同一 id 在同組內重複）：' + '；'.join(f"第 {c['candidate']} 組 id {c['ids']}（各 id 出現幀數 {c['frames_per_id']}，位置 xywh {c['bbox_xywh_px']}）" for c in cands)
            + '；多板的證據不因出現次數低而忽略。' + ('這支相機沒有框選：把其他 tag 移出畫面，或在校正步驟框選（ROI）真正的校正板，框外的 tag 就不列入這項檢查' if roi is None
                                       else f'這些都在框選範圍 xywh {[_q(v) for v in roi]} 內：把框縮小到只含校正板，或把框內多餘的 tag 移走'), candidates=len(cands), candidate_list=cands)
    if not cands:
        add('no_board_detected', f'{n} 幀裡完全沒有清楚偵測到校正板的 tag（可能遮擋／模糊／太遠／不在畫面內；偵測器只回報有沒有偵測到，無法判斷是哪一種）', frames=n)
    elif len(cands) == 1 and not dup:
        miss = [i for i in BOARD_IDS if tag_stats[str(i)]['qualified_frames'] == 0 and not tag_stats[str(i)]['bad_shape_observations']]
        thin = {str(i): tag_stats[str(i)]['qualified_frames'] for i in BOARD_IDS if 0 < tag_stats[str(i)]['qualified_frames'] < need}
        bad = {str(i): tag_stats[str(i)]['bad_shape_observations'] for i in BOARD_IDS if tag_stats[str(i)]['bad_shape_observations'] and tag_stats[str(i)]['qualified_frames'] < need}
        if miss:
            add('missing_ids', f'整段收到的 {n} 幀都沒有清楚偵測到 id {miss}（可能遮擋／模糊；偵測器無法分辨）', missing_ids=miss)
        if thin:
            add('insufficient_presence', f'合格觀測累積不足（每個 id 需要 >= {need} 幀，已收 {n} 幀、上限 {cap} 幀）：' + '、'.join(f'id {k}：{v}' for k, v in thin.items())
                + '（觀測少不能直接判定是遮擋）' + (f'。錄影只有 {n} 幀就結束，還沒到上限：重錄時錄久一點（每支相機至少 {P["grab_timeout_s"]:g} 秒）' if stop == 'source_ended' and settle is None and n < cap else ''),
                qualified_frames=thin, need_frames=need)
        if bad:
            add('tag_too_small_or_bad_shape', f'tag 太小或形狀不合格的觀測（既有門檻：面積 >= {P["min_quad_area_px"]:g} px²、邊長比 >= {P["min_side_ratio"]:g}）：' + '、'.join(f'id {k}：{v} 次' for k, v in bad.items()), bad_observations=bad)
        moved = {k: v['corner_move_max_px'] for k, v in tag_stats.items() if v['corner_move_max_px'] is not None and v['corner_move_max_px'] > P['max_corner_shift_px']}
        if moved:
            add('corner_shift', f'不穩定：tag 角點在任意兩次觀測之間最大移動 {max(moved.values()):.1f} px，超過 {P["max_corner_shift_px"]:g} px（手機或板在動；缺幀不會洗掉位移）：' + '、'.join(f'id {k}：{v} px' for k, v in moved.items()), max_px=max(moved.values()), by_id=moved)
    ok = not reasons and reached_at is not None
    if not ok and not reasons:      # defensive: never a pass without the positive conditions
        add('too_few_frames', f'合格觀測累積不足：各 id {counts}，需要 {need}', frames=n)
    reasons.sort(key=lambda r: REASON_ORDER.index(r['code']))
    pub = [{'seq': it['seq'], 't_wall_ns': it['t_wall_ns'], 'undecodable': it['undecodable'], 'after_target': it['post_target'],
            'observations': [{'id': o['id'], 'track': o['_track'], 'scales': o['scales'], 'side_px': _q(o['side_px'])} for o in it['obs']], 'dropped': it['dropped'],
            **({} if roi is None else {'outside_roi': len(it['outside'])})} for it in items]
    out = {'camera': cam, 'status': 'pass' if ok else 'rejected', 'reasons': reasons, 'measured': measured, 'hints': [] if ok else HINTS, 'per_frame': pub}
    if best is None:
        return out, None
    out['overlay_seq'] = best[0]['seq']
    return out, {'image': best[1], 'tags': best[0]['obs'], 'entry': best[0], 'roi': roi, 'outside': best[0]['outside']}


def camera_not_available(cam, why):
    return {'camera': cam, 'status': 'rejected', 'reasons': [{'code': 'camera_not_available', 'message': why}], 'measured': {'frames_examined': 0}, 'hints': HINTS, 'per_frame': []}


def preflight(per_camera):
    """per_camera: {camera: preflight_camera result}. BOTH left and right must pass. -> the verdict part of the preflight document."""
    cams = {c: per_camera.get(c) or camera_not_available(c, '這支相機沒有初始影格（沒有錄到或沒有設定）；左右兩支相機都必須通過') for c in PREFLIGHT_CAMERAS}
    ok = all(v['status'] == 'pass' for v in cams.values())
    return {'schema': PREFLIGHT_SCHEMA, 'status': 'pass' if ok else 'rejected', 'required_cameras': list(PREFLIGHT_CAMERAS), 'required_ids': list(BOARD_IDS),
            'thresholds': dict(PREFLIGHT), 'threshold_origin': PREFLIGHT_ORIGIN,
            'meaning': 'visibility of the board in the initial frames only (full frame at several up-scales, no tag selection; for a camera with an operator ROI only the tags '
                       'inside it are checked, see measured.roi_xywh / outside_roi). A pass is NOT a calibration: the unchanged '
                       'calibration gates (four tags, ambiguity_ratio_min, min_accepted_frames, corner residual, consensus) are a separate result.',
            'cameras': cams}


def preflight_lines(doc):
    """Operator text (Traditional Chinese) for the CLI and the UI: per camera what was observed, why it is refused, the limits and what to do."""
    th, L = doc['thresholds'], []
    any_roi = any((doc['cameras'][c].get('measured') or {}).get('roi_xywh') for c in doc['required_cameras'])
    L.append(f"初始化板可見性預檢：{'通過' if doc['status'] == 'pass' else '拒絕'}（左右相機都要通過；全畫面 {th['scales'][0]}–{th['scales'][-1]} 倍偵測；"
             + ('有框選的相機只檢查框內的 tag，框外的不列入' if any_roi else '沒有框選：整張畫面只能有一組板') + '）')
    for c in doc['required_cameras']:
        v = doc['cameras'][c]
        m = v['measured']
        L.append(f"  {c}：{'通過' if v['status'] == 'pass' else '拒絕'}")
        if m.get('frames_examined'):
            tags = m.get('tags') or {}
            pres = '、'.join(f"id {k}：{t['qualified_frames']}" for k, t in tags.items())
            sides = [t['side_px'] for t in tags.values() if t.get('side_px')]
            side_txt = f"{min(s['min'] for s in sides):g}–{max(s['max'] for s in sides):g} px" if sides else '沒有量到'
            moves = [t['corner_move_max_px'] for t in tags.values() if t.get('corner_move_max_px') is not None]
            L.append(f"    實際觀測：收到並檢查 {m['frames_examined']} 幀（第 {m['frame_seq_first_last'][0]}–{m['frame_seq_first_last'][1]} 幀；停止原因 {m.get('stop_reason')}；{('收幀 ' + str(m['grab_seconds']) + ' 秒') if m.get('grab_seconds') is not None else '離線讀檔'}、偵測 {m.get('detect_seconds')} 秒），"
                     f"各 id 合格觀測數（需要 {th['min_qualified_per_id']}）{pres}；候選板 {m['candidate_count']} 組；tag 邊長 {side_txt}" + (f"；角點最大移動 {max(moves):g} px" if moves else ''))
        if m.get('roi_xywh'):
            o = m['outside_roi']
            L.append(f"    框選範圍 xywh {m['roi_xywh']}：" + (f"框外偵測到 id {o['ids']}（{o['frames']} 幀、共 {o['observations']} 次觀測，位置 xywh {o['bbox_xywh_px']}），依框選不列入檢查" if o['observations'] else '框外沒有偵測到其他 tag'))
        for r in v['reasons']:
            L.append(f"    原因 [{r['code']}]：{r['message']}")
    L.append(f"  門檻：id 0,1,2,3 各要累積 >= {th['min_qualified_per_id']} 個合格觀測（從開頭起收幀，上限 {th['max_frames']} 幀；即時收幀逾時 {th['grab_timeout_s']:g} 秒）、只能有一組候選板（任何可靠的第二板都拒絕；有框選的相機只算框內）、"
             f"tag 面積 >= {th['min_quad_area_px']:g} px² 且邊長比 >= {th['min_side_ratio']:g}、角點在任兩次觀測間移動 <= {th['max_corner_shift_px']:g} px")
    if doc['status'] != 'pass':
        L += ['  怎麼做：'] + [f'    - {h}' for h in HINTS]
        L.append('  預檢沒過：不開始定位、不回退歷史外參，不會產生位置或警報。偵測比例低只代表沒清楚偵測到，不等於確定遮擋。')
    else:
        L.append('  可見性通過不等於校正通過：原有校正品質門檻（四 tag、歧義比 >= 2、至少 10 張合格影格等）另外判定。')
    return L


def draw_preflight(img, tags, cam, status, reasons, path, roi=None, outside=()):
    """Diagnostic picture of one initial frame: every checked tag with its id (green on a passing camera, red otherwise) and the verdict.
    With an operator ROI (AIO-337): the ROI in yellow and the tags outside it, which are not checked, in grey."""
    im = img.copy()
    col = (0, 200, 0) if status == 'pass' else (0, 0, 255)
    if roi is not None:
        x, y, w, h = [int(round(v)) for v in roi]
        cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 255), 2)
        for t in outside:
            cv2.polylines(im, [np.round(t['corners']).astype(np.int32).reshape(-1, 1, 2)], True, (160, 160, 160), 2)
            cv2.putText(im, f"id{t['id']} outside ROI", tuple(int(v) for v in t['corners'][0] + [-4, -8]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 2, cv2.LINE_AA)
    for t in tags:
        cv2.polylines(im, [np.round(t['corners']).astype(np.int32).reshape(-1, 1, 2)], True, col, 3)
        cv2.putText(im, f"id{t['id']} {t['side_px']:.0f}px", tuple(int(v) for v in t['corners'][0] + [-4, -8]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
    text = [f"BOARD PREFLIGHT {cam}: {'PASS' if status == 'pass' else 'REJECTED'} ({'full frame, no ROI' if roi is None else 'checked inside the yellow ROI'})"] + [f"- {r['code']}" for r in reasons]
    for n, line in enumerate(text):
        cv2.putText(im, line, (12, 34 + 36 * n), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(im, line, (12, 34 + 36 * n), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2, cv2.LINE_AA)
    cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 92])


# ---------------------------------------------------------------- drawing
def draw_candidates(img, tags, chosen_group, layout, pose, K, D, path, diagnostic=False):
    """Every detected tag with its id: green = selected, red = excluded; the board model reprojected in yellow."""
    K, D = np.array(K, np.float64).reshape(3, 3), np.array(D, np.float64).reshape(-1)
    im = img.copy()
    chosen = {id(t) for t in (chosen_group or [])}
    for t in tags:
        sel = id(t) in chosen
        col = (0, 200, 0) if sel else (0, 0, 255)
        cv2.polylines(im, [np.round(t['corners']).astype(np.int32).reshape(-1, 1, 2)], True, col, 3)
        cv2.putText(im, f"id{t['id']}", tuple(int(v) for v in t['corners'][0] + [-4, -8]), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2, cv2.LINE_AA)
    if pose is not None:
        for i, obj in layout.items():
            p = X.project(obj, pose['R'], pose['t'], K, D)
            cv2.polylines(im, [np.round(p).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 1, cv2.LINE_AA)
    for n, text in enumerate(['green=selected  red=excluded  yellow=board model reprojected'] + (['CANDIDATE POSE DIAGNOSTIC - did NOT pass the full calibration gates (not used)'] if diagnostic else [])):
        cv2.putText(im, text, (12, 34 + 36 * n), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(im, text, (12, 34 + 36 * n), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255) if n else (0, 0, 0), 1 if not n else 2, cv2.LINE_AA)
    cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
