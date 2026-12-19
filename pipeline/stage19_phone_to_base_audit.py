"""Stage 19 slice 1 (AIO-286): audit of the phone->base_link extrinsics produced by the Owner's phone_to_base.py.

Checks geometric self-consistency only. Passing means the numbers agree with each other; it does NOT prove the
phones really are where the file says (5 cm is unverified; the board being unmoved is an unverified premise).
Offline, read-only on inputs; writes only a fresh output directory.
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
from stage14_intrinsics import git_head, prepare_output, sha256_file, StageError, versions  # noqa: E402
import stage16_board_extrinsics as B16  # noqa: E402

CONVENTION = 'T_A_B maps points from frame B to frame A using column vectors'
BOARD_FIELDS = ('board_id', 'family', 'tag_size_m', 'gap_x_m', 'gap_y_m', 'ids', 'tag_rotations_deg', 'pose_convention')
ORTHO_TOL, DET_TOL = 1e-6, 1e-6
ROT_TOL_DEG, TRANS_TOL_M, CHAIN_TOL = 0.5, 0.01, 1e-9  # consistency thresholds (same as stage17 adapter)
STAGE17_CONFIG = 'configs/stage17_owner_extrinsics.json'
STAGE17_RESULT = 'evidence/stage17-owner-extrinsics/AIO-276-20261211T193052Z/result.json'
CLAIM = '幾何一致，非實測正確；5 cm 未驗證；板固定且未搬動為未驗證前提'
LIMITS = {
    'zed_reprojection_rmse_px_recorded': 0.4371140363, 'tag_family': 'tag36h11', 'tag_ids': [0, 1, 2, 3],
    'board_unmoved': 'unverified_premise', 'right_marker_px_approx': 18.6, 'metric_5cm': 'unverified',
}


class Reject(Exception):
    pass


def check_matrix(name, M):
    try:
        T = np.asarray(M, float)
    except (TypeError, ValueError):
        raise Reject(f'{name}: not_numeric')
    if T.shape != (4, 4):
        raise Reject(f'{name}: shape {T.shape} is not 4x4')
    if not np.all(np.isfinite(T)):
        raise Reject(f'{name}: non_finite_value')
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-8, rtol=0):
        raise Reject(f'{name}: bottom_row_not_0001')
    R = T[:3, :3]
    if float(np.abs(R @ R.T - np.eye(3)).max()) > ORTHO_TOL:
        raise Reject(f'{name}: rotation_not_orthonormal')
    if abs(float(np.linalg.det(R)) - 1.0) > DET_TOL:
        raise Reject(f'{name}: determinant_not_plus_1 (reflection or scale)')
    return T


def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def rot_angle_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def pose_diff(A, B):
    return rot_angle_deg(A[:3, :3].T @ B[:3, :3]), float(np.linalg.norm(A[:3, 3] - B[:3, 3]))


def load(path):
    path = Path(path)
    payload = path.read_bytes()
    return json.loads(payload), sha256_file(path)


def check_header(name, rec):
    if rec.get('translation_unit') != 'm':
        raise Reject(f'{name}: unit_not_metre ({rec.get("translation_unit")!r})')
    if rec.get('transform_convention') != CONVENTION:
        raise Reject(f'{name}: transform_convention_mismatch')


def audit_geometry(p2b, phones, board_cal, intr_right=None, right_size=None):
    """Pure function. Raises Reject on any invalid input; otherwise returns the metrics dict."""
    for n, r in (('phone_to_base', p2b), ('phone_positions', phones), ('board_to_base', board_cal)):
        check_header(n, r)
    if p2b.get('base_frame') != 'base_link' or board_cal.get('base_frame') != 'base_link':
        raise Reject('base_frame_not_base_link')
    bd = board_cal['board']
    if any(bd.get(k) != phones['board'].get(k) for k in BOARD_FIELDS):
        raise Reject('board_definition_mismatch between board_to_base and phone_positions')
    if p2b.get('board_id') != bd['board_id']:
        raise Reject('board_id_mismatch in phone_to_base')

    Tbb = check_matrix('T_base_board', board_cal['T_base_board'])
    Tbz = check_matrix('T_base_zed', board_cal['T_base_zed'])
    Tzb = check_matrix('T_zed_board', board_cal['T_zed_board'])
    chain = pose_diff(Tbb, Tbz @ Tzb)
    if max(np.abs(Tbb - Tbz @ Tzb).max(), 0) > 1e-6:
        raise Reject(f'board chain T_base_board != T_base_zed @ T_zed_board (max abs {np.abs(Tbb - Tbz @ Tzb).max():.3g})')

    T = {}
    chain_rows = {}
    for s in ('left', 'right'):
        Tbp = check_matrix(f'T_base_phone.{s}', p2b['T_base_phone'][s])
        Tpp = check_matrix(f'{s}.T_board_phone', phones[s]['T_board_phone'])
        recomputed = Tbb @ Tpp
        res = float(np.abs(Tbp - recomputed).max())
        if res > 1e-9:
            raise Reject(f'{s}: T_base_phone != T_base_board @ T_board_phone (max abs {res:.3g})')
        T[s] = Tbp
        chain_rows[s] = {'max_abs_residual': res, 'position_base_m': Tbp[:3, 3].tolist()}

    Tlr_file = check_matrix('T_left_right', phones['T_left_right'])
    Tlr_base = inv(T['left']) @ T['right']
    rot, trans = pose_diff(Tlr_file, Tlr_base)
    # direction check: would the inverse match instead?
    rot_i, trans_i = pose_diff(inv(Tlr_file), Tlr_base)
    if (rot > ROT_TOL_DEG or trans > TRANS_TOL_M):
        if rot_i <= ROT_TOL_DEG and trans_i <= TRANS_TOL_M:
            raise Reject('matrix_direction_inverted: T_left_right matches inv(T_base_left)@T_base_right only when inverted')
        raise Reject(f'relative_pose_inconsistent rot_deg={rot:.3f} trans_m={trans:.4f}')

    pl, pr = T['left'][:3, 3], T['right'][:3, 3]
    baseline_base = float(np.linalg.norm(pl - pr))
    baseline_file = float(phones['baseline_m'])
    baseline_t = float(np.linalg.norm(Tlr_file[:3, 3]))
    if abs(baseline_base - baseline_file) > TRANS_TOL_M or abs(baseline_base - baseline_t) > TRANS_TOL_M:
        raise Reject(f'baseline_inconsistent base={baseline_base:.4f} file={baseline_file:.4f} T_left_right={baseline_t:.4f}')

    # Left optical centre in the Right camera frame (origin of Left frame, an assumption of the file semantics)
    T_right_from_left = inv(T['right']) @ T['left']
    c_right = (T_right_from_left @ np.array([0, 0, 0, 1.0]))[:3]
    c_right_file = (inv(Tlr_file) @ np.array([0, 0, 0, 1.0]))[:3]
    proj = {'point_in_right_frame_m': c_right.tolist(), 'depth_m': float(c_right[2]), 'in_front': bool(c_right[2] > 0),
            'pixel': None, 'in_image': None, 'image_size': list(right_size) if right_size else None,
            'point_diff_vs_T_left_right_m': float(np.linalg.norm(c_right - c_right_file))}
    if c_right[2] > 0 and intr_right is not None:
        K, D = intr_right
        px, _ = cv2.projectPoints(c_right.reshape(1, 1, 3), np.zeros(3), np.zeros(3), np.asarray(K, float), np.asarray(D, float))
        proj['pixel'] = px.reshape(2).tolist()
        if right_size:
            proj['in_image'] = bool(0 <= proj['pixel'][0] < right_size[0] and 0 <= proj['pixel'][1] < right_size[1])
    return {
        'chain_board': {'T_base_board_vs_T_base_zed_at_T_zed_board': {'rot_deg': chain[0], 'trans_m': chain[1]}},
        'phones': chain_rows,
        'baseline': {'from_base_positions_m': baseline_base, 'phone_positions_json_m': baseline_file, 'norm_T_left_right_translation_m': baseline_t},
        'relative': {'rot_deg_vs_T_left_right': rot, 'trans_m_vs_T_left_right': trans, 'rot_tol_deg': ROT_TOL_DEG, 'trans_tol_m': TRANS_TOL_M,
                     'inverse_control_rot_deg': rot_i, 'inverse_control_trans_m': trans_i},
        'right_projection_of_left_centre': proj,
    }


def draw(out, p2b, metrics, stage17_vis, size):
    S = 700
    img = np.full((S, 2 * S // 1 + 60, 3), 255, np.uint8)
    pts = {k: np.array(v['position_base_m'][:2]) for k, v in metrics['phones'].items()}
    allp = list(pts.values()) + [np.zeros(2)]
    lo, hi = np.min(allp, 0) - 0.5, np.max(allp, 0) + 0.5
    sc = (S - 80) / float(max(hi - lo))

    def tr(p):
        return int(40 + (p[0] - lo[0]) * sc), int(S - 40 - (p[1] - lo[1]) * sc)
    cv2.line(img, tr([lo[0], 0]), tr([hi[0], 0]), (200, 200, 200), 1)
    cv2.line(img, tr([0, lo[1]]), tr([0, hi[1]]), (200, 200, 200), 1)
    cv2.circle(img, tr([0, 0]), 6, (0, 0, 0), -1)
    cv2.putText(img, 'base_link (x right, y up, top view, m)', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    for k, col in (('left', (200, 80, 0)), ('right', (0, 0, 200))):
        p = pts[k]
        cv2.circle(img, tr(p), 7, col, -1)
        cv2.putText(img, f'{k} ({p[0]:.2f},{p[1]:.2f})', (tr(p)[0] + 8, tr(p)[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    cv2.line(img, tr(pts['left']), tr(pts['right']), (120, 120, 120), 1)
    cv2.putText(img, f'baseline {metrics["baseline"]["from_base_positions_m"]:.3f} m', (10, S - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    # right panel: Right image frame with predicted pixel and stage17 observation
    W, H = size
    f = (S - 80) / W
    ox = S + 20
    cv2.rectangle(img, (ox, 40), (ox + int(W * f), 40 + int(H * f)), (0, 0, 0), 1)
    cv2.putText(img, f'Right image {W}x{H}: predicted Left centre vs stage17 manual bbox', (ox, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    px = metrics['right_projection_of_left_centre']['pixel']
    if px:
        cv2.circle(img, (ox + int(px[0] * f), 40 + int(px[1] * f)), 5, (0, 0, 255), -1)
    obs = (stage17_vis or {}).get('observation') or {}
    if obs.get('bbox_xyxy'):
        x0, y0, x1, y1 = obs['bbox_xyxy']
        cv2.rectangle(img, (ox + int(x0 * f), 40 + int(y0 * f)), (ox + int(x1 * f), 40 + int(y1 * f)), (0, 160, 0), 1)
    cv2.putText(img, 'red: predicted  green: stage17 manual bbox', (ox, 50 + int(H * f) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imwrite(str(out), img)


def run(a):
    out = prepare_output(a.output_dir)
    p2b, p2b_sha = load(a.phone_to_base)
    phones, ph_sha = load(a.phone_positions)
    cal, cal_sha = load(a.board_calibration)
    # source traceability of the produced file
    src = p2b.get('source', {})
    trace = {'phone_positions': {'recorded_sha256': (src.get('phone_positions') or {}).get('sha256'), 'actual_sha256': ph_sha},
             'board_to_base': {'recorded_sha256': (src.get('board_to_base') or {}).get('sha256'), 'actual_sha256': cal_sha}}
    result = {'schema': 'stage19-phone-to-base-audit/1', 'ticket': 'AIO-286', 'head': git_head(), 'versions': versions(), 'claim': CLAIM,
              'limits': LIMITS, 'inputs': {'phone_to_base_sha256': p2b_sha, 'phone_positions_sha256': ph_sha, 'board_to_base_sha256': cal_sha}, 'source_trace': trace}
    status, reasons = 'passed', []
    try:
        for k, v in trace.items():
            if v['recorded_sha256'] != v['actual_sha256']:
                raise Reject(f'source_sha_mismatch: {k}')
        cfg = json.loads((ROOT / STAGE17_CONFIG).read_text(encoding='utf-8'))
        ig = B16.intrinsics_gate(cfg)
        intr = None
        if ig['passed'] and ig['cameras']['right'].get('K'):
            intr = (np.array(ig['cameras']['right']['K']), np.array(ig['cameras']['right']['D']))
        s17 = json.loads((ROOT / STAGE17_RESULT).read_text(encoding='utf-8'))
        vis = s17['visibility']
        size = tuple(vis['right_image_size'])
        m = audit_geometry(p2b, phones, cal, intr, size)
        result['metrics'] = m
        # compare with existing stage17 visibility marker
        pix = m['right_projection_of_left_centre']['pixel']
        prev = vis['left_optical_centre_in_right_frame']
        cmp_ = {'stage17_result': STAGE17_RESULT, 'stage17_result_sha256': sha256_file(ROOT / STAGE17_RESULT),
                'stage17_pixel': prev['pixel'], 'stage17_depth_m': prev['depth_m'], 'stage17_in_image': prev['in_image'],
                'stage17_observation_bbox_xyxy': vis['observation']['bbox_xyxy'], 'stage17_observation_lens_px': vis['observation']['lens_px'],
                'stage17_verdict': vis['comparison']['verdict'], 'intrinsics_source': ig['report'], 'intrinsics_passed': ig['passed']}
        if pix:
            cmp_['pixel_diff_vs_stage17_px'] = float(math.hypot(pix[0] - prev['pixel'][0], pix[1] - prev['pixel'][1]))
            x0, y0, x1, y1 = vis['observation']['bbox_xyxy']
            cmp_['predicted_inside_observed_bbox'] = bool(x0 <= pix[0] <= x1 and y0 <= pix[1] <= y1)
            cmp_['distance_to_lens_px'] = float(math.hypot(pix[0] - vis['observation']['lens_px'][0], pix[1] - vis['observation']['lens_px'][1]))
        else:
            cmp_['not_comparable'] = 'no projection (no intrinsics or behind camera)'
        result['visibility_comparison'] = cmp_
        result['meaning'] = ('Matrix identities (chain, relative pose) hold by construction of the same two T_board_phone inputs; they are NOT evidence of 5 cm accuracy. '
                             'The only observation-side check is the stage17 manual Right bbox, which tests direction/visibility only.')
        draw(out / 'phones_and_right_projection.png', p2b, m, vis, size)
    except Reject as e:
        status, reasons = 'rejected', [str(e)]
    result.update({'status': status, 'reasons': reasons})
    (out / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    files = {str(p.relative_to(out)): sha256_file(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    (out / 'manifest.json').write_text(json.dumps({'outputs_sha256': files, 'tool_sha256': sha256_file(Path(__file__))}, indent=2) + '\n', encoding='utf-8')
    print(f'{status}: {out}')
    return 0 if status == 'passed' else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--phone-to-base', required=True, type=Path)
    ap.add_argument('--phone-positions', required=True, type=Path)
    ap.add_argument('--board-calibration', required=True, type=Path)
    ap.add_argument('--output-dir', required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        return run(a)
    except StageError as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
