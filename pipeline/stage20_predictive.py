"""AIO-357: short-horizon predictive overlap between the ESTIMATED arm range and the ESTIMATED person range (MOCK stop only).

Pure logic (numpy + stage18 forward kinematics): no ROS, no ssh, nothing is sent to the arm. Read-only inputs: /joint_states rows (position rad,
velocity rad/s) and the person-motion records of stage20_sync_3d.MotionRecorder (AIO-356).

Time base: tau = the frame time (session seconds, ROG receive time). Every sample offset s in [0, horizon] means the instant tau + s, for the arm AND the
person: the arm joints are extrapolated from the newest arm sample (time t_a) to tau + s, the person goes linearly from its filtered position to the
end point of its own prediction. A danger is a same-instant overlap. Everything here is `estimated`, never measured.

Arm: q(tau + s) = q_a + v * (tau + s - t_a), clamped to the URDF joint limits. v is the fresh velocity of the newest sample (rad/s, joints joint_1..joint_6 as
the URDF names them); when it is missing or not finite, the explicit finite difference of the two newest VALID samples (dt <= diff_max_dt_s) is used;
otherwise there is NO prediction (a missing velocity is never read as 'standing still'). A time that goes backwards in the arm stream makes the
prediction unavailable until a newer sample arrives. Source life is NOT extended by the horizon: the caller refuses an arm older than source_stale_s.
Between the finite samples the envelope is widened by the largest displacement of any box corner of the arm between neighbouring samples (full step,
conservative for the linear case) and, for the person, by the person's own step; it is a bound for small steps, NOT a continuous-time proof.
"""
import math

import numpy as np

import stage18_danger_zone as dz

SCHEMA = 'stage20-predictive/1'
JOINT_UNITS = {'position': 'rad', 'velocity': 'rad/s'}
DEFAULTS = {'horizon_s': 0.5, 'max_step_s': 0.05, 'diff_max_dt_s': 0.25, 'max_samples': 200}


def check_params(p):
    """Validated predictive parameters (defaults filled in). Raises ValueError for a non-finite / non-positive value."""
    out = {**DEFAULTS, **(p or {})}
    for k in DEFAULTS:
        v = out[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f'realtime.predictive.{k} must be a finite number > 0')
    out['max_samples'] = int(out['max_samples'])
    if math.ceil(out['horizon_s'] / out['max_step_s'] - 1e-9) > out['max_samples']:
        raise ValueError('realtime.predictive: horizon_s / max_step_s exceeds max_samples')
    out['enabled'] = bool((p or {}).get('enabled', True))
    return out


def _finite_list(v, n):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        return None
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            return None
    return [float(x) for x in v]


def parse_velocity(names, name_map, want, velocity):
    """joint_state `velocity` (rad/s, same order as `name`) -> ({joint: rad/s} for the URDF joints `want`, None) or (None, reason).
    Reasons: velocity_missing (empty / absent / wrong length / a wanted joint absent), velocity_not_finite (a value is None, NaN, inf, bool, text)."""
    if not velocity:
        return None, 'velocity_missing'
    if not isinstance(velocity, (list, tuple)) or len(velocity) != len(names or []):
        return None, 'velocity_missing'
    mapped = [name_map.get(n, n) for n in names]
    out = {}
    for n, x in zip(mapped, velocity):
        if n in want:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                return None, 'velocity_not_finite'
            out[n] = float(x)
    if set(out) != set(want):
        return None, 'velocity_missing'
    return out, None


def choose_velocity(rows, params):
    """rows: oldest..newest [{'t', 'q', 'v' (dict | None), 'v_reason'}] with strictly increasing t. Returns (v dict, source, None) or (None, None, reason).
    Source 'reported_velocity' (newest sample) or 'finite_difference_of_two_samples' (newest two, explicit)."""
    if not rows:
        return None, None, 'no_arm_sample'
    new = rows[-1]
    if new['v'] is not None:
        return dict(new['v']), 'reported_velocity', None
    if len(rows) >= 2:
        old = rows[-2]
        dt = new['t'] - old['t']
        if 0 < dt <= params['diff_max_dt_s']:
            if set(old['q']) == set(new['q']):
                return {n: (new['q'][n] - old['q'][n]) / dt for n in new['q']}, 'finite_difference_of_two_samples', None
    return None, None, new.get('v_reason') or 'velocity_missing'


def extrapolate_q(q, v, dt, limits):
    """q + v*dt per joint, clamped to the URDF limit (an arm cannot pass it). Returns (q', joints that were clamped)."""
    out, clamped = {}, []
    for n, x in q.items():
        y = x + v[n] * dt
        lim = limits.get(n)
        if lim is not None:
            lo, hi = lim[0] + 1e-9, lim[1] - 1e-9
            if y < lo or y > hi:
                y = min(max(y, lo), hi)
                clamped.append(n)
        out[n] = float(y)
    return out, clamped


def offsets(horizon_s, max_step_s):
    n = max(1, int(math.ceil(horizon_s / max_step_s - 1e-9)))
    return [horizon_s * i / n for i in range(n + 1)]


def arm_envelope(model, geoms, rows, tau, params):
    """Estimated arm range over [tau, tau + horizon]. rows: the newest samples (see choose_velocity). Returns a dict with 'available'. When available:
    offsets s, per sample the link box centres C (S,L,3) / axes A (S,L,3,3), widening `margin_m` (S,), joint position / velocity / displacement, range."""
    base = {'schema': SCHEMA, 'basis': 'estimated', 'horizon_s': params['horizon_s'], 'max_step_s': params['max_step_s'], 'joint_units': JOINT_UNITS}
    v, source, why = choose_velocity(rows, params)
    if v is None:
        return {**base, 'available': False, 'reason': 'arm_' + why}
    new = rows[-1]
    limits = {n: j['limits'] for n, j in model['joints'].items()}
    names = dz.controlled_joints(model)
    s_list = offsets(params['horizon_s'], params['max_step_s'])
    C, A, clamped = [], [], set()
    try:
        for s in s_list:
            q, cl = extrapolate_q(new['q'], v, tau + s - new['t'], limits)
            clamped.update(cl)
            poses = dz.forward_kinematics(model, q)
            obb = [dz.obb_in_base(poses, g) for g in geoms]
            C.append([o['center_m'] for o in obb])
            A.append([o['axes'] for o in obb])
    except dz.DangerZoneError as e:
        return {**base, 'available': False, 'reason': 'arm_extrapolation_invalid', 'detail': str(e)}
    C, A = np.array(C, float), np.array(A, float)
    H = np.array([g['obb_half_extents_m'] for g in geoms], float)
    signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
    corners = C[:, :, None, :] + np.einsum('ck,lk,slki->slci', signs, H, A)      # (S, L, 8, 3)
    step = np.zeros(len(s_list))
    if len(s_list) > 1:
        d = np.linalg.norm(np.diff(corners, axis=0), axis=3).max(axis=(1, 2))   # largest corner displacement between neighbouring samples
        step[:-1] = np.maximum(step[:-1], d)
        step[1:] = np.maximum(step[1:], d)
    q0, _ = extrapolate_q(new['q'], v, tau - new['t'], limits)
    q1, _ = extrapolate_q(new['q'], v, tau + params['horizon_s'] - new['t'], limits)
    lo = (corners.min(axis=(1, 2)) - step[:, None]).min(axis=0)
    hi = (corners.max(axis=(1, 2)) + step[:, None]).max(axis=0)
    last = len(geoms) - 1
    return {**base, 'available': True, 'reason': None, 'velocity_source': source, 'offsets_s': s_list, 'C': C, 'A': A, 'H': H, 'margin_m': step,
            'links': [g['link'] for g in geoms], 'sample_time_s': new['t'], 'extrapolation_from_sample_s': float(tau - new['t']),
            'extrapolation_span_s': float(tau + params['horizon_s'] - new['t']), 'clamped_joints': sorted(clamped),
            'joint_position_rad': {n: new['q'][n] for n in names}, 'joint_velocity_rad_s': {n: v[n] for n in names},
            'joint_position_at_tau_rad': q0, 'joint_position_at_horizon_rad': q1,
            'joint_displacement_rad': {n: q1[n] - q0[n] for n in names},
            'last_link_displacement_m': float(np.linalg.norm(C[-1, last] - C[0, last])),
            'range_min_m': [float(x) for x in lo], 'range_max_m': [float(x) for x in hi],
            'range_meaning': 'axis-aligned box of every arm link box corner over the sampled instants, widened by the largest corner step between samples',
            'limits': 'finite samples + a corner-step widening: a bound for small steps, not a continuous-time proof; velocity is held constant over the horizon'}


def public(env):
    """The JSON-able part of an arm envelope (no arrays)."""
    return {k: v for k, v in env.items() if k not in ('C', 'A', 'H', 'margin_m', 'offsets_s')}


def person_check(env, rec, buffer_m, tau, use_sigma=True):
    """Same-instant overlap of the person's estimated range with the arm's estimated range for ONE person point record (MotionRecorder).
    Returns {'state': 'danger' | 'clear' | 'unknown', 'reason', ...}. unknown = no usable prediction (never clear)."""
    if rec is None or not rec.get('valid'):
        return {'state': 'unknown', 'reason': 'person_prediction_unavailable:no_valid_record'}
    if not (0 <= tau - rec['tau'] <= rec['max_age_s'] + 1e-9):
        return {'state': 'unknown', 'reason': 'person_prediction_unavailable:record_stale_or_from_the_future'}
    pr = rec.get('prediction')
    if not pr or rec.get('velocity_mps') is None:
        return {'state': 'unknown', 'reason': 'person_prediction_unavailable:' + str(rec.get('reason') or 'no_velocity')}
    if not env.get('available'):
        return {'state': 'unknown', 'reason': 'arm_prediction_unavailable:' + str(env.get('reason'))}
    hp = float(pr['horizon_s'])
    p0, p1 = np.asarray(rec['position_m'], float), np.asarray(pr['xyz_end_m'], float)
    k = float(pr['k_sigma'])
    s0 = np.asarray(pr.get('sigma_now_m') or [0.0] * 3, float)
    s1 = np.asarray(pr['sigma_end_m'], float)
    if not (np.isfinite(p0).all() and np.isfinite(p1).all() and np.isfinite(s1).all() and np.isfinite(s0).all()):
        return {'state': 'unknown', 'reason': 'person_prediction_unavailable:not_finite'}
    s_arr = np.asarray(env['offsets_s'], float)
    keep = s_arr <= hp + 1e-9
    s_use = s_arr[keep]
    f = s_use / hp
    P = p0[None, :] + f[:, None] * (p1 - p0)[None, :]
    rad = k * np.max(s0[None, :] + f[:, None] * (s1 - s0)[None, :], axis=1)
    if not use_sigma:      # AIO-370 (realtime.confirm.sigma_shift false): the ESTIMATED path only, like the current-pose distances; the
        rad = np.zeros(len(s_use))      # 2-sigma radius (about 0.4 m at 0.5 s for a two-phone person) made a person standing 0.5 m away a predicted overlap
    if len(s_use) > 1:      # the person moves in a straight line between the samples: half a step to the nearest sample
        pstep = np.linalg.norm(np.diff(P, axis=0), axis=1)
        rad_step = np.zeros(len(s_use))
        rad_step[:-1] = np.maximum(rad_step[:-1], pstep / 2)
        rad_step[1:] = np.maximum(rad_step[1:], pstep / 2)
        rad = rad + rad_step
    C, A, H = env['C'][keep], env['A'][keep], env['H']
    local = np.einsum('slki,sli->slk', A, P[:, None, :] - C)
    d = np.linalg.norm(np.maximum(np.abs(local) - H[None], 0.0), axis=2)       # (S, L) point to solid box
    clearance = d - (buffer_m + rad[:, None] + env['margin_m'][keep][:, None])  # <= 0 : overlap of the widened ranges
    i, l = np.unravel_index(int(np.argmin(clearance)), clearance.shape)
    over = bool(clearance[i, l] <= 1e-9)
    hit = np.flatnonzero(clearance.min(axis=1) <= 1e-9)
    lo = np.minimum(P.min(axis=0) - rad.max(), P.min(axis=0))
    hi = np.maximum(P.max(axis=0) + rad.max(), P.max(axis=0))
    return {'state': 'danger' if over else 'clear', 'reason': 'predicted_overlap' if over else None, 'basis': 'estimated',
            'horizon_s': float(s_use[-1]), 'samples': int(len(s_use)), 'tau': float(tau),
            'min_clearance_m': float(clearance[i, l]), 'at_offset_s': float(s_use[i]), 'first_overlap_offset_s': float(s_use[hit[0]]) if hit.size else None, 'nearest_link': env['links'][int(l)], 'buffer_m': float(buffer_m),
            'person_radius_max_m': float(rad.max()), 'person_range_min_m': [float(x) for x in lo], 'person_range_max_m': [float(x) for x in hi],
            'person_position_m': [float(x) for x in p0], 'person_velocity_mps': rec['velocity_mps'], 'person_displacement_m': [float(x) for x in (p1 - p0)]}
