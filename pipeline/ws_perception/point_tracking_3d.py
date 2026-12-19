"""3-D body-point observations and Kalman tracking in one metric frame (AIO-289).

One framework for one camera now and two cameras later:

* ``CameraModel``            pinhole + plumb_bob camera with a pose in the metric frame (e.g. ``base_link``).
* ``solve_body_points``      per-frame 3-D observation of ``hip`` / ``head`` from every synchronised pixel that is available
                             (any number of cameras) plus an OPTIONAL upright-torso prior. With two views of a point the pixels
                             alone fix it (``two_view``). With one view the depth comes only from the prior
                             (``single_view_torso_prior``) - that scale is an ASSUMPTION and is labelled as such.
* ``PersonScale``            head-hip length of each person MEASURED at the two-view moments; it replaces the assumed population
                             length in that person's single-view observations (AIO-331). Assumed / measured is labelled per point.
* ``PointTracker3D``         constant-velocity Kalman filter ``[x, y, z, vx, vy, vz]`` per key, fed with those observations
                             (position + 3x3 covariance), with Mahalanobis gating, coasting and prediction.

Pure numpy. Transforms are ``T_A_B`` (maps points of frame B into frame A, column vectors), unit metres.
"""
from dataclasses import dataclass
import math

import numpy as np

POINTS = ('hip', 'head')
CHI2_3DOF = {0.95: 7.814727903251179, 0.99: 11.344866730144373, 0.999: 16.26623619623813}

DEFAULT_TORSO_PRIOR = {
    'vertical_offset_m': 0.68,   # head proxy (mean of face keypoints) above the hip midpoint for an upright torso; ASSUMPTION
    'sigma_vertical_m': 0.07,    # 1 sigma of that length between adults; ASSUMPTION
    'sigma_horizontal_m': 0.20,  # 1 sigma of the horizontal head-hip offset (leaning); ASSUMPTION
}
DEFAULT_PERSON_SCALE = {
    'min_samples': 5,        # two-view head + hip samples of one person before the measured length replaces the assumed one
    'window': 50,            # newest samples kept per person
    'sigma_floor_m': 0.03,   # lower bound of the 1 sigma used with a measured length (head proxy wobble between frames); ASSUMPTION
    'min_length_m': 0.45,    # a sample outside [min, max] is discarded (wrong association or keypoint), not a body length
    'max_length_m': 0.95,
}
DEFAULT_FILTER = {
    'accel_noise_std_mps2': 1.0,      # white-acceleration process noise, 1 sigma; modelling assumption
    'initial_velocity_std_mps': 1.0,  # P0 velocity block, 1 sigma; modelling assumption
    'gate_probability': 0.999,        # chi-square gate, 3 dof
    'max_coast_s': 1.0,               # no valid measurement for longer than this => lost
}


class GeometryError(ValueError):
    pass


def _rigid(T, name):
    T = np.asarray(T, float)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)) or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-9):
        raise GeometryError(f'{name}: not a finite 4x4 homogeneous matrix')
    R = T[:3, :3]
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-6) or abs(np.linalg.det(R) - 1.0) > 1e-6:
        raise GeometryError(f'{name}: rotation is not orthonormal / right-handed')
    return T


@dataclass(frozen=True)
class CameraModel:
    camera_id: str
    K: np.ndarray
    D: np.ndarray            # plumb_bob k1, k2, p1, p2, k3
    T_frame_cam: np.ndarray  # camera (OpenCV optical: x right, y down, z forward) -> metric frame
    size: tuple              # (width, height)

    @staticmethod
    def build(camera_id, K, D, T_frame_cam, size):
        K = np.asarray(K, float).reshape(3, 3)
        D = np.asarray(D, float).reshape(-1)
        if D.size != 5 or not np.all(np.isfinite(K)) or not np.all(np.isfinite(D)) or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise GeometryError(f'{camera_id}: K must be finite 3x3 with positive focal lengths and D 5 plumb_bob coefficients')
        if len(size) != 2 or size[0] <= 0 or size[1] <= 0:
            raise GeometryError(f'{camera_id}: bad image size')
        return CameraModel(camera_id, K, D, _rigid(T_frame_cam, f'T_frame_{camera_id}'), (int(size[0]), int(size[1])))

    @property
    def centre(self):
        return self.T_frame_cam[:3, 3]

    def _distort(self, x, y):
        k1, k2, p1, p2, k3 = self.D
        r2 = x * x + y * y
        rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        return x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y

    def project(self, P):
        """Metric-frame point -> (pixel (u, v), depth along the optical axis). Depth <= 0 means behind the camera."""
        R, t = self.T_frame_cam[:3, :3], self.T_frame_cam[:3, 3]
        pc = R.T @ (np.asarray(P, float) - t)
        z = pc[2]
        if z <= 1e-9:
            return np.array([math.nan, math.nan]), float(z)
        xd, yd = self._distort(pc[0] / z, pc[1] / z)
        return np.array([self.K[0, 0] * xd + self.K[0, 2], self.K[1, 1] * yd + self.K[1, 2]]), float(z)

    def ray(self, pixel):
        """Pixel -> (origin, unit direction) in the metric frame. Undistortion by fixed-point iteration (as OpenCV)."""
        xd = (pixel[0] - self.K[0, 2]) / self.K[0, 0]
        yd = (pixel[1] - self.K[1, 2]) / self.K[1, 1]
        k1, k2, p1, p2, k3 = self.D
        x, y = xd, yd
        for _ in range(30):
            r2 = x * x + y * y
            rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
            x = (xd - (2 * p1 * x * y + p2 * (r2 + 2 * x * x))) / rad
            y = (yd - (p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)) / rad
        d = self.T_frame_cam[:3, :3] @ np.array([x, y, 1.0])
        return self.centre.copy(), d / np.linalg.norm(d)


def ray_gap(o1, d1, o2, d2):
    """Closest approach of two rays: (gap m, midpoint, depth along ray 1, depth along ray 2)."""
    w = o1 - o2
    b = float(d1 @ d2)
    den = 1.0 - b * b
    if den < 1e-12:
        return math.inf, None, math.nan, math.nan
    s = (b * (d2 @ w) - (d1 @ w)) / den
    u = ((d2 @ w) - b * (d1 @ w)) / den
    p1, p2 = o1 + s * d1, o2 + u * d2
    return float(np.linalg.norm(p1 - p2)), (p1 + p2) / 2, float(s), float(u)


def solve_body_points(pixel_obs, prior=None, up=(0.0, 0.0, 1.0), calibration_sigma_m=0.0, max_sigma_m=1.5, max_reproj_px=None):
    """Per-frame 3-D observation of hip / head in the metric frame.

    pixel_obs: list of {'camera': CameraModel, 'point': 'hip'|'head', 'pixel': (u, v), 'sigma_px': float}; all pixels must belong
               to the same person at the same (synchronised) time.
    prior:     None or {'vertical_offset_m', 'sigma_vertical_m', 'sigma_horizontal_m'}: head = hip + offset * up + N(0, .).
    Returns {'points': {name: {'xyz', 'cov', 'n_views', 'method', 'sigma_max_m', 'sigma_axis'}}, 'rejected': {name: reason},
             'max_reproj_px', 'prior_residual_m', 'prior_used'}.
    A point seen by one camera without a usable prior partner is rejected (depth is not observable) - never guessed.
    """
    up = np.asarray(up, float)
    up = up / np.linalg.norm(up)
    obs = {n: [o for o in pixel_obs if o['point'] == n] for n in POINTS}
    for o in pixel_obs:
        if o['point'] not in POINTS:
            raise GeometryError(f'unknown point {o["point"]!r}')
        if not (np.all(np.isfinite(o['pixel'])) and o['sigma_px'] > 0 and math.isfinite(o['sigma_px'])):
            raise GeometryError('pixel observation must be finite with sigma_px > 0')
    views = {n: len({o['camera'].camera_id for o in obs[n]}) for n in POINTS}
    rejected, names = {}, []
    use_prior = prior is not None and views['hip'] >= 1 and views['head'] >= 1
    for n in POINTS:
        if views[n] == 0:
            rejected[n] = 'no_pixel_observation'
        elif views[n] == 1 and not use_prior:
            rejected[n] = 'single_view_depth_unobservable_no_prior_partner' if prior is not None else 'single_view_depth_unobservable'
        else:
            names.append(n)
    out = {'points': {}, 'rejected': rejected, 'max_reproj_px': None, 'prior_residual_m': None, 'prior_used': bool(use_prior and names)}
    if not names:
        return out
    # ---- initial guess
    x0 = {}
    for n in names:
        if views[n] >= 2:
            a, b = next((a, b) for a in obs[n] for b in obs[n] if a['camera'].camera_id != b['camera'].camera_id)
            gap, mid, s, u = ray_gap(*a['camera'].ray(a['pixel']), *b['camera'].ray(b['pixel']))
            if mid is None or s <= 0 or u <= 0:
                rejected[n] = 'two_view_rays_parallel_or_behind_camera'
            else:
                x0[n] = mid
    off = None if prior is None else prior['vertical_offset_m'] * up
    if use_prior:
        if 'hip' in x0 and 'head' not in x0 and 'head' not in rejected:
            o, d = obs['head'][0]['camera'].ray(obs['head'][0]['pixel'])
            x0['head'] = o + max(float(d @ (x0['hip'] + off - o)), 0.1) * d
        elif 'head' in x0 and 'hip' not in x0 and 'hip' not in rejected:
            o, d = obs['hip'][0]['camera'].ray(obs['hip'][0]['pixel'])
            x0['hip'] = o + max(float(d @ (x0['head'] - off - o)), 0.1) * d
        elif not x0 and not rejected:
            oh, dh = obs['head'][0]['camera'].ray(obs['head'][0]['pixel'])
            op, dp = obs['hip'][0]['camera'].ray(obs['hip'][0]['pixel'])
            sol, *_ = np.linalg.lstsq(np.stack([dh, -dp], axis=1), off - (oh - op), rcond=None)
            if sol[0] <= 0.05 or sol[1] <= 0.05:
                rejected['hip'] = rejected['head'] = 'torso_prior_inconsistent_with_rays'
            else:
                x0['head'], x0['hip'] = oh + sol[0] * dh, op + sol[1] * dp
    names = [n for n in names if n in x0]
    for n in POINTS:
        if n not in names and n not in rejected:
            rejected[n] = 'partner_point_rejected'
    use_prior = use_prior and len(names) == 2
    out['prior_used'] = bool(use_prior)
    if not names or any(views[n] == 1 for n in names) and not use_prior:
        for n in names:
            rejected.setdefault(n, 'single_view_depth_unobservable')
        return out
    idx = {n: slice(3 * i, 3 * i + 3) for i, n in enumerate(names)}
    x = np.concatenate([x0[n] for n in names])
    if use_prior:
        e1 = np.cross(up, [1.0, 0.0, 0.0])
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.cross(up, [0.0, 1.0, 0.0])
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(up, e1)
        W = np.stack([e1 / prior['sigma_horizontal_m'], e2 / prior['sigma_horizontal_m'], up / prior['sigma_vertical_m']])

    def residual(v):
        r = []
        for n in names:
            for o in obs[n]:
                uv, z = o['camera'].project(v[idx[n]])
                r.extend(((uv - np.asarray(o['pixel'], float)) / o['sigma_px']) if z > 0 else [1e6, 1e6])
        if use_prior:
            r.extend(W @ (v[idx['head']] - v[idx['hip']] - off))
        return np.asarray(r, float)

    def jac(v):
        J = np.empty((residual(v).size, v.size))
        for k in range(v.size):
            h = np.zeros(v.size)
            h[k] = 1e-5
            J[:, k] = (residual(v + h) - residual(v - h)) / 2e-5
        return J

    lam, r = 1e-3, residual(x)
    for _ in range(50):
        J = jac(x)
        A, g = J.T @ J, J.T @ r
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
        r_new = residual(x + step)
        if r_new @ r_new < r @ r:
            x, r, lam = x + step, r_new, max(lam / 10, 1e-9)
            if np.linalg.norm(step) < 1e-7:
                break
        else:
            lam *= 10
            if lam > 1e8:
                break
    J = jac(x)
    try:
        C = np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        for n in names:
            rejected[n] = 'degenerate_geometry'
        return out
    reproj = 0.0
    for n in names:
        for o in obs[n]:
            uv, z = o['camera'].project(x[idx[n]])
            if z <= 0:
                rejected[n] = 'solution_behind_camera'
            else:
                reproj = max(reproj, float(np.linalg.norm(uv - np.asarray(o['pixel'], float))))
    out['max_reproj_px'] = reproj
    if use_prior:
        out['prior_residual_m'] = [float(c) for c in (x[idx['head']] - x[idx['hip']] - off)]
    for n in names:
        if n in rejected:
            continue
        cov = C[idx[n], idx[n]] + (calibration_sigma_m ** 2) * np.eye(3)
        cov = (cov + cov.T) / 2
        w, V = np.linalg.eigh(cov)
        if not np.all(np.isfinite(w)) or w.min() <= 0:
            rejected[n] = 'covariance_not_positive_definite'
        elif math.sqrt(w.max()) > max_sigma_m:
            rejected[n] = f'depth_sigma_exceeds_{max_sigma_m}m'
        elif max_reproj_px is not None and reproj > max_reproj_px:
            rejected[n] = f'reprojection_exceeds_{max_reproj_px}px'
        else:
            out['points'][n] = {'xyz': x[idx[n]].copy(), 'cov': cov, 'n_views': views[n],
                                'method': 'two_view' if views[n] >= 2 else 'single_view_torso_prior',
                                'sigma_max_m': float(math.sqrt(w.max())), 'sigma_axis': V[:, -1].copy()}
    return out


class PersonScale:
    """Per-person head-hip length (m) measured where two cameras see both points (pixels only, no prior), AIO-331.

    The single-view depth is range = length / apparent size, so a wrong length is a depth error of the same percentage on EVERY single-view frame
    of that person: a constant bias the Kalman filter cannot remove. ``add(key, length)`` stores a two-view sample; ``prior(key, default)`` returns
    (prior dict for solve_body_points, 'measured' | 'assumed'): the median of the person's samples with their robust spread once min_samples exist,
    else the unchanged default (population ASSUMPTION). The length is the 3-D head-hip distance, which does not change when the person leans.
    """

    def __init__(self, params=None):
        p = {**DEFAULT_PERSON_SCALE, **{k: v for k, v in (params or {}).items() if k not in ('note', 'source')}}
        for k, v in p.items():
            if k not in DEFAULT_PERSON_SCALE or not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0:
                raise ValueError(f'person_scale.{k} must be a known finite positive number')
        if p['min_length_m'] >= p['max_length_m'] or int(p['min_samples']) != p['min_samples'] or int(p['window']) != p['window'] or p['window'] < p['min_samples']:
            raise ValueError('person_scale: min_length_m < max_length_m, integer min_samples <= integer window required')
        self.params, self._s = p, {}

    def add(self, key, length_m):
        """True when the sample was stored."""
        p = self.params
        if key is None or not isinstance(length_m, (int, float)) or not math.isfinite(length_m) or not p['min_length_m'] <= length_m <= p['max_length_m']:
            return False
        v = self._s.setdefault(key, [])
        v.append(float(length_m))
        del v[:-int(p['window'])]
        return True

    def get(self, key):
        v = self._s.get(key)
        if not v or len(v) < self.params['min_samples']:
            return None
        a = np.asarray(v)
        med = float(np.median(a))
        return {'length_m': med, 'sigma_m': max(self.params['sigma_floor_m'], 1.4826 * float(np.median(np.abs(a - med)))), 'n': len(v)}

    def prior(self, key, default):
        m = self.get(key) if default is not None else None
        if m is None:
            return default, 'assumed'
        return {**default, 'vertical_offset_m': m['length_m'], 'sigma_vertical_m': m['sigma_m']}, 'measured'

    def keep_only(self, keys):
        for k in [k for k in self._s if k not in keys]:
            del self._s[k]


class PointTracker3D:
    """Constant-velocity Kalman filter per key. State [x, y, z, vx, vy, vz] (m, m/s); measurement = 3-D position with its covariance.

    ``update(key, t, xyz, cov)`` -> estimate dict; ``xyz=None`` means "no measurement at t" (predict only / coast).
    ``predict(key, t)`` returns the predicted state at ``t`` without changing the track (for look-ahead).
    Status: init | updated | rejected_outlier | predicted | lost | no_track | rejected_time.
    """

    def __init__(self, params=None):
        p = {**DEFAULT_FILTER, **(params or {})}
        for k in ('accel_noise_std_mps2', 'initial_velocity_std_mps', 'max_coast_s'):
            if not isinstance(p[k], (int, float)) or isinstance(p[k], bool) or not math.isfinite(p[k]) or p[k] <= 0:
                raise ValueError(f'{k} must be a finite positive number')
        if p['gate_probability'] not in CHI2_3DOF:
            raise ValueError(f'gate_probability must be one of {sorted(CHI2_3DOF)}')
        self.params, self.gate_d2, self._tr = p, CHI2_3DOF[p['gate_probability']], {}

    def _FQ(self, dt):
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        q = self.params['accel_noise_std_mps2'] ** 2
        Q = np.zeros((6, 6))
        Q[:3, :3] = q * dt ** 4 / 4 * np.eye(3)
        Q[:3, 3:] = Q[3:, :3] = q * dt ** 3 / 2 * np.eye(3)
        Q[3:, 3:] = q * dt ** 2 * np.eye(3)
        return F, Q

    def _propagate(self, x, P, dt):
        F, Q = self._FQ(dt)
        P = F @ P @ F.T + Q
        return F @ x, (P + P.T) / 2

    @staticmethod
    def _est(status, t, tr, **kw):
        has = tr is not None and tr.get('x') is not None and status not in ('lost', 'no_track', 'rejected_time')
        return {'status': status, 't': t, 'xyz': tr['x'][:3].copy() if has else None, 'vel': tr['x'][3:].copy() if has else None,
                'P': tr['P'].copy() if has else None, 'last_valid_t': tr.get('last_valid_t') if tr else None,
                'innovation': kw.get('innovation'), 'mahalanobis_d2': kw.get('d2'), 'predicted_xyz': kw.get('predicted_xyz'),
                'measurement_used': kw.get('used', False), 'reason': kw.get('reason')}

    def predict(self, key, t):
        tr = self._tr.get(key)
        if tr is None or tr.get('x') is None or t < tr['t']:
            return None
        x, P = self._propagate(tr['x'], tr['P'], t - tr['t'])
        return {'t': t, 'xyz': x[:3], 'vel': x[3:], 'P': P}

    def update(self, key, t, xyz=None, cov=None):
        if not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t):
            return self._est('rejected_time', None, None, reason='timestamp_not_finite')
        tr = self._tr.get(key)
        if tr is not None and t <= tr['t']:
            return self._est('rejected_time', t, None, reason='timestamp_not_increasing')
        if xyz is not None:
            z, R = np.asarray(xyz, float), np.asarray(cov, float)
            if z.shape != (3,) or R.shape != (3, 3) or not np.all(np.isfinite(z)) or not np.all(np.isfinite(R)) \
                    or not np.allclose(R, R.T, atol=1e-12) or np.linalg.eigvalsh(R).min() <= 0:
                raise ValueError('measurement must be a finite 3-vector with a symmetric positive-definite 3x3 covariance')
        if tr is None or tr.get('x') is None:
            if xyz is None:
                return self._est('no_track', t, None, reason='no_measurement_and_no_track')
            P = np.zeros((6, 6))
            P[:3, :3] = R
            P[3:, 3:] = self.params['initial_velocity_std_mps'] ** 2 * np.eye(3)
            tr = self._tr[key] = {'x': np.concatenate([z, np.zeros(3)]), 'P': P, 't': t, 'last_valid_t': t}
            return self._est('init', t, tr, used=True)
        if t - tr['last_valid_t'] > self.params['max_coast_s'] and xyz is None:
            self._tr[key] = {'x': None, 'P': None, 't': t, 'last_valid_t': tr['last_valid_t']}
            return self._est('lost', t, self._tr[key], reason='coast_limit_exceeded')
        restart = t - tr['last_valid_t'] > self.params['max_coast_s']
        if restart:   # a measurement after the coast limit starts a new state (the old velocity is stale)
            self._tr.pop(key)
            est = self.update(key, t, xyz, cov)
            est['reason'] = 'reinitialised_after_coast_limit'
            return est
        tr['x'], tr['P'] = self._propagate(tr['x'], tr['P'], t - tr['t'])
        tr['t'] = t
        if xyz is None:
            return self._est('predicted', t, tr, reason='no_measurement')
        pred = tr['x'][:3].copy()
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        y = z - pred
        S = H @ tr['P'] @ H.T + R
        d2 = float(y @ np.linalg.solve(S, y))
        if d2 > self.gate_d2:
            return self._est('rejected_outlier', t, tr, innovation=y, d2=d2, predicted_xyz=pred, reason='mahalanobis_gate')
        Kg = tr['P'] @ H.T @ np.linalg.inv(S)
        tr['x'] = tr['x'] + Kg @ y
        IKH = np.eye(6) - Kg @ H
        P = IKH @ tr['P'] @ IKH.T + Kg @ R @ Kg.T   # Joseph form
        tr['P'] = (P + P.T) / 2
        tr['last_valid_t'] = t
        return self._est('updated', t, tr, innovation=y, d2=d2, predicted_xyz=pred, used=True)


DEFAULT_IDENTITY = {
    'retention_s': 5.0,        # identity retention: a global id is kept this long after its last reliable 3-D position (NOT the Kalman max_coast_s)
    'gate_m': 0.5,             # base distance a person may be from the predicted position and still be the same id
    'max_speed_mps': 2.0,      # extra gate growth per second of gap (walking speed bound)
    'max_gate_m': 3.0,         # the gate never exceeds this, however long the gap
    'max_match_sigma_m': 0.5,  # a position whose largest 1-sigma axis exceeds this is not reliable enough to match or create an id
}


class GlobalIdentity:
    """Persistent global person ids from base_link 3-D positions (AIO-307). Camera-local pids are never used here.

    ``assign(t, items)`` with items = [{'xyz': 3-vector or None, 'sigma_m': float or None}] (one per person group of ONE common time)
    -> list of global ids ('P1', 'P2', ...) or None for an item without a reliable position (never guessed).
    One id goes to at most one item per call (nearest pair first); the match is by distance to the id's last position (AIO-370: NOT extrapolated unless
    velocity_extrapolation is true; then with its last velocity for at most 1 s), gate = gate_m + max_speed_mps * gap, capped by max_gate_m. An id unseen for more than retention_s is
    dropped, so the same person returning later receives a NEW id.
    """

    def __init__(self, params=None):
        params = dict(params or {})
        # AIO-370: velocity_extrapolation (bool, default False). True = as before: an id is looked for at last position + velocity x gap (<= 1 s), the
        # velocity being the difference of two consecutive RAW observations. Measured on dir-1216-2-d165024 that difference is 3-5 m/s for a standing
        # person (single-view depth noise over 0.05-0.2 s) and threw the prediction outside the gate: 27 of 35 id births. False = match against the
        # last reliable position; the gate already grows by max_speed_mps x gap, which covers the walk.
        self.extrapolate = params.pop('velocity_extrapolation', False)
        if not isinstance(self.extrapolate, bool):
            raise ValueError('identity.velocity_extrapolation must be true or false')
        p = {**DEFAULT_IDENTITY, **{k: v for k, v in params.items() if k != 'note'}}
        for k, v in p.items():
            if k not in DEFAULT_IDENTITY or not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0:
                raise ValueError(f'identity.{k} must be a known finite positive number')
        self.params, self._tracks, self._n, self._t = p, {}, 0, None

    def _predicted(self, tr, t):
        if not self.extrapolate:
            return tr['xyz']
        dt = t - tr['t']
        return tr['xyz'] + tr['vel'] * min(dt, 1.0)

    def _gate(self, tr, t):
        p = self.params
        return min(p['max_gate_m'], p['gate_m'] + p['max_speed_mps'] * (t - tr['t']))

    def near_xy(self, t, xyz):
        """AIO-356: True when the horizontal (x, y) position `xyz` lies within the match gate of an id that is still retained at time t (same gate rule as
        assign, but only x / y: a shoulder is higher than the hip / head point the id follows). Read only; never creates or updates an id."""
        if self._t is None or not np.all(np.isfinite(xyz)):
            return False
        xyz = np.asarray(xyz, float)
        for tr in self._tracks.values():
            if 0 <= t - tr['t'] <= self.params['retention_s'] and float(np.linalg.norm(xyz[:2] - self._predicted(tr, t)[:2])) <= self._gate(tr, t):
                return True
        return False

    def assign(self, t, items):
        if not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t):
            raise ValueError('timestamp must be finite')
        if self._t is not None and t < self._t:
            raise ValueError('timestamps must not decrease')
        self._t, p = t, self.params
        for gid in [g for g, tr in self._tracks.items() if t - tr['t'] > p['retention_s']]:
            del self._tracks[gid]
        out = [None] * len(items)
        ok = [i for i, it in enumerate(items) if it.get('xyz') is not None and it.get('sigma_m') is not None
              and math.isfinite(it['sigma_m']) and it['sigma_m'] <= p['max_match_sigma_m'] and np.all(np.isfinite(it['xyz']))]
        used = set()
        cand = []
        for i in ok:
            xyz = np.asarray(items[i]['xyz'], float)
            ds = sorted((float(np.linalg.norm(xyz - self._predicted(tr, t))), gid) for gid, tr in self._tracks.items())
            for d, gid in ds:
                if d > self._gate(self._tracks[gid], t):
                    continue
                cand.append((d, i, gid))
        for d, i, gid in sorted(cand):
            if out[i] is None and gid not in used:
                out[i] = gid
                used.add(gid)
        for i in ok:
            xyz = np.asarray(items[i]['xyz'], float)
            if out[i] is None:
                # no id within its gate, or the id went to a nearer item at this time: a new id (two simultaneous bodies are never merged)
                self._n += 1
                out[i] = f'P{self._n}'
                self._tracks[out[i]] = {'xyz': xyz.copy(), 'vel': np.zeros(3), 't': t}
            else:
                tr = self._tracks[out[i]]
                dt = t - tr['t']
                if dt > 1e-6:
                    v = (xyz - tr['xyz']) / dt
                    tr['vel'] = 0.5 * tr['vel'] + 0.5 * v if dt <= 1.0 else np.zeros(3)
                tr['xyz'], tr['t'] = xyz.copy(), t
        return out
