"""Stage 20 / AIO-370: position of a person that ONE phone sees, from its ankles and the floor plane (pure logic: numpy only, no camera, no ROS).

Why: a person seen by one phone whose head / hip are hidden has no 3-D position, and the realtime rule calls that `unknown` = a person is present
(stage20_realtime, reason person_without_reliable_3d_position). A person sitting 2 m away therefore kept the arm driver off (run aio370-rt7).

What this does, and ONLY this: decide whether such a person is FAR. It never says "inside", never gives a global id, never feeds the Kalman filter,
and it does not touch the two-phone path, the 0.2 m stop buffer, the 5 cm target or the predictive rule.

Estimate: the ray of each ankle keypoint is intersected with the floor plane of THAT camera (plane in base_link, from the tile seams:
tools/aio370_floor_from_tiles.py). The ankle keypoint is not on the floor, the plane is an estimate and the keypoint is not exact, so the foot is
intersected for every combination of: ankle height above the floor (ankle_height_m lo / hi), floor height error (+- floor_z_tolerance_m) and keypoint
error (+- pixel_sigma_px in u and v). `spread_m` = the largest distance of any of these from the nominal foot point.

Conservative distance to the arm (what the decision uses):
    the body is NOT at the feet. It is taken to be anywhere in a vertical cylinder around each foot: radius body_radius_m (ASSUMPTION: how far the
    trunk, head and a stretched hand of a standing or sitting person can be horizontally from its own ankle), from the floor up to body_height_m.
    conservative = min over both feet and over the cylinder axis of the distance to the arm boxes (score_fn, the same distance as the two-phone
    path; the smaller of the current pose and the arm window)  -  spread_m  -  body_radius_m  -  half a height step.
    FAR only when conservative > clear_distance_m (strictly; 1.0 m = the Owner's candidate threshold of 2026-12-15, not a measured guarantee).
Everything else is NOT far and the caller keeps `unknown`: fewer than min_ankles ankles with confidence >= min_ankle_confidence, feet further apart
than max_feet_separation_m (two different people or a wrong keypoint), a ray that does not come down onto the floor in front of the camera, a grazing
angle below min_grazing_deg, a foot further than max_range_m from the camera, no valid plane for that camera (missing / rejected / too old / wrong
file), no arm pose.

Not covered (stated, not solved): BOTH feet lifted more than ankle_height_m hi off the floor (standing on something, feet on a high stool rung) put
the estimate further from the camera than the person is; an object held out further than body_radius_m; a person whose ankles are detected on
something that is not their ankles. Accuracy against a tape measure: NOT measured.
"""
import datetime
import hashlib
import json
import math
from pathlib import Path

import numpy as np

PLANE_SCHEMA = 'stage20-floor-single/1/plane'
ANKLES = (15, 16)       # COCO-17: left ankle, right ankle
ASSUMPTIONS = ['single_view_floor_plane_estimated_from_tile_seams_not_measured', 'single_view_person_within_body_radius_of_its_ankles_assumed',
               'single_view_at_least_one_foot_on_the_floor_assumed', 'single_view_floor_clear_distance_is_a_candidate_threshold_not_measured']
PARAM_KEYS = {'enabled': 'true = a single-phone person may be judged FAR by this rule; false / key absent = AIO-308 behaviour (always unknown)',
              'plane_file': 'floor_plane.json written by tools/aio370_floor_from_tiles.py (repo-relative)',
              'plane_sha256': 'SHA-256 of plane_file: another file = no plane = unknown',
              'max_plane_age_h': 'the plane is refused when estimated longer ago than this (the arm table may have been moved since); a-priori',
              'clear_distance_m': 'FAR needs conservative distance > this (strict)',
              'body_radius_m': 'ASSUMED horizontal reach of the body around its own ankle',
              'body_height_m': 'cylinder top above the floor',
              'height_step_m': 'sampling step along the cylinder axis',
              'ankle_height_m': '[lo, hi] height of the ankle keypoint above the floor',
              'floor_z_tolerance_m': 'floor height error allowed for',
              'pixel_sigma_px': 'keypoint error allowed for, each direction',
              'min_ankle_confidence': 'keypoint confidence an ankle needs',
              'min_ankles': '1 or 2 ankles needed',
              'max_feet_separation_m': 'larger distance between the two foot points = refuse',
              'min_grazing_deg': 'smallest angle between the ankle ray and the floor',
              'max_range_m': 'largest camera-to-foot distance'}


class FloorError(ValueError):
    pass


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_params(p):
    """Validated copy of config.realtime.single_view_floor, or None when absent / disabled. Raises FloorError on a bad value: no silent default."""
    if not p or not p.get('enabled', False):
        return None
    unknown = set(p) - set(PARAM_KEYS) - {'note'}
    if unknown:
        raise FloorError(f'single_view_floor: unknown keys {sorted(unknown)}')
    for k in ('clear_distance_m', 'body_radius_m', 'body_height_m', 'height_step_m', 'floor_z_tolerance_m', 'pixel_sigma_px', 'min_ankle_confidence', 'max_feet_separation_m',
              'min_grazing_deg', 'max_range_m', 'max_plane_age_h'):
        if not _num(p.get(k)) or p[k] < 0:
            raise FloorError(f'single_view_floor.{k} must be a number >= 0')
    for k in ('clear_distance_m', 'body_height_m', 'height_step_m', 'max_range_m', 'max_plane_age_h', 'min_grazing_deg'):
        if p[k] <= 0:
            raise FloorError(f'single_view_floor.{k} must be > 0')
    if p['height_step_m'] > 0.25:
        raise FloorError('single_view_floor.height_step_m must be <= 0.25')
    if p['min_grazing_deg'] >= 90 or p['min_ankle_confidence'] > 1:
        raise FloorError('single_view_floor: min_grazing_deg < 90 and min_ankle_confidence <= 1 required')
    ah = p.get('ankle_height_m')
    if not (isinstance(ah, list) and len(ah) == 2 and all(_num(v) for v in ah) and 0 <= ah[0] <= ah[1]):
        raise FloorError('single_view_floor.ankle_height_m must be [lo, hi] with 0 <= lo <= hi')
    if p.get('min_ankles') not in (1, 2):
        raise FloorError('single_view_floor.min_ankles must be 1 or 2')
    if not isinstance(p.get('plane_file'), str) or not isinstance(p.get('plane_sha256'), str):
        raise FloorError('single_view_floor.plane_file and plane_sha256 are required')
    return dict(p)


def load_planes(params, root, now_utc=None):
    """-> ({camera: {'n': unit normal (pointing up, to the cameras), 'd': float}}, info). A camera without a usable plane is simply absent; `info`
    says why. Never raises for a bad plane: no plane = the old behaviour (unknown)."""
    info = {'file': params['plane_file'], 'sha256': None, 'status': 'unusable', 'reason': None, 'cameras': {}, 'estimated_utc': None, 'age_h': None}
    f = Path(root) / params['plane_file']
    try:
        raw = f.read_bytes()
        doc = json.loads(raw.decode('utf-8'))
    except (OSError, ValueError) as e:
        info['reason'] = f'cannot read the plane file: {e}'
        return {}, info
    info['sha256'] = hashlib.sha256(raw).hexdigest()
    if info['sha256'] != params['plane_sha256']:
        info['reason'] = 'plane file SHA-256 differs from config.plane_sha256'
        return {}, info
    if not isinstance(doc, dict) or doc.get('schema') != PLANE_SCHEMA or doc.get('frame') != 'base_link':
        info['reason'] = 'wrong plane schema / frame'
        return {}, info
    try:
        t = datetime.datetime.strptime(doc['estimated_utc'], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=datetime.timezone.utc)
    except (KeyError, TypeError, ValueError):
        info['reason'] = 'plane has no estimated_utc'
        return {}, info
    now_utc = now_utc or datetime.datetime.now(datetime.timezone.utc)
    info['estimated_utc'], info['age_h'] = doc['estimated_utc'], (now_utc - t).total_seconds() / 3600.0
    if not (0 <= info['age_h'] <= params['max_plane_age_h']):
        info['reason'] = f"plane is {info['age_h']:.1f} h old (limit {params['max_plane_age_h']} h, or dated in the future)"
        return {}, info
    planes = {}
    for c, r in (doc.get('cameras') or {}).items():
        if not isinstance(r, dict) or r.get('status') != 'ok':
            info['cameras'][c] = 'rejected: ' + str((r or {}).get('reason') if isinstance(r, dict) else 'bad record')
            continue
        try:
            n, d = np.array(r['normal_base'], float), float(r['d'])
        except (KeyError, TypeError, ValueError):
            info['cameras'][c] = 'rejected: normal_base / d unreadable'
            continue
        if n.shape != (3,) or not np.all(np.isfinite(n)) or not math.isfinite(d) or abs(np.linalg.norm(n) - 1.0) > 1e-6 or n[2] <= 0.5:
            info['cameras'][c] = 'rejected: normal is not a unit vector pointing up'
            continue
        planes[c] = {'n': n, 'd': d, 'z_at_base_origin_m': -d / n[2]}
        info['cameras'][c] = 'ok'
    info['status'], info['reason'] = ('ok', None) if planes else ('unusable', 'no camera has an accepted plane')
    return planes, info


def ray_floor(o, v, n, d, height, min_grazing_deg, max_range_m):
    """Ray o + s v (s > 0) with the plane n.X + d = height (a point `height` above the floor). -> (point, None) or (None, reason)."""
    denom = float(n @ v)
    if denom >= 0:
        return None, 'ankle_ray_does_not_go_down_to_the_floor'
    graz = math.degrees(math.asin(min(1.0, -denom)))
    if graz < min_grazing_deg:
        return None, 'ankle_ray_too_flat_to_the_floor'
    s = (height - float(n @ o) - d) / denom
    if not math.isfinite(s) or s <= 0:
        return None, 'floor_intersection_behind_camera'
    if s > max_range_m:
        return None, 'foot_beyond_max_range'
    return o + s * v, None


def estimate_feet(cam, det, plane, p):
    """cam: CameraModel (ray(pixel) -> origin, unit direction in base_link); det: {'keypoints': 17 x ({x, y, confidence} | None)}.
    -> {'ok': True, 'feet': [{'ankle', 'pixel', 'confidence', 'floor_point', 'spread_m', 'grazing_deg', 'range_m'}], 'spread_m'} or {'ok': False, 'reason'}."""
    kps = det.get('keypoints') or []
    if len(kps) != 17:
        return {'ok': False, 'reason': 'no_keypoints'}
    n, d = plane['n'], plane['d']
    lo, hi = p['ankle_height_m']
    nominal_h = 0.5 * (lo + hi)
    feet = []
    for idx in ANKLES:
        k = kps[idx]
        if k is None or not _num(k.get('confidence')) or k['confidence'] < p['min_ankle_confidence'] or not _num(k.get('x')) or not _num(k.get('y')):
            continue
        o, v = cam.ray((k['x'], k['y']))
        x0, why = ray_floor(o, v, n, d, nominal_h, p['min_grazing_deg'], p['max_range_m'])
        if x0 is None:
            return {'ok': False, 'reason': why}
        spread = 0.0
        sg = p['pixel_sigma_px']
        for du, dv in ((0, 0), (sg, 0), (-sg, 0), (0, sg), (0, -sg)):
            _, vv = cam.ray((k['x'] + du, k['y'] + dv))
            for h in (lo, hi):
                for dz in (-p['floor_z_tolerance_m'], p['floor_z_tolerance_m']):
                    x, why = ray_floor(o, vv, n, d, h + dz, p['min_grazing_deg'], p['max_range_m'])
                    if x is None:
                        return {'ok': False, 'reason': why}
                    e = x - x0
                    spread = max(spread, float(np.linalg.norm(e - n * float(n @ e))))      # distance in the floor plane
        foot = x0 - n * nominal_h      # the point of the floor under the ankle
        feet.append({'ankle': 'left' if idx == 15 else 'right', 'pixel': [float(k['x']), float(k['y'])], 'confidence': float(k['confidence']), 'floor_point': foot,
                     'spread_m': spread, 'grazing_deg': math.degrees(math.asin(min(1.0, -float(n @ v)))), 'range_m': float(np.linalg.norm(x0 - o))})
    if len(feet) < p['min_ankles']:
        return {'ok': False, 'reason': 'ankle_not_visible'}
    if len(feet) == 2 and float(np.linalg.norm(feet[0]['floor_point'] - feet[1]['floor_point'])) > p['max_feet_separation_m']:
        return {'ok': False, 'reason': 'feet_too_far_apart'}
    return {'ok': True, 'feet': feet, 'spread_m': max(f['spread_m'] for f in feet)}


def _arm_distance(score):
    """The smaller of the distances a score carries (current pose and arm window); None when it has no usable one."""
    ds = [score.get(k) for k in ('distance_current_m', 'distance_m')]
    ds = [float(x) for x in ds if _num(x) and x >= 0]
    return min(ds) if ds else None


def conservative_distance(est, plane, score_fn, tau, p):
    """-> {'ok': True, 'axis_distance_m', 'conservative_m', 'nearest_link', 'nearest_height_m', 'foot'} or {'ok': False, 'reason'}."""
    n = plane['n']
    heights = np.arange(0.0, p['body_height_m'] + 1e-9, p['height_step_m'])
    best = None
    for f in est['feet']:
        for h in heights:
            sc, why = score_fn(f['floor_point'] + n * float(h), None, tau)
            dist = None if sc is None else _arm_distance(sc)
            if dist is None:
                return {'ok': False, 'reason': 'arm_pose_unavailable' if sc is None and why == 'arm_pose_unavailable' else 'arm_distance_unavailable'}
            if best is None or dist < best[0]:
                best = (dist, sc.get('nearest_link'), float(h), f['ankle'])
    cons = best[0] - est['spread_m'] - p['body_radius_m'] - 0.5 * p['height_step_m']
    return {'ok': True, 'axis_distance_m': best[0], 'conservative_m': cons, 'nearest_link': best[1], 'nearest_height_m': best[2], 'foot': best[3]}


class FloorSingleView:
    """One per run. judge(camera, det, score_fn, tau) -> record with 'state': 'far' | 'not_far' | 'refused' and every number used.
    Only 'far' lets the caller drop the unknown of that person."""

    def __init__(self, params, cams, planes, plane_info):
        self.p, self.cams, self.planes, self.plane_info = params, cams, planes, plane_info

    def public(self):
        return {'params': {k: v for k, v in self.p.items() if k != 'note'}, 'plane': self.plane_info,
                'planes_base_link': {c: {'normal': v['n'].tolist(), 'd': v['d'], 'z_at_base_origin_m': v['z_at_base_origin_m']} for c, v in self.planes.items()},
                'assumptions': ASSUMPTIONS}

    def judge(self, camera, det, score_fn, tau):
        rec = {'camera': camera, 'tau': tau, 'method': 'single_view_floor', 'state': 'refused', 'reason': None, 'clear_distance_m': self.p['clear_distance_m']}
        plane = self.planes.get(camera)
        if plane is None or camera not in self.cams:
            rec['reason'] = 'no_valid_floor_plane_for_camera'
            return rec
        est = estimate_feet(self.cams[camera], det, plane, self.p)
        if not est['ok']:
            rec['reason'] = est['reason']
            return rec
        rec['feet'] = [{**{k: f[k] for k in ('ankle', 'pixel', 'confidence', 'spread_m', 'grazing_deg', 'range_m')}, 'floor_point_base_m': f['floor_point'].tolist()} for f in est['feet']]
        rec['spread_m'] = est['spread_m']
        cd = conservative_distance(est, plane, score_fn, tau, self.p)
        if not cd['ok']:
            rec['reason'] = cd['reason']
            return rec
        rec.update({k: cd[k] for k in ('axis_distance_m', 'conservative_m', 'nearest_link', 'nearest_height_m', 'foot')})
        rec['body_radius_m'] = self.p['body_radius_m']
        far = cd['conservative_m'] > self.p['clear_distance_m']
        rec['state'], rec['reason'] = ('far', None) if far else ('not_far', 'conservative_distance_not_above_clear_distance')
        return rec


def build(raw, cams, root, now_utc=None):
    """config.realtime.single_view_floor -> (FloorSingleView | None, info). None when the key is absent / disabled OR no camera has a usable plane
    (then the run behaves exactly as before: a single-phone person without a position is unknown). Raises FloorError only for a bad config value."""
    p = check_params(raw)
    if p is None:
        return None, {'status': 'off', 'reason': 'config.realtime.single_view_floor absent or enabled=false'}
    planes, info = load_planes(p, root, now_utc)
    if not planes:
        return None, info
    return FloorSingleView(p, cams, planes, info), info
