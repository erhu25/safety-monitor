"""Stage 18 slice 2 (AIO-283): offline TM20S URDF + FK + reconstructed 2-point trajectory danger zone, 10 cm / 20 cm buffer comparison.

Offline only, standard library only (no numpy / matplotlib). No arm, no ROS, no /set_event, no stop-signal integration, no person.
All units metres / radians, all geometry expressed in the URDF root frame ``base_link``.

Geometry representation (conservative, documented in the output JSON):
  * each *collision* STL (never the visual DAE) is read, scaled (mesh scale), and wrapped by one oriented bounding box (OBB) in the
    mesh frame; the OBB pose in base_link is FK(link) * collision_origin.  A box around a mesh is a superset of the mesh (convex hull
    included), so it can over-cover but never under-covers the collision mesh itself.
  * buffer b = Minkowski sum of the OBB with a ball of radius b ("rounded box"): point is inside iff distance(point, OBB) <= b (boundary
    inclusive).  Buffer 0.20 m therefore contains buffer 0.10 m by construction (checked numerically too).
  * the zone is evaluated only at the sampled times; motion between two samples is NOT covered (see sampling_miss_limit in the JSON).
Not safety rated, calib=provisional, physical_stop=mock, persons not_evaluated.
Exit codes: 0 all checks passed; 1 a self check failed; 2 input / config / output-boundary error.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / 'evidence' / 'stage18-danger-zone'
SCHEMA = 'stage18-danger-zone/1'
EPS = 1e-9
MAX_PLAUSIBLE_EXTENT_M = 5.0
CLAIM = ('Offline reconstructed 2-point sampling demo, base_link metres, conservative OBB+rounded-box buffer. NOT a continuous-time safety '
         'guarantee, NOT safety rated, calib=provisional, physical_stop=mock, persons not_evaluated, no real arm / ROS / person data.')


class DangerZoneError(Exception):
    """Input / config error (exit code 2)."""


# ---------------------------------------------------------------- small linear algebra (row-major 4x4 as list of lists)
def identity():
    return [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def rpy_matrix(roll, pitch, yaw):
    """URDF convention R = Rz(yaw) * Ry(pitch) * Rx(roll)."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def transform(rot, xyz):
    t = identity()
    for i in range(3):
        for j in range(3):
            t[i][j] = rot[i][j]
        t[i][3] = xyz[i]
    return t


def axis_angle_matrix(axis, angle):
    n = math.sqrt(sum(a * a for a in axis))
    if n < EPS:
        raise DangerZoneError('joint axis has zero length')
    x, y, z = (a / n for a in axis)
    c, s = math.cos(angle), math.sin(angle)
    v = 1.0 - c
    return [[c + x * x * v, x * y * v - z * s, x * z * v + y * s],
            [y * x * v + z * s, c + y * y * v, y * z * v - x * s],
            [z * x * v - y * s, z * y * v + x * s, c + z * z * v]]


def apply(t, p):
    return [t[i][0] * p[0] + t[i][1] * p[1] + t[i][2] * p[2] + t[i][3] for i in range(3)]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def floats(text, n, what):
    try:
        vals = [float(x) for x in text.split()]
    except ValueError as exc:
        raise DangerZoneError(f'{what}: not numeric: {text!r}') from exc
    if len(vals) != n or not all(math.isfinite(v) for v in vals):
        raise DangerZoneError(f'{what}: need {n} finite numbers, got {text!r}')
    return vals


# ---------------------------------------------------------------- STL (binary and ascii)
def read_stl_vertices(path):
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = struct.unpack('<I', data[80:84])[0]
        if len(data) == 84 + 50 * n:
            verts = []
            for i in range(n):
                rec = struct.unpack('<12fH', data[84 + 50 * i:134 + 50 * i])
                verts.extend([rec[3:6], rec[6:9], rec[9:12]])
            return verts, n
    try:
        text = data.decode('ascii')
    except UnicodeDecodeError as exc:
        raise DangerZoneError(f'{path}: neither valid binary nor ascii STL') from exc
    verts = [tuple(float(x) for x in line.split()[1:4]) for line in text.splitlines() if line.strip().startswith('vertex')]
    if not verts or len(verts) % 3:
        raise DangerZoneError(f'{path}: ascii STL has no / incomplete triangles')
    return verts, len(verts) // 3


def mesh_obb(verts, scale):
    """Axis aligned box of the scaled mesh in the mesh frame -> (center, half_extents)."""
    if not verts:
        raise DangerZoneError('empty mesh')
    sv = [(v[0] * scale[0], v[1] * scale[1], v[2] * scale[2]) for v in verts]
    if not all(math.isfinite(c) for v in sv for c in v):
        raise DangerZoneError('mesh has non finite vertices')
    lo = [min(v[i] for v in sv) for i in range(3)]
    hi = [max(v[i] for v in sv) for i in range(3)]
    center = [(lo[i] + hi[i]) / 2 for i in range(3)]
    half = [(hi[i] - lo[i]) / 2 for i in range(3)]
    if max(h * 2 for h in half) > MAX_PLAUSIBLE_EXTENT_M:
        raise DangerZoneError(f'mesh extent {max(h * 2 for h in half):.3f} m > {MAX_PLAUSIBLE_EXTENT_M} m: unit mismatch suspected')
    return center, half


# ---------------------------------------------------------------- URDF
def parse_urdf(urdf_path):
    urdf_path = Path(urdf_path)
    try:
        root = ET.parse(urdf_path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise DangerZoneError(f'cannot read URDF {urdf_path}: {exc}') from exc
    links = {}
    for el in root.findall('link'):
        coll = []
        for c in el.findall('collision'):
            mesh = c.find('geometry/mesh')
            if mesh is None:
                raise DangerZoneError(f'link {el.get("name")}: collision without mesh geometry is unsupported')
            org = c.find('origin')
            xyz = floats(org.get('xyz', '0 0 0'), 3, 'collision xyz') if org is not None else [0.0, 0.0, 0.0]
            rpy = floats(org.get('rpy', '0 0 0'), 3, 'collision rpy') if org is not None else [0.0, 0.0, 0.0]
            scale = floats(mesh.get('scale', '1 1 1'), 3, 'mesh scale')
            if any(s <= 0 for s in scale):
                raise DangerZoneError(f'link {el.get("name")}: non positive mesh scale')
            fn = mesh.get('filename')
            if not fn or '://' in fn:
                raise DangerZoneError(f'link {el.get("name")}: collision mesh filename missing / not a relative path: {fn!r}')
            coll.append({'filename': fn, 'xyz': xyz, 'rpy': rpy, 'scale': scale})
        links[el.get('name')] = coll
    joints = {}
    for el in root.findall('joint'):
        name, jtype = el.get('name'), el.get('type')
        if jtype not in ('revolute', 'continuous', 'fixed'):
            raise DangerZoneError(f'joint {name}: unsupported type {jtype}')
        parent, child = el.find('parent').get('link'), el.find('child').get('link')
        if parent not in links or child not in links:
            raise DangerZoneError(f'joint {name}: parent/child link not defined')
        org = el.find('origin')
        xyz = floats(org.get('xyz', '0 0 0'), 3, 'joint xyz') if org is not None else [0.0, 0.0, 0.0]
        rpy = floats(org.get('rpy', '0 0 0'), 3, 'joint rpy') if org is not None else [0.0, 0.0, 0.0]
        ax = el.find('axis')
        axis = floats(ax.get('xyz'), 3, 'joint axis') if ax is not None else [1.0, 0.0, 0.0]
        lim = el.find('limit')
        limits = (float(lim.get('lower')), float(lim.get('upper'))) if (lim is not None and jtype == 'revolute') else None
        joints[name] = {'type': jtype, 'parent': parent, 'child': child, 'xyz': xyz, 'rpy': rpy, 'axis': axis, 'limits': limits}
    children = {j['child'] for j in joints.values()}
    roots = [l for l in links if l not in children]
    if roots != ['base_link']:
        raise DangerZoneError(f'URDF root link must be exactly base_link, found {roots}')
    return {'links': links, 'joints': joints, 'root': 'base_link', 'dir': urdf_path.parent}


def load_collision_geometry(model):
    """Resolve every collision mesh: missing / unreadable reference -> DangerZoneError."""
    geom = []
    for link, colls in model['links'].items():
        for i, c in enumerate(colls):
            mpath = (model['dir'] / c['filename']).resolve()
            if not mpath.is_file():
                raise DangerZoneError(f'link {link}: collision mesh missing: {c["filename"]}')
            verts, ntri = read_stl_vertices(mpath)
            center, half = mesh_obb(verts, c['scale'])
            geom.append({'link': link, 'index': i, 'filename': c['filename'], 'path': str(mpath), 'sha256': sha256_file(mpath),
                         'triangles': ntri, 'scale': c['scale'], 'origin_xyz': c['xyz'], 'origin_rpy': c['rpy'],
                         'obb_center_mesh_frame_m': center, 'obb_half_extents_m': half})
    if not geom:
        raise DangerZoneError('URDF has no collision geometry')
    return geom


def controlled_joints(model):
    return [n for n, j in model['joints'].items() if j['type'] != 'fixed']


def forward_kinematics(model, q):
    """q: dict joint name -> rad. Returns dict link -> 4x4 base_link->link transform. Rejects bad joint input."""
    names = controlled_joints(model)
    if set(q) != set(names):
        raise DangerZoneError(f'joint set mismatch: missing {sorted(set(names) - set(q))} unexpected {sorted(set(q) - set(names))}')
    for n in names:
        v = q[n]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise DangerZoneError(f'joint {n}: value must be finite number (rad), got {v!r}')
        lim = model['joints'][n]['limits']
        if lim is not None and not (lim[0] - 1e-9 <= v <= lim[1] + 1e-9):
            raise DangerZoneError(f'joint {n}: {v} rad outside URDF limit {lim}')
    poses = {model['root']: identity()}
    pending = dict(model['joints'])
    while pending:
        progressed = False
        for jn, j in list(pending.items()):
            if j['parent'] in poses:
                t = matmul(poses[j['parent']], transform(rpy_matrix(*j['rpy']), j['xyz']))
                if j['type'] != 'fixed':
                    t = matmul(t, transform(axis_angle_matrix(j['axis'], q[jn]), [0.0, 0.0, 0.0]))
                poses[j['child']] = t
                del pending[jn]
                progressed = True
        if not progressed:
            raise DangerZoneError('URDF joint tree is not connected to base_link')
    return poses


def obb_in_base(poses, g):
    """World (base_link) OBB of a collision geometry record: center, 3 axis columns (unit), half extents."""
    t = matmul(poses[g['link']], transform(rpy_matrix(*g['origin_rpy']), g['origin_xyz']))
    center = apply(t, g['obb_center_mesh_frame_m'])
    axes = [[t[r][c] for r in range(3)] for c in range(3)]
    return {'center_m': center, 'axes': axes, 'half_extents_m': list(g['obb_half_extents_m'])}


def obb_corners(obb):
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                s = (sx, sy, sz)
                out.append([obb['center_m'][i] + sum(s[k] * obb['half_extents_m'][k] * obb['axes'][k][i] for k in range(3)) for i in range(3)])
    return out


def obb_aabb(obb, buffer_m=0.0):
    cs = obb_corners(obb)
    return {'min_m': [min(c[i] for c in cs) - buffer_m for i in range(3)], 'max_m': [max(c[i] for c in cs) + buffer_m for i in range(3)]}


def distance_to_obb(point, obb):
    """Euclidean distance from point to the solid OBB (0 inside)."""
    d = [point[i] - obb['center_m'][i] for i in range(3)]
    s = 0.0
    for k in range(3):
        local = sum(d[i] * obb['axes'][k][i] for i in range(3))
        out = max(abs(local) - obb['half_extents_m'][k], 0.0)
        s += out * out
    return math.sqrt(s)


def rounded_box_volume(half, r):
    a, b, c = (2 * h for h in half)
    return a * b * c + 2 * r * (a * b + b * c + c * a) + math.pi * r * r * (a + b + c) + 4.0 / 3.0 * math.pi * r ** 3


# ---------------------------------------------------------------- trajectory
def read_trajectory(path):
    try:
        doc = json.loads(Path(path).read_text())
        traj = doc['goal']['trajectory']
        names, pts = traj['joint_names'], traj['points']
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DangerZoneError(f'cannot read goal.trajectory from {path}: {exc}') from exc
    if len(pts) < 2:
        raise DangerZoneError('trajectory needs at least 2 points')
    out = []
    for p in pts:
        try:
            t = p['time_from_start']['sec'] + p['time_from_start']['nanosec'] / 1e9
            pos, vel = list(p['positions']), list(p.get('velocities') or [])
        except (KeyError, TypeError) as exc:
            raise DangerZoneError(f'bad trajectory point: {exc}') from exc
        if len(pos) != len(names):
            raise DangerZoneError('positions length != joint_names length')
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in pos):
            raise DangerZoneError('trajectory positions must be finite numbers')
        out.append({'t_s': t, 'positions': pos, 'velocities': vel})
    if any(b['t_s'] <= a['t_s'] for a, b in zip(out, out[1:])):
        raise DangerZoneError('trajectory times must be strictly increasing')
    return {'joint_names': list(names), 'points': out, 'provenance': doc.get('provenance')}


def sample_times(t0, t1, dt_s):
    if not (dt_s > 0 and math.isfinite(dt_s)):
        raise DangerZoneError('sample dt must be > 0')
    times, k = [], 0
    while t0 + k * dt_s < t1 - 1e-9:
        times.append(round(t0 + k * dt_s, 9))
        k += 1
    times.append(t1)
    return times


def interpolate_linear(traj, t):
    pts = traj['points']
    if t < pts[0]['t_s'] - 1e-12 or t > pts[-1]['t_s'] + 1e-12:
        raise DangerZoneError(f'time {t} outside trajectory span')
    for a, b in zip(pts, pts[1:]):
        if t <= b['t_s'] + 1e-12:
            u = min(max((t - a['t_s']) / (b['t_s'] - a['t_s']), 0.0), 1.0)
            return {n: a['positions'][i] + u * (b['positions'][i] - a['positions'][i]) for i, n in enumerate(traj['joint_names'])}
    raise DangerZoneError('interpolation failed')


# ---------------------------------------------------------------- zone object (reusable query interface)
class DangerZone:
    """Offline danger zone: list of samples (time, joints, per-link OBB). Reusable by a later risk-integration slice.

    query_point(point_base_m, sample_index, buffer_m) -> {inside, min_distance_m, conflict_links, per_link_distance_m}
    query_over_time(point_base_m, buffer_m)           -> first sample index / time where it conflicts, or None (sampled times only)
    """

    def __init__(self, model, geoms, traj, times):
        self.model, self.geoms, self.traj, self.times = model, geoms, traj, times
        self.samples = []
        for t in times:
            q = interpolate_linear(traj, t)
            poses = forward_kinematics(model, q)
            self.samples.append({'t_s': t, 'joints_rad': q, 'obb': {g['link']: obb_in_base(poses, g) for g in geoms}})

    def query_point(self, point, index, buffer_m):
        if len(point) != 3 or not all(isinstance(c, (int, float)) and math.isfinite(c) for c in point):
            raise DangerZoneError('query point must be 3 finite metres in base_link')
        if buffer_m < 0 or not math.isfinite(buffer_m):
            raise DangerZoneError('buffer must be >= 0')
        dists = {l: distance_to_obb(point, o) for l, o in self.samples[index]['obb'].items()}
        conflict = sorted(l for l, d in dists.items() if d <= buffer_m + EPS)
        return {'inside': bool(conflict), 'min_distance_m': min(dists.values()), 'nearest_link': min(dists, key=dists.get),
                'conflict_links': conflict, 'per_link_distance_m': dists}

    def query_over_time(self, point, buffer_m):
        for i, s in enumerate(self.samples):
            r = self.query_point(point, i, buffer_m)
            if r['inside']:
                return {'sample_index': i, 't_s': s['t_s'], 'conflict_links': r['conflict_links']}
        return None


# ---------------------------------------------------------------- plot (SVG, stdlib)
def convex_hull(pts):
    pts = sorted(set((round(p[0], 9), round(p[1], 9)) for p in pts))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def render_svg(zone, buffers, queries, comparison):
    W, H, M = 1300, 760, 70
    colors = {0.0: '#555555'}
    pal = ['#1f77b4', '#d95f02', '#7570b3']
    for i, b in enumerate(buffers):
        colors[b] = pal[i % len(pal)]
    all_c = [c for s in zone.samples for o in s['obb'].values() for c in obb_corners(o)]
    views = [('top view  x-y', 0, 1, 'base_link x [m]', 'base_link y [m]'), ('side view  x-z', 0, 2, 'base_link x [m]', 'base_link z [m]')]
    pad = max(buffers) + 0.15
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="DejaVu Sans, Arial, sans-serif" font-size="13">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           '<text x="20" y="26" font-size="18" font-weight="bold">TM20S offline danger zone, buffer 0.10 m vs 0.20 m (frame: base_link, unit: metre)</text>',
           '<text x="20" y="46" fill="#a00">SYNTHETIC offline demo, sampled times only, calib=provisional, not safety rated, physical_stop=mock, persons not_evaluated</text>']
    pw = (W - 3 * 20) / 2
    for vi, (title, ia, ib, la, lb) in enumerate(views):
        x0, y0 = 20 + vi * (pw + 20), 60
        ph = H - y0 - 150
        lo_a, hi_a = min(c[ia] for c in all_c) - pad, max(c[ia] for c in all_c) + pad
        lo_b, hi_b = min(c[ib] for c in all_c) - pad, max(c[ib] for c in all_c) + pad
        sc = min((pw - 2 * M) / (hi_a - lo_a), (ph - 2 * M) / (hi_b - lo_b))

        def px(a, _x0=x0, _lo=lo_a, _sc=sc):
            return _x0 + M + (a - _lo) * _sc

        def py(b, _y0=y0, _hi=hi_b, _sc=sc):
            return _y0 + 20 + (_hi - b) * _sc
        out.append(f'<text x="{x0 + M}" y="{y0 + 12}" font-weight="bold">{title}</text>')
        out.append(f'<rect x="{x0 + M - 10}" y="{y0 + 20 - 10}" width="{(hi_a - lo_a) * sc + 20}" height="{(hi_b - lo_b) * sc + 20}" fill="none" stroke="#bbb"/>')
        step = 0.5
        a = math.ceil(lo_a / step) * step
        while a <= hi_a:
            out.append(f'<line x1="{px(a):.1f}" y1="{py(lo_b):.1f}" x2="{px(a):.1f}" y2="{py(hi_b):.1f}" stroke="#eee"/>')
            out.append(f'<text x="{px(a):.1f}" y="{py(lo_b) + 16:.1f}" text-anchor="middle" fill="#555">{a:.1f}</text>')
            a += step
        b_ = math.ceil(lo_b / step) * step
        while b_ <= hi_b:
            out.append(f'<line x1="{px(lo_a):.1f}" y1="{py(b_):.1f}" x2="{px(hi_a):.1f}" y2="{py(b_):.1f}" stroke="#eee"/>')
            out.append(f'<text x="{px(lo_a) - 6:.1f}" y="{py(b_) + 4:.1f}" text-anchor="end" fill="#555">{b_:.1f}</text>')
            b_ += step
        out.append(f'<text x="{px((lo_a + hi_a) / 2):.1f}" y="{py(lo_b) + 34:.1f}" text-anchor="middle">{la}</text>')
        out.append(f'<text transform="translate({x0 + 14},{py((lo_b + hi_b) / 2):.1f}) rotate(-90)" text-anchor="middle">{lb}</text>')
        out.append(f'<circle cx="{px(0):.1f}" cy="{py(0):.1f}" r="4" fill="black"/><text x="{px(0) + 6:.1f}" y="{py(0) - 6:.1f}">base_link origin</text>')
        for b, s_info in zip([max(buffers), min(buffers)], [None, None]):
            sw = comparison['buffers'][f'{b:.2f}']['swept_aabb_all_links']
            out.append(f'<rect x="{px(sw["min_m"][ia]):.1f}" y="{py(sw["max_m"][ib]):.1f}" width="{(sw["max_m"][ia] - sw["min_m"][ia]) * sc:.1f}" '
                       f'height="{(sw["max_m"][ib] - sw["min_m"][ib]) * sc:.1f}" fill="{colors[b]}" fill-opacity="0.07" stroke="{colors[b]}" stroke-width="2" stroke-dasharray="6 3"/>')
        sw0 = comparison['swept_aabb_unbuffered']
        out.append(f'<rect x="{px(sw0["min_m"][ia]):.1f}" y="{py(sw0["max_m"][ib]):.1f}" width="{(sw0["max_m"][ia] - sw0["min_m"][ia]) * sc:.1f}" '
                   f'height="{(sw0["max_m"][ib] - sw0["min_m"][ib]) * sc:.1f}" fill="none" stroke="{colors[0.0]}" stroke-width="1.5" stroke-dasharray="2 3"/>')
        for idx, col in ((0, '#2ca02c'), (len(zone.samples) - 1, '#d62728')):
            for link, o in zone.samples[idx]['obb'].items():
                hull = convex_hull([(c[ia], c[ib]) for c in obb_corners(o)])
                pts = ' '.join(f'{px(p[0]):.1f},{py(p[1]):.1f}' for p in hull)
                out.append(f'<polygon points="{pts}" fill="{col}" fill-opacity="0.12" stroke="{col}" stroke-width="1"/>')
        for q in queries:
            p = q['point_base_m']
            st = q['results'][f'{max(buffers):.2f}']['at_t_start']['inside'], q['results'][f'{min(buffers):.2f}']['at_t_start']['inside']
            col = '#d62728' if st[1] else ('#ff9900' if st[0] else '#2ca02c')
            out.append(f'<circle cx="{px(p[ia]):.1f}" cy="{py(p[ib]):.1f}" r="5" fill="{col}" stroke="black"/>'
                       f'<text x="{px(p[ia]) + 8:.1f}" y="{py(p[ib]) + 4:.1f}" font-size="11">{q["id"]}</text>')
    ly = H - 130
    items = [('#2ca02c', f't = {zone.samples[0]["t_s"]:.3f} s link OBB (start)'), ('#d62728', f't = {zone.samples[-1]["t_s"]:.3f} s link OBB (end)'),
             (colors[0.0], 'swept bounding box, buffer 0 (collision-mesh OBBs)')]
    items += [(colors[b], f'swept bounding box + {b:.2f} m buffer ({b * 100:.0f} cm)') for b in buffers]
    for i, (c, txt) in enumerate(items):
        out.append(f'<rect x="{30 + (i % 2) * 560}" y="{ly + (i // 2) * 22}" width="24" height="12" fill="{c}" fill-opacity="0.35" stroke="{c}"/>'
                   f'<text x="{62 + (i % 2) * 560}" y="{ly + (i // 2) * 22 + 11}">{txt}</text>')
    out.append(f'<text x="30" y="{H - 20}">Query points (synthetic, base_link m): red = inside 0.10 m buffer, orange = inside 0.20 m only, green = outside both (at the sample time stated in the JSON). '
               'Dashed boxes are bounding boxes of all sampled rounded boxes, not the exact union.</text>')
    out.append('</svg>')
    return '\n'.join(out)


# ---------------------------------------------------------------- build report
def build(args):
    urdf_path, traj_path = Path(args.urdf), Path(args.trajectory)
    buffers = sorted(set(round(float(b), 6) for b in args.buffers_m))
    if len(buffers) < 2 or buffers[0] <= 0:
        raise DangerZoneError('need at least two distinct positive buffers (e.g. 0.10 0.20)')
    model = parse_urdf(urdf_path)
    geoms = load_collision_geometry(model)
    traj = read_trajectory(traj_path)
    if set(traj['joint_names']) != set(controlled_joints(model)):
        raise DangerZoneError(f'trajectory joint_names {traj["joint_names"]} != URDF joints {controlled_joints(model)}')
    t0, t1 = traj['points'][0]['t_s'], traj['points'][-1]['t_s']
    times = sample_times(t0, t1, args.sample_dt_s)
    zone = DangerZone(model, geoms, traj, times)

    # per buffer geometry / swept bounds
    n = len(zone.samples)
    def swept(buffer_m, links=None):
        bs = [obb_aabb(o, buffer_m) for s in zone.samples for l, o in s['obb'].items() if links is None or l in links]
        return {'min_m': [min(b['min_m'][i] for b in bs) for i in range(3)], 'max_m': [max(b['max_m'][i] for b in bs) for i in range(3)]}
    def vol(b):
        return (b['max_m'][0] - b['min_m'][0]) * (b['max_m'][1] - b['min_m'][1]) * (b['max_m'][2] - b['min_m'][2])
    comparison = {'buffers': {}, 'swept_aabb_unbuffered': swept(0.0)}
    link_names = [g['link'] for g in geoms]
    for b in buffers:
        key = f'{b:.2f}'
        sw = swept(b)
        comparison['buffers'][key] = {
            'buffer_m': b, 'definition': 'rounded box: points within b metres (inclusive) of the collision-mesh OBB (Minkowski sum OBB + ball b)',
            'swept_aabb_all_links': sw, 'swept_aabb_size_m': [sw['max_m'][i] - sw['min_m'][i] for i in range(3)],
            'swept_aabb_volume_m3': vol(sw), 'swept_aabb_volume_kind': 'volume of the bounding box of every sampled rounded box (outer envelope, NOT the union volume)',
            'per_link_swept_aabb': {l: swept(b, {l}) for l in link_names},
            'per_link_rounded_box_volume_m3': {g['link']: rounded_box_volume(g['obb_half_extents_m'], b) for g in geoms}}
        comparison['buffers'][key]['sum_of_link_rounded_box_volumes_m3'] = sum(comparison['buffers'][key]['per_link_rounded_box_volume_m3'].values())
        comparison['buffers'][key]['sum_kind'] = 'sum of per-link volumes at one pose: double counts overlaps, NOT the union volume; union volume not computed'
    lo_k, hi_k = f'{buffers[0]:.2f}', f'{buffers[-1]:.2f}'
    inner, outer = comparison['buffers'][lo_k]['swept_aabb_all_links'], comparison['buffers'][hi_k]['swept_aabb_all_links']
    aabb_contained = all(outer['min_m'][i] <= inner['min_m'][i] + EPS and outer['max_m'][i] >= inner['max_m'][i] - EPS for i in range(3))
    # per sample/link containment of the buffered AABBs
    sample_contained = all(
        all(obb_aabb(o, buffers[-1])['min_m'][i] <= obb_aabb(o, buffers[0])['min_m'][i] + EPS and obb_aabb(o, buffers[-1])['max_m'][i] >= obb_aabb(o, buffers[0])['max_m'][i] - EPS for i in range(3))
        for s in zone.samples for o in s['obb'].values())
    # numeric inclusion test with deterministic random points (inner inside => outer inside)
    rng = random.Random(18)
    sw = comparison['buffers'][hi_k]['swept_aabb_all_links']
    viol, n_inner, n_outer, n_pts = 0, 0, 0, 3000
    for _ in range(n_pts):
        p = [rng.uniform(sw['min_m'][i], sw['max_m'][i]) for i in range(3)]
        idx = rng.randrange(n)
        a, b = zone.query_point(p, idx, buffers[0]), zone.query_point(p, idx, buffers[-1])
        n_inner += a['inside']
        n_outer += b['inside']
        if a['inside'] and not b['inside']:
            viol += 1
    comparison['containment_check'] = {'inner_buffer_m': buffers[0], 'outer_buffer_m': buffers[-1], 'swept_aabb_contained': aabb_contained,
                                      'per_sample_link_aabb_contained': sample_contained, 'random_points': n_pts, 'seed': 18,
                                      'inside_inner': n_inner, 'inside_outer': n_outer, 'violations_inner_inside_but_outer_outside': viol}

    # synthetic query points: anchored on the distal link OBB at the first sample, along its local axis 0 beyond the face
    anchor = geoms[-1]['link']
    o6 = zone.samples[0]['obb'][anchor]
    queries = []
    def add(qid, point, desc):
        queries.append({'id': qid, 'synthetic': True, 'description': desc, 'point_base_m': point, 'frame': 'base_link', 'unit': 'm'})
    for d in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.40):
        add(f'Q_distal_x_{int(round(d * 100)):02d}cm', [o6['center_m'][i] + o6['axes'][0][i] * (o6['half_extents_m'][0] + d) for i in range(3)],
            f'SYNTHETIC: {d:.2f} m beyond the +axis0 face of the {anchor} (distal link) collision OBB at t={zone.samples[0]["t_s"]:.3f} s (boundary cases at 0.10/0.20)')
    add('Q_base_above', [0.0, 0.0, 0.0], 'SYNTHETIC: base_link origin (inside the fixed base collision body region)')
    add('Q_far', [3.0, 3.0, 3.0], 'SYNTHETIC: far point, expected outside everything')
    last = n - 1
    for q in queries:
        q['results'] = {}
        for b in buffers:
            key = f'{b:.2f}'
            r0, r1 = zone.query_point(q['point_base_m'], 0, b), zone.query_point(q['point_base_m'], last, b)
            ot = zone.query_over_time(q['point_base_m'], b)
            q['results'][key] = {'at_t_start': {k: r0[k] for k in ('inside', 'min_distance_m', 'nearest_link', 'conflict_links')},
                                 'at_t_end': {k: r1[k] for k in ('inside', 'min_distance_m', 'nearest_link', 'conflict_links')},
                                 'first_conflict_over_sampled_times': ot}
        q['evaluated_sample_times_s'] = {'start': zone.samples[0]['t_s'], 'end': zone.samples[-1]['t_s']}
    # expectations at t start: boundary points (0.10 / 0.20 beyond the link_6 face) must be inside (inclusive) their buffer when link_6 is nearest
    checks = {'swept_aabb_contained': aabb_contained, 'per_sample_link_aabb_contained': sample_contained, 'random_violations_zero': viol == 0,
              'start_end_match_trajectory': all(abs(zone.samples[i]['joints_rad'][nm] - traj['points'][j]['positions'][traj['joint_names'].index(nm)]) < 1e-12
                                                for i, j in ((0, 0), (n - 1, -1)) for nm in traj['joint_names']),
              'all_numbers_finite': all(math.isfinite(c) for s in zone.samples for o in s['obb'].values() for c in obb_corners(o)[0] + o['center_m']),
              'far_point_outside_all': not queries[-1]['results'][hi_k]['at_t_start']['inside'] and queries[-1]['results'][hi_k]['first_conflict_over_sampled_times'] is None,
              'distal_boundary_d10_inside_b10': queries[2]['results'][lo_k]['at_t_start']['inside'] or queries[2]['results'][lo_k]['at_t_start']['nearest_link'] != anchor,
              'distal_d15_only_outer': (not queries[3]['results'][lo_k]['at_t_start']['inside'] and queries[3]['results'][hi_k]['at_t_start']['inside'])
              or queries[3]['results'][lo_k]['at_t_start']['nearest_link'] != anchor}
    # per-step displacement estimate (sampling-miss)
    max_dq = max(max(abs(zone.samples[i + 1]['joints_rad'][nm] - zone.samples[i]['joints_rad'][nm]) for nm in traj['joint_names']) for i in range(n - 1))
    reach = max(math.sqrt(sum(c * c for c in cc)) for s in zone.samples for o in s['obb'].values() for cc in obb_corners(o))
    pts = traj['points']
    dq_total = {nm: pts[-1]['positions'][i] - pts[0]['positions'][i] for i, nm in enumerate(traj['joint_names'])}
    sampling = {'method': 'piecewise linear interpolation in joint space (rad) between the 2 original goal points',
                'sample_dt_s_requested': args.sample_dt_s, 'sample_count': n, 'first_t_s': times[0], 'last_t_s': times[-1],
                'last_step_s': times[-1] - times[-2],
                'max_joint_step_rad_per_sample': max_dq, 'max_origin_distance_of_any_obb_corner_m': reach,
                'link_point_step_upper_bound_m': 6 * max_dq * reach,
                'sampling_miss_limit': ('Only the sampled instants are evaluated. Between samples a link point can move up to link_point_step_upper_bound_m '
                                        '(crude bound: 6 joints * max joint step * max corner radius); this is an estimate, not a proof, and part of it is covered by the buffer. '
                                        'No continuous-time swept volume and no safety guarantee is claimed.'),
                'velocity_interpretation': ('the file gives zero velocity at both points; linear interpolation ignores velocities and '
                                            'treats time_from_start only as a parameter. A cubic Hermite with zero end velocities would deviate from linear by at most 0.0962 * |dq| per joint '
                                            '(= max |3u^2-2u^3-u|), listed below; the real controller timing / path is unknown.'),
                'hermite_vs_linear_max_joint_deviation_rad': {nm: 0.0962 * abs(v) for nm, v in dq_total.items()},
                'total_joint_change_rad': dq_total}
    prov = {
        'schema': SCHEMA, 'claim': CLAIM, 'calib': 'provisional', 'safety_grade': 'not_safety_rated', 'physical_stop': 'mock',
        'synthetic': True, 'stop_signal_integrated': False,
        'persons': {'status': 'not_evaluated', 'note': 'no person head/hip evaluated; no xyz_base filled; phone_positions (AprilTag board frame) deliberately unused: T_base_phone unknown'},
        'generated_utc': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'frame': 'base_link', 'urdf_root_frame': model['root'], 'units': {'length': 'm', 'angle': 'rad', 'time': 's'},
        'inputs': {'urdf': {'path': str(urdf_path), 'sha256': sha256_file(urdf_path)}, 'trajectory': {'path': str(traj_path), 'sha256': sha256_file(traj_path)},
                   'trajectory_provenance_in_file': traj['provenance'],
                   'collision_meshes': {g['filename']: g['sha256'] for g in geoms}},
        'tool': {'path': 'pipeline/stage18_danger_zone.py', 'sha256': sha256_file(Path(__file__)), 'python': sys.version.split()[0]},
        'trajectory_reconstruction': {'source': 'file goal.trajectory (reconstructed_from_historical_move_event, 2 points at 0.000 s and 3.060 s), not a recorded full robot path',
                                      'points': [{'t_s': p['t_s'], 'positions_rad': p['positions'], 'velocities_rad_s': p['velocities']} for p in pts],
                                      'joint_names': traj['joint_names']},
        'sampling': sampling,
        'geometry_method': {
            'collision_geometry': 'collision STL only (visual DAE never used); mesh scale applied to vertices, then collision origin rpy/xyz, then FK(link)',
            'representation': 'one oriented bounding box per collision mesh in its collision frame (conservative superset of the mesh), then rigid transform by FK',
            'buffer_definition': 'rounded box (Minkowski sum with ball of radius b); inside iff distance(point, OBB) <= b, boundary inclusive',
            'approximation_limits': ['OBB over-covers concave / slender meshes (conservative, not tight)', 'sparse surface points are never used as a solid zone',
                                     'sampled instants only (see sampling.sampling_miss_limit)', 'union volume not computed; swept AABB volume is an outer envelope',
                                     'base_link collision body (link0_c.stl, fixed) included at identity pose', 'URDF fixed frames (ft_frame, base, flange, tool0) have no collision geometry'],
            'collision_meshes': [{k: v for k, v in g.items() if k != 'path'} for g in geoms]},
        'buffers_m': buffers, 'link_order': link_names}
    result = dict(prov)
    result['comparison'] = comparison
    result['synthetic_queries'] = queries
    result['self_checks'] = checks
    result['samples'] = [{'index': i, 't_s': s['t_s'], 'joints_rad': s['joints_rad'],
                          'links': {l: {'obb_base_link': o, 'aabb_unbuffered_m': obb_aabb(o, 0.0),
                                        'aabb_buffered_m': {f'{b:.2f}': obb_aabb(o, b) for b in buffers}} for l, o in s['obb'].items()}}
                         for i, s in enumerate(zone.samples)]
    return zone, result, comparison, queries


def report_md(r):
    c = r['comparison']
    lo, hi = (f'{b:.2f}' for b in (r['buffers_m'][0], r['buffers_m'][-1]))
    L = ['# Stage 18 危險區離線報告 (AIO-283)', '',
         f'- 範圍：僅離線 TM20S URDF＋FK＋重建2點軌跡；calib=provisional、非安全級、physical_stop=mock、真人 not_evaluated、無 xyz_base、synthetic 查詢點明列。',
         f'- 座標／單位：base_link，公尺／弧度／秒。取樣 {r["sampling"]["sample_count"]} 點（{r["sampling"]["first_t_s"]}–{r["sampling"]["last_t_s"]} s，間距 {r["sampling"]["sample_dt_s_requested"]} s，最後一步 {r["sampling"]["last_step_s"]:.3f} s）。',
         f'- 軌跡：原始 goal.trajectory 2 點，關節空間線性插值；兩端速度為 0 但插值不使用速度。僅離線取樣示範，非整段實機軌跡、非連續時間安全保證。',
         f'- 幾何：僅碰撞 STL；每 link 一個定向包圍盒（保守超集）依 FK 轉到 base_link；buffer = 圓角盒（點到包圍盒距離 ≤ b，邊界含）。', '',
         '## 輸入 SHA256', f'- URDF `{r["inputs"]["urdf"]["sha256"]}`', f'- trajectory `{r["inputs"]["trajectory"]["sha256"]}`']
    L += [f'- `{k}` `{v}`' for k, v in r['inputs']['collision_meshes'].items()]
    L += ['', '## 0.10 / 0.20 m 比較（所有取樣時刻的外包盒，非聯集）', '', '| buffer | 外包盒尺寸 x,y,z (m) | 外包盒體積 (m³) | 各 link 圓角盒體積總和 (m³，重疊重複計) |', '|---|---|---|---|']
    for k in (lo, hi):
        b = c['buffers'][k]
        L.append(f'| {k} | {", ".join(f"{v:.3f}" for v in b["swept_aabb_size_m"])} | {b["swept_aabb_volume_m3"]:.4f} | {b["sum_of_link_rounded_box_volumes_m3"]:.4f} |')
    cc = c['containment_check']
    L += ['', f'包含關係：外包盒包含={cc["swept_aabb_contained"]}；每取樣／link 包含={cc["per_sample_link_aabb_contained"]}；隨機 {cc["random_points"]} 點中 inner 內 {cc["inside_inner"]}、outer 內 {cc["inside_outer"]}、違反 {cc["violations_inner_inside_but_outer_outside"]}。',
          '聯集實體體積未計算；以上體積僅為外包盒（外包絡）及各 link 單體總和。', '',
          '## Synthetic 查詢點（base_link, m；起點 t=0 結果）', '', f'| id | xyz | {lo} 內? | {hi} 內? | 最近 link／距離 (m) | {hi} 衝突 link |', '|---|---|---|---|---|---|']
    for q in r['synthetic_queries']:
        a, b = q['results'][lo]['at_t_start'], q['results'][hi]['at_t_start']
        L.append(f'| {q["id"]} | {", ".join(f"{v:.3f}" for v in q["point_base_m"])} | {a["inside"]} | {b["inside"]} | {b["nearest_link"]} / {b["min_distance_m"]:.3f} | {", ".join(b["conflict_links"]) or "-"} |')
    s = r['sampling']
    L += ['', '## 取樣漏失限制', f'- 每步最大關節變化 {s["max_joint_step_rad_per_sample"]:.5f} rad；粗估單步 link 點位移上界 {s["link_point_step_upper_bound_m"]:.4f} m（估計值，非證明）。',
          '- 取樣之間未評估；buffer 只吸收部分位移。Hermite（零速）與線性最大關節差：' + ', '.join(f'{k} {v:.4f} rad' for k, v in s['hermite_vs_linear_max_joint_deviation_rad'].items() if v > 1e-6) + '。',
          '', '## 自檢', *[f'- {k}: {v}' for k, v in r['self_checks'].items()], '']
    return '\n'.join(L)


def resolve_out_dir(path):
    out = Path(path)
    out = (ROOT / out) if not out.is_absolute() else out
    out = out.resolve()
    try:
        out.relative_to(OUT_ROOT.resolve())
    except ValueError as exc:
        raise DangerZoneError(f'out-dir must be under {OUT_ROOT}') from exc
    if out == OUT_ROOT.resolve():
        raise DangerZoneError('out-dir must be a sub directory of evidence/stage18-danger-zone/')
    if out.exists() and any(out.iterdir()):
        raise DangerZoneError(f'out-dir exists and is not empty (no overwrite): {out}')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--urdf', required=True)
    ap.add_argument('--trajectory', required=True)
    ap.add_argument('--buffers-m', nargs='+', type=float, default=[0.10, 0.20])
    ap.add_argument('--sample-dt-s', type=float, default=0.05)
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args(argv)
    try:
        out = resolve_out_dir(args.out_dir)
        zone, result, comparison, queries = build(args)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'danger_zone.json').write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
        small = {k: result[k] for k in ('schema', 'claim', 'calib', 'safety_grade', 'physical_stop', 'synthetic', 'persons', 'frame', 'units', 'inputs', 'sampling',
                                        'buffers_m', 'comparison', 'synthetic_queries', 'self_checks')}
        (out / 'buffer_comparison.json').write_text(json.dumps(small, indent=1, allow_nan=False) + '\n')
        (out / 'buffer_comparison.svg').write_text(render_svg(zone, result['buffers_m'], queries, comparison))
        (out / 'report.md').write_text(report_md(result))
    except DangerZoneError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2
    ok = all(result['self_checks'].values())
    print(json.dumps({'out_dir': str(out), 'samples': len(zone.samples), 'self_checks': result['self_checks'], 'ok': ok}, indent=1))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
