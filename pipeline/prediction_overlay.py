"""AIO-370 operator pictures, DISPLAY ONLY: draw where the person and the arm are and where the realtime run predicted them to be 0.5 s later.
Nothing here feeds a decision; it only reads what the realtime run already wrote (realtime/person_motion.jsonl, predictive.jsonl, decisions.jsonl,
overlay_cams.json) and draws it into a picture of the same moment.

Person path (yellow arrow) is drawn ONLY when the person really moves. A pose detection that jumps for one frame, or jitters back and forth while the
person stands, gives the tracker a velocity although nobody moved; that would draw a false path. MOVING (all must hold, values a-priori, not measured):
  - at least `min_steps` raw position steps inside the last `window_s`, and at least `min_steps` of them point the same way as their sum;
  - the sum of those raw steps (net displacement) >= `min_net_m`;            (jitter: the steps cancel)
  - net / path length >= `straightness`;                                      (jitter: long path, short net)
  - no single step is more than `max_step_share` of the path;                 (one jump: one step is the whole path)
  - the filtered speed >= `min_speed_mps`.
Otherwise the person is drawn as a ring without an arrow ("Stationary"). The arm path (purple) comes from the joint velocity the driver reports and is drawn
when the last link is predicted to move >= `arm_min_move_m`.
"""
import bisect
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / 'pipeline'), str(ROOT / 'ros2_ws' / 'src' / 'ws_perception')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GATE = {'window_s': 1.0, 'min_steps': 3, 'min_net_m': 0.15, 'straightness': 0.6, 'max_step_share': 0.7, 'min_speed_mps': 0.2, 'arm_min_move_m': 0.02,
        'max_age_s': 1.0}
YELLOW, ORANGE, PURPLE, GREEN, RED, WHITE, GREY = (0, 255, 255), (0, 165, 255), (255, 48, 160), (0, 200, 0), (0, 0, 255), (255, 255, 255), (160, 160, 160)
LEGEND = ('Yellow arrow: Predicted person position in 0.5 s (shown only when movement is confirmed)',
          'Circles and lines: Current person position (head, hip) | Green circle: Normal range | Red circle: Danger range',
          'ID: Person identifier | Purple box: Current arm position | Light purple box and arrow: Predicted arm position in 0.5 s',
          'Distance: Distance from the person to the nearest robot arm segment')
LEGEND_TRIAL = ('Red circle: Current detected person position | White cross: Origin (0 point) | Green diamond: Ground-truth distance marker',
                'Connecting line: Origin to detected position | Ground-truth distance is based on the manually placed marker',
                'Circles and lines: Person head and hip positions | ID: Person identifier | Error: Green = within 5 cm, Orange = greater than 5 cm')
LEGEND_DETECT = ('Red box: Person detection | Green dots: Pose keypoints | Yellow cross: Head position | Cyan cross: Hip position (from pose keypoints)',
                 'Circles and lines: Person position markers | ID: Person identifier | Previous detection retained between detection updates')
LILAC = (255, 190, 225)      # the arm is purple (Owner, 2026-12-16): PURPLE = now, LILAC (light purple) = its 0.5 s prediction; BGR
LINK_NAME = {'base_link': 'Base', 'link_1': 'Joint 1', 'link_2': 'Joint 2', 'link_3': 'Joint 3', 'link_4': 'Joint 4', 'link_5': 'Joint 5', 'link_6': 'Joint 6'}
STATUS = {'clear': ('Area Clear', GREEN), 'danger': ('Person Detected - Danger', RED), 'unknown': ('Person Detected - Position/Data Uncertain', ORANGE)}
NO_STATUS = 'No Assessment'


def moving(steps, speed, p=GATE):
    """steps: raw displacement vectors [m] of the newest window, oldest first. See the module text."""
    steps = [np.asarray(s, float) for s in steps]
    if len(steps) < p['min_steps'] or speed is None or speed < p['min_speed_mps']:
        return False
    net = np.sum(steps, axis=0)
    lens = [float(np.linalg.norm(s)) for s in steps]
    path, n_net = sum(lens), float(np.linalg.norm(net))
    if path <= 0 or n_net < p['min_net_m'] or n_net / path < p['straightness'] or max(lens) > p['max_step_share'] * path:
        return False
    return sum(1 for s in steps if float(np.dot(s, net)) > 0) >= p['min_steps']


def read_jsonl(path, tail_bytes=None):
    rows = []
    try:
        with open(path, 'rb') as f:
            if tail_bytes:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - tail_bytes))
                data = f.read()
                if size > tail_bytes:
                    data = data.split(b'\n', 1)[-1]
            else:
                data = f.read()
    except OSError:
        return rows
    for line in data.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


class Timeline:
    """What the realtime run knew at a time tau. Built from the rows of one run (whole files for a video, the file tails for the live page)."""

    def __init__(self, motion, predictive, decisions, params=None):
        self.p = {**GATE, **(params or {})}
        self.tracks = {}
        for r in motion:
            if r.get('position_m') is None or r.get('tau') is None:
                continue
            self.tracks.setdefault((r['global_id'], r['point']), []).append(r)
        for rows in self.tracks.values():
            rows.sort(key=lambda r: r['tau'])
            for i, r in enumerate(rows):
                steps, j = [], i
                while j >= 0 and r['tau'] - rows[j]['tau'] < self.p['window_s']:
                    d = rows[j].get('displacement') or {}
                    if d.get('available') and d.get('delta_m') and rows[j].get('status') == 'updated':
                        steps.append(d['delta_m'])
                    j -= 1
                r['_moving'] = bool(r.get('valid')) and moving(steps[::-1], r.get('speed_mps'), self.p)
        self.track_taus = {k: [r['tau'] for r in v] for k, v in self.tracks.items()}
        self.pred = sorted((r for r in predictive if r.get('tau') is not None), key=lambda r: r['tau'])
        self.pred_taus = [r['tau'] for r in self.pred]
        self.dec = sorted((r for r in decisions if r.get('event') == 'frame' and r.get('tau') is not None), key=lambda r: r['tau'])
        self.dec_taus = [r['tau'] for r in self.dec]

    @staticmethod
    def _latest(taus, rows, tau, max_age):
        i = bisect.bisect_right(taus, tau) - 1
        return rows[i] if i >= 0 and tau - taus[i] <= max_age else None

    def at(self, tau):
        persons = {}
        for (gid, point), rows in self.tracks.items():
            r = self._latest(self.track_taus[(gid, point)], rows, tau, self.p['max_age_s'])
            if r is None or not r.get('valid') or (r.get('valid_until_tau') is not None and tau > r['valid_until_tau']):
                continue
            pr = r.get('prediction') or {}
            persons.setdefault(gid, {})[point] = {'pos': r['position_m'], 'end': pr.get('xyz_end_m'), 'moving': r['_moving'], 'speed': r.get('speed_mps'),
                                                  'n_views': (r.get('availability') or {}).get('n_views')}
        pr = self._latest(self.pred_taus, self.pred, tau, self.p['max_age_s'])
        arm = None
        if pr is not None and (pr.get('arm') or {}).get('available'):
            a = pr['arm']
            arm = {'q0': a.get('joint_position_at_tau_rad'), 'q1': a.get('joint_position_at_horizon_rad'),
                   'moving': (a.get('last_link_displacement_m') or 0.0) >= self.p['arm_min_move_m'], 'links': a.get('links')}
        d = self._latest(self.dec_taus, self.dec, tau, self.p['max_age_s'])
        return {'tau': tau, 'persons': persons, 'arm': arm, 'danger': set((pr or {}).get('danger_persons') or []) | set((d or {}).get('persons_in_danger') or []),
                'status': d and d.get('status'), 'min_distance_m': d and d.get('min_distance_m'), 'min_distance_link': d and d.get('min_distance_link'), 'reasons': (d or {}).get('reasons') or []}


class Scene:
    """Cameras (base_link -> pixel) and the arm model of one run, from realtime/overlay_cams.json (written by the realtime run) or the same dict."""

    def __init__(self, doc):
        from ws_perception.point_tracking_3d import CameraModel
        import stage18_danger_zone as dz
        self.dz = dz
        self.cams = {c: CameraModel.build(c, v['K'], v['D'], np.array(v['T_base_phone'], float), v['size']) for c, v in doc['cameras'].items()}
        self.model, self._fk, self._geoms, self._box = dz.parse_urdf(doc['urdf']), {}, None, {}

    @staticmethod
    def load(run_dir):
        return Scene(json.loads((Path(run_dir) / 'realtime' / 'overlay_cams.json').read_text(encoding='utf-8')))

    def px(self, cam, xyz, k):
        """base_link point -> picture pixel (int, int) or None (behind the camera / far outside)."""
        uv, z = self.cams[cam].project(xyz)
        if z <= 0.05 or not np.all(np.isfinite(uv)):
            return None
        w, h = self.cams[cam].size
        if not (-w <= uv[0] <= 2 * w and -h <= uv[1] <= 2 * h):
            return None
        return int(round(uv[0] * k)), int(round(uv[1] * k))

    def arm_points(self, q, links):
        key = tuple(round(float(q[n]), 4) for n in sorted(q))
        if key not in self._fk:
            if len(self._fk) > 4096:
                self._fk.clear()
            try:
                poses = self.dz.forward_kinematics(self.model, {n: float(v) for n, v in q.items()})
                self._fk[key] = [[poses[n][i][3] for i in range(3)] for n in list(links or []) + [x for x in ('flange',) if x in poses] if n in poses]
            except Exception:      # noqa: BLE001  display only
                self._fk[key] = []
        return self._fk[key]


    def arm_boxes(self, q):
        """The 8 corners (base_link) of every link box at joint angles q: the same boxes (collision-mesh OBBs) the distance rule measures to.
        AIO-370: the picture draws these, not a line through the link frame origins - on the TM20S those origins sit on the joint axes, off to
        the side of the arm body, so the line cut past the real arm.  [] when the meshes cannot be read (the caller falls back to the line)."""
        key = tuple(round(float(q[n]), 4) for n in sorted(q))
        if key not in self._box:
            if len(self._box) > 4096:
                self._box.clear()
            try:
                if self._geoms is None:
                    self._geoms = self.dz.load_collision_geometry(self.model)
                poses = self.dz.forward_kinematics(self.model, {n: float(v) for n, v in q.items()})
                self._box[key] = [self.dz.obb_corners(self.dz.obb_in_base(poses, g)) for g in self._geoms]
            except Exception:      # noqa: BLE001  display only
                self._geoms, self._box[key] = (self._geoms or []), []
        return self._box[key]


def arm_outline(shape, polys):
    """The outer contours of the union of the link boxes' projections (each a convex polygon of pixels).  AIO-370 (Owner, 2026-12-16): the
    arm is one outline - where two boxes overlap in the picture, the edges inside the overlap are not drawn (nor a box's own inner edges)."""
    import cv2
    mask = np.zeros(shape[:2], np.uint8)
    for pts in polys:
        cv2.fillConvexPoly(mask, cv2.convexHull(np.array(pts, np.int32)), 255)
    return cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]


def draw_arm(img, scene, cam, k, q, links, color, width):
    """Draw the arm at joint angles q as the outline of its link boxes taken together; the old line through the frame origins only when no
    box can be drawn. Returns the flange pixel."""
    import cv2
    polys = [cs for cs in ([scene.px(cam, c, k) for c in corners] for corners in scene.arm_boxes(q)) if all(cs)]
    if polys:
        cv2.drawContours(img, arm_outline(img.shape, polys), -1, color, width)
    pts = [p for p in (scene.px(cam, x, k) for x in scene.arm_points(q, links)) if p]
    if not polys and len(pts) >= 2:
        cv2.polylines(img, [np.array(pts, np.int32)], False, color, width + 1)
    return pts[-1] if pts else None


_FONT, _TEXT = {}, {}


def _font(size):
    if size not in _FONT:
        from PIL import ImageFont
        _FONT[size] = None
        for f in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',
                  '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc', '/usr/share/fonts/truetype/arphic/uming.ttc'):
            try:
                _FONT[size] = ImageFont.truetype(f, size)
                break
            except OSError:
                pass
    return _FONT[size]


def text(img, xy, s, color=WHITE, size=22, bg=(0, 0, 0)):
    """Text with a dark box behind it (Chinese needs PIL + a CJK font; without them the ASCII part is drawn with OpenCV). Returns the box height."""
    import cv2
    key = (s, color, size, bg)
    if key not in _TEXT:
        if len(_TEXT) > 1024:
            _TEXT.clear()
        patch = None
        try:
            from PIL import Image, ImageDraw
            font = _font(size)
            if font is not None:
                x0, y0, x1, y1 = font.getbbox(s)
                im = Image.new('RGB', (x1 + 12, size + 12), bg[::-1])
                ImageDraw.Draw(im).text((6, 4 - min(0, y0)), s, font=font, fill=color[::-1])
                patch = np.asarray(im)[:, :, ::-1].copy()
        except Exception:      # noqa: BLE001  display only
            patch = None
        if patch is None:
            a = s.encode('ascii', 'replace').decode()
            (tw, th), _ = cv2.getTextSize(a, cv2.FONT_HERSHEY_SIMPLEX, size / 30.0, 2)
            patch = np.full((th + 14, tw + 12, 3), bg, np.uint8)
            cv2.putText(patch, a, (6, th + 6), cv2.FONT_HERSHEY_SIMPLEX, size / 30.0, color, 2)
        _TEXT[key] = patch
    patch = _TEXT[key]
    x, y = max(0, int(xy[0])), max(0, int(xy[1]))
    h, w = min(patch.shape[0], img.shape[0] - y), min(patch.shape[1], img.shape[1] - x)
    if h > 0 and w > 0:
        img[y:y + h, x:x + w] = patch[:h, :w]
    return patch.shape[0]


def draw_people(img, scene, cam, st, k, arrows=True):
    """Every tracked person of the state `st`: head and hip circles joined by ONE line (Owner, 2026-12-16), the global person id ('ID P3') next to the
    head, and (arrows=True) the 0.5 s prediction arrow of a person that really moves. Colour: red = that id is in danger, green otherwise. Display only."""
    import cv2
    for gid, pts in sorted(st['persons'].items()):
        col = RED if gid in st['danger'] else GREEN
        px = {point: scene.px(cam, v['pos'], k) for point, v in pts.items()}
        if px.get('head') and px.get('hip'):
            cv2.line(img, px['head'], px['hip'], (0, 0, 0), 6)
            cv2.line(img, px['head'], px['hip'], col, 3)
        for point, v in sorted(pts.items()):
            a = px[point]
            if a is None:
                continue
            cv2.circle(img, a, 9, col, 3)
            b = scene.px(cam, v['end'], k) if (arrows and v['moving'] and v.get('end')) else None
            if b is not None:
                cv2.arrowedLine(img, a, b, (0, 0, 0), 6, tipLength=0.25)
                cv2.arrowedLine(img, a, b, YELLOW, 3, tipLength=0.25)
        anchor = px.get('head') or px.get('hip')
        if anchor is None:
            continue
        v = pts['head'] if px.get('head') else pts['hip']
        one = ' (Single-camera estimate)' if v.get('n_views') == 1 else ''
        lab = f"ID {gid} | Moving {v['speed']:.1f} m/s{one}" if (arrows and v['moving']) else (f'ID {gid} | Stationary{one}' if arrows else f'ID {gid}{one}')
        text(img, (anchor[0] + 14, anchor[1] - 30), lab, YELLOW if (arrows and v['moving']) else WHITE, 22, bg=(0, 0, 160) if col == RED else (0, 90, 0))


def legend_lines(img, lines, size=16):
    """The legend at the bottom of a video picture: one text row per entry, stacked upward from the bottom edge (text only, nothing is measured from it)."""
    row = size + 12
    for i, s in enumerate(lines):
        text(img, (8, img.shape[0] - 6 - row * (len(lines) - i)), s, WHITE, size)


def draw_prediction(img, scene, cam, st, legend=True, banner=True):
    """Draw the state `st` (Timeline.at) into img (already upright; any width). Returns img."""
    import cv2
    k = img.shape[1] / float(scene.cams[cam].size[0])
    arm = st.get('arm')
    if arm and arm.get('q0'):
        tip = draw_arm(img, scene, cam, k, arm['q0'], arm.get('links'), PURPLE, 2)
        if arm.get('moving') and arm.get('q1'):
            end = draw_arm(img, scene, cam, k, arm['q1'], arm.get('links'), LILAC, 1)
            if tip and end:
                cv2.arrowedLine(img, tip, end, LILAC, 3, tipLength=0.3)
    draw_people(img, scene, cam, st, k)
    name, col = STATUS.get(st.get('status'), (NO_STATUS, GREY))
    md, ml = st.get('min_distance_m'), st.get('min_distance_link')
    if banner:
        text(img, (8, 8), f"{name} | Nearest distance: {'—' if md is None else '%.2f m' % md}{' (%s)' % LINK_NAME.get(ml, ml) if (md is not None and ml) else ''} | t={st['tau']:.1f} s", col, 24)
    if legend:
        legend_lines(img, LEGEND)
    return img


def draw_trial(img, scene, cam, st, trial):
    """Distance trial picture: detected position now (red), the 0 point (white), the true distance (green, on the line 0 -> detected: only the DISTANCE is the
    truth, its direction is the detected one). trial = {'zero': xyz | None, 'offset': xyz | None, 'distance_m', 'truth_m', 'age_s'}."""
    import cv2
    k = img.shape[1] / float(scene.cams[cam].size[0])
    z, off, truth, d = trial.get('zero'), trial.get('offset'), trial.get('truth_m'), trial.get('distance_m')
    draw_people(img, scene, cam, st, k, arrows=False)
    if z is not None:
        pz = scene.px(cam, z, k)
        if pz:
            cv2.drawMarker(img, pz, WHITE, cv2.MARKER_TILTED_CROSS, 18, 3)
        if off is not None:
            pp = scene.px(cam, [z[i] + off[i] for i in range(3)], k)
            if pz and pp:
                cv2.line(img, pz, pp, WHITE, 1)
            if pp:
                cv2.circle(img, pp, 10, RED, 3)
            n = math.sqrt(sum(x * x for x in off))
            if truth is not None and n > 0.05:
                pt = scene.px(cam, [z[i] + off[i] / n * truth for i in range(3)], k)
                if pt:
                    cv2.drawMarker(img, pt, GREEN, cv2.MARKER_DIAMOND, 20, 3)
    err = None if (d is None or truth is None) else d - truth
    s = (f"Detected distance: {'—' if d is None else '%.3f m' % d} | Actual distance: {'Not marked' if truth is None else '%.2f m' % truth}"
         f" | Error: {'—' if err is None else '%+.3f m' % err} | t={st['tau']:.1f} s")
    text(img, (8, 8), s, GREEN if (err is not None and abs(err) <= 0.05) else (WHITE if err is None else ORANGE), 26)
    if trial.get('age_s') is not None and trial['age_s'] > 1.0:
        text(img, (8, 50), f"Both cameras did not detect the person simultaneously. The displayed detection result is {trial['age_s']:.1f} seconds old.", ORANGE, 20)
    legend_lines(img, LEGEND_TRIAL)
    return img


_LIVE = {}


def live_state(run_dir, tau):
    """For the live page: (Scene, state at tau) from the tails of the run's files, or None when the run has no overlay data. Display only."""
    run_dir = Path(run_dir)
    key = str(run_dir)
    if key not in _LIVE:
        _LIVE.clear()
        try:
            _LIVE[key] = Scene.load(run_dir)
        except Exception:      # noqa: BLE001  display only
            _LIVE[key] = None
    scene = _LIVE[key]
    if scene is None:
        return None
    rt = run_dir / 'realtime'
    tl = Timeline(read_jsonl(rt / 'person_motion.jsonl', 120000), read_jsonl(rt / 'predictive.jsonl', 40000), read_jsonl(rt / 'decisions.jsonl', 20000))
    return scene, tl.at(tau)
