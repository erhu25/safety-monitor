"""Stage 20 (AIO-289): synchronised 3-D person positions in base_link and re-evaluation of the 1096 head/hip candidates.

Steps (each a sub-command writing into ONE new run directory under evidence/stage20-sync-3d/; tools/stage20.sh wraps them):
  check     read-only preflight: tools, pinned inputs (SHA-256), model weights, writable output root
  sync      audio GCC-PHAT between the two phone videos -> sync.json (offset of the Right media clock against the Left one)
  detect    pose detections of one camera on the common 0.2 s grid (same PersonDetector / weights / CPU as stage 17) -> detections_<cam>_<a>-<b>.json
  evaluate  merge saved AIO-279 detections (authoritative for the 1096 candidates) with the synchronised pass, associate the two
            cameras, build per-frame 3-D observations (two-view where both cameras see the hip, otherwise single view + upright-torso
            prior = ASSUMED scale), Kalman-filter them in base_link and score them against the stage 18 TM20S danger zone.

Offline only. No arm / ROS / set_event, no download, no install, no push. calib=provisional, physical_stop=mock, not safety rated.
Exit codes: 0 done; 2 config / input / output-boundary error.
"""
import argparse
import collections
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'pipeline'), str(ROOT / 'pipeline')]
import phone_intrinsics as PI  # noqa: E402
import stage18_risk_integration as ri  # noqa: E402
from ws_perception.point_tracking_3d import CameraModel, GeometryError, GlobalIdentity, PersonScale, PointTracker3D, ray_gap, solve_body_points  # noqa: E402

SCHEMA = 'stage20-sync-3d/1'
CONFIG_SCHEMA = 'stage20-sync-3d-config/1'
CAMERAS = ('left', 'right')
POINTS = ('head', 'hip')
MID_PAIRS = {'hip': (11, 12), 'knee': (13, 14), 'ankle': (15, 16)}
UPPER_PAIRS = {'shoulder': (5, 6)}       # AIO-356: pairing evidence only when no lower-body midpoint is common to both cameras
MOTION_SCHEMA = 'stage20-person-motion/1'
CLAIM = ('離線、暫定：T_base_phone 未經 5 cm 實測；單機深度來自「上身直立」尺度假設；手臂姿態取自 2 點重建軌跡而非影片當下實測；'
         'physical_stop=mock、非安全級。')


class StageError(Exception):
    pass


def _fail(msg):
    raise StageError(msg)


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha(path):
    return ri.sha256_file(path)


def rel(p):
    return ri.rel(p)


def wjson(path, doc, indent=1):
    Path(path).write_text(json.dumps(doc, indent=indent, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def load_config(path, live_config=None):
    try:
        cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        _fail(f'cannot read config {path}: {e}')
    if not isinstance(cfg, dict) or cfg.get('schema') != CONFIG_SCHEMA:
        _fail('wrong config schema')
    for k in ('output_root', 'stage18_config', 'stage19_config', 'cameras', 'sync', 'detection', 'association', 'observation', 'filter', 'trajectory_time'):
        if k not in cfg:
            _fail(f'config.{k} required')
    for c in CAMERAS:
        for k in ('video', 'video_sha256'):
            if not isinstance(cfg['cameras'].get(c, {}).get(k), str):
                _fail(f'config.cameras.{c}.{k} required')
        for k in ('camera_info', 'camera_info_sha256'):
            if k in cfg['cameras'][c]:
                _fail(f'config.cameras.{c}.{k} is no longer accepted (AIO-293): intrinsics come only from the per-phone website files selected in the live config')
    pr = cfg['observation']['torso_prior']
    for k in ('vertical_offset_m', 'sigma_vertical_m', 'sigma_horizontal_m'):
        if not ri._fin(pr.get(k)) or pr[k] <= 0:
            _fail(f'observation.torso_prior.{k} must be > 0')
    tt = cfg['trajectory_time']
    if tt.get('mode') not in ('worst_case_over_trajectory_samples', 'explicit_offset'):
        _fail('trajectory_time.mode must be worst_case_over_trajectory_samples or explicit_offset')
    if tt['mode'] == 'explicit_offset' and not ri._fin(tt.get('media_time_of_trajectory_start_s')):
        _fail('trajectory_time.media_time_of_trajectory_start_s required for explicit_offset')
    cfg['_config_sha256'] = sha(path)
    cfg['_live_config'] = str(live_config or os.environ.get('STAGE20_LIVE_CONFIG') or ROOT / 'configs' / 'stage20_live.json')
    return cfg


def run_dir(cfg, out_arg, create):
    if not out_arg:
        _fail('--output-dir is required for this step')
    out = Path(out_arg).resolve()
    root = rel(cfg['output_root']).resolve()
    if out.parent != root:
        _fail(f'output directory must be a direct child of {root}')
    if create:
        if out.exists():
            _fail(f'output directory exists, nothing overwritten: {out}')
        out.mkdir(parents=True)
    elif not out.is_dir():
        _fail(f'run directory missing (run the sync step first): {out}')
    return out


def new_file(out, name):
    p = out / name
    if p.exists():
        _fail(f'{p} exists, nothing overwritten')
    return p


def file_infos(cfg):
    """{camera: camera_info dict} for the 1211 FILE workflow from the per-phone website files: the model of each camera is the one selected in the live config
    (phones.cameras.<c>.model, phones.intrinsics_dir). No model / missing file / blocked quality -> error; the old Owner camera_info files are never read."""
    lp = Path(cfg['_live_config'])
    try:
        live = json.loads(lp.read_text(encoding='utf-8'))['phones']
    except (OSError, ValueError, KeyError) as e:
        _fail(f'手機內參：讀不到即時設定 {lp}（{e}）；請在 UI 為 Left／Right 選手機型號')
    d = live.get('intrinsics_dir')
    out, errs = {}, []
    for c in CAMERAS:
        try:
            out[c] = PI.load((live.get('cameras', {}).get(c) or {}).get('model'), rel(d) if d else None).camera_info()
        except PI.IntrinsicsError as e:
            errs.append(f'{c}：{e}')
    if errs:
        _fail('手機內參不能使用，1211 影片流程不會改用舊的 camera_info：' + ' / '.join(errs))
    return out


# =============================================================== check (read-only preflight)
def preflight(cfg):
    """Rows (name, ok, detail) for everything the three steps need. Reads only; creates and changes nothing."""
    import os
    import shutil
    rows = []

    def add(name, ok, detail=''):
        rows.append((name, bool(ok), str(detail)))

    def pinned(name, path, want):
        p = rel(path)
        if not p.is_file():
            return add(name, False, f'missing: {path}')
        got = sha(p)
        add(name, got == want, path if got == want else f'SHA-256 differs from the config: {path}')

    for tool in ('ffmpeg',):
        add(tool, shutil.which(tool), shutil.which(tool) or 'not on PATH')
    for mod in ('numpy', 'cv2', 'ultralytics'):
        add(f'python module {mod}', importlib.util.find_spec(mod) is not None, 'importable' if importlib.util.find_spec(mod) else 'not installed in this interpreter')
    for c in CAMERAS:
        pinned(f'{c} video', cfg['cameras'][c]['video'], cfg['cameras'][c]['video_sha256'])
    try:
        file_infos(cfg)
        add('手機內參（檔案流程）', True, '左右型號都可用於定位')
    except StageError as e:
        add('手機內參（檔案流程）', False, e)
    mdl = cfg['detection']['model']
    pinned('model weights', mdl['weights_path'], mdl['sha256'])
    pinned('stage18 config', cfg['stage18_config'], cfg['stage18_config_sha256'])
    pinned('stage19 config', cfg['stage19_config'], cfg['stage19_config_sha256'])
    root = rel(cfg['output_root'])
    probe = root
    while not probe.exists():
        probe = probe.parent
    add('output root writable', os.access(probe, os.W_OK | os.X_OK), root if os.access(probe, os.W_OK | os.X_OK) else f'no write permission for this user: {probe}')
    return rows


def cmd_check(cfg, a):
    rows = preflight(cfg)
    for name, ok, detail in rows:
        print(f"{'OK  ' if ok else 'FAIL'} {name}: {detail}")
    bad = sum(not ok for _, ok, _ in rows)
    print(f'check: {len(rows) - bad}/{len(rows)} OK')
    return 0 if bad == 0 else 2


# =============================================================== sync (audio)
def gcc_phat_lag(a, b, sr, search_s):
    """Lag (s) by which b is delayed against a (b(t) ~ a(t - lag)), PHAT-weighted, limited to +-search_s. Returns (lag, peak, peak/next)."""
    n = len(a) + len(b)
    nf = 1 << (n - 1).bit_length()
    A, B = np.fft.rfft(a - np.mean(a), nf), np.fft.rfft(b - np.mean(b), nf)
    X = B * np.conj(A)
    c = np.fft.irfft(X / (np.abs(X) + 1e-9), nf)
    m = int(round(search_s * sr))
    c = np.abs(np.concatenate([c[-m:], c[:m + 1]]))
    k = int(np.argmax(c))
    pk = float(c[k])
    c2 = c.copy()
    c2[max(0, k - int(0.005 * sr)):k + int(0.005 * sr) + 1] = 0
    return (k - m) / sr, pk, pk / (float(c2.max()) + 1e-12)


def estimate_offset(left, right, sr, window_s, search_s, agree_tol_s):
    """Windowed GCC-PHAT. offset = t_right - t_left of the same sound (Right media time minus Left media time)."""
    n, w, rows = min(len(left), len(right)), int(window_s * sr), []
    for k in range(n // w):
        a, b = left[k * w:(k + 1) * w], right[k * w:(k + 1) * w]
        if np.std(a) < 1e-6 or np.std(b) < 1e-6:
            rows.append({'window_start_s': k * window_s, 'lag_s': None, 'peak_ratio': None, 'reason': 'silent_window'})
            continue
        lag, pk, ratio = gcc_phat_lag(a, b, sr, search_s)
        rows.append({'window_start_s': k * window_s, 'lag_s': lag, 'peak': pk, 'peak_ratio': ratio})
    lags = np.array([r['lag_s'] for r in rows if r['lag_s'] is not None])
    if lags.size == 0:
        return {'offset_s': None, 'windows': rows, 'agreeing_windows': 0, 'usable_windows': 0}
    med = float(np.median(lags))
    agree = lags[np.abs(lags - med) <= agree_tol_s]
    return {'offset_s': float(np.median(agree)), 'median_all_windows_s': med, 'agreeing_windows': int(agree.size), 'usable_windows': int(lags.size),
            'agreeing_spread_s': [float(agree.min()), float(agree.max())], 'agreeing_std_s': float(np.std(agree)),
            'chance_agreement_probability_per_window': min(1.0, 2 * agree_tol_s / (2 * search_s)), 'windows': rows}


def read_audio(path, sr):
    try:
        r = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-vn', '-ac', '1', '-ar', str(sr), '-f', 's16le', '-'],
                           capture_output=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as e:
        _fail(f'ffmpeg failed for {path}: {e}')
    if r.returncode != 0 or not r.stdout:
        _fail(f'ffmpeg could not decode audio of {path}: {r.stderr.decode(errors="replace")[:300]}')
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32)


def cmd_sync(cfg, a):
    for c in CAMERAS:
        p = rel(cfg['cameras'][c]['video'])
        if not p.is_file():
            _fail(f'video missing: {p}')
        if sha(p) != cfg['cameras'][c]['video_sha256']:
            _fail(f'video SHA mismatch for {c}')
    out = run_dir(cfg, a.output_dir, create=True)
    s = cfg['sync']
    aud = {c: read_audio(rel(cfg['cameras'][c]['video']), s['sample_rate_hz']) for c in CAMERAS}
    est = estimate_offset(aud['left'], aud['right'], s['sample_rate_hz'], s['window_s'], s['search_s'], s['agree_tol_s'])
    ok = est['offset_s'] is not None and est['agreeing_windows'] >= s['min_agreeing_windows']
    doc = {'schema': SCHEMA + '/sync', 'method': 'windowed GCC-PHAT on mono audio decoded by ffmpeg',
           'definition': 'offset_s = (Right media time) - (Left media time) of the same sound; common time tau = Left media time = Right media time - offset_s',
           'params': s, 'audio_seconds': {c: len(aud[c]) / s['sample_rate_hz'] for c in CAMERAS}, 'status': 'measured' if ok else 'not_established', **est,
           'limits': ['audio/video alignment inside each file is taken from the container timestamps and is NOT verified here (uncertainty about +-1 frame, 33 ms)',
                      'sound travel between the phones (4.68 m baseline) can shift the audio offset by up to 13.6 ms',
                      'valid for these two files only; live phone streams need capture timestamps on a common clock (same interface: per-frame common time)'],
           'video_sha256': {c: cfg['cameras'][c]['video_sha256'] for c in CAMERAS}}
    wjson(out / 'sync.json', doc)
    print(json.dumps({k: doc[k] for k in ('status', 'offset_s', 'agreeing_windows', 'usable_windows', 'agreeing_spread_s')}))
    return 0 if ok else 2


# =============================================================== detect (synchronised grid)
def cmd_detect(cfg, a):
    import cv2
    out = run_dir(cfg, a.output_dir, create=False)
    det, cam = cfg['detection'], a.camera
    t0, t1, dt = float(a.t_start), (math.inf if a.t_end is None else float(a.t_end)), det['interval_s']
    if not (math.isfinite(t0) and t0 >= 0 and t1 > t0):
        _fail('need 0 <= --t-start < --t-end')
    target = new_file(out, f"detections_{cam}_{int(round(t0)):04d}-{'end' if a.t_end is None else format(int(round(t1)), '04d')}.json")
    mdl = det['model']
    from ws_perception.detector import PersonDetector
    try:
        detector = PersonDetector(ROOT, mdl['weights_path'], mdl['confidence_threshold'], task=mdl['task'], device=mdl['device'])
    except Exception as e:
        _fail(f'model_unavailable: {e}')
    if detector.weights_sha256 != mdl['sha256']:
        _fail(f'model SHA mismatch: {detector.weights_sha256}')
    cap = cv2.VideoCapture(str(rel(cfg['cameras'][cam]['video'])))
    if not cap.isOpened():
        _fail('cannot open video')
    if t0 > 2.0:
        cap.set(cv2.CAP_PROP_POS_MSEC, (t0 - 2.0) * 1000.0)
    k = int(math.ceil(t0 / dt - 1e-9))
    samples = []
    try:
        while True:
            if not cap.grab():
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t + 1e-9 < k * dt:
                continue
            if t >= t1 - 1e-9:
                break
            ok, frame = cap.retrieve()
            if not ok:
                break
            h, w = frame.shape[:2]
            dets = [{'bbox_xyxy': list(d.bbox_xyxy), 'confidence': d.confidence,
                     'keypoints': [None if p is None else {'x': p.x, 'y': p.y, 'confidence': p.confidence} for p in d.keypoints]}
                    for d in detector.detect(frame) if d.label == 'person']
            samples.append({'camera': cam, 't': t, 'grid_t': k * dt, 'frame_index': int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1, 'image_size': [w, h], 'dets': dets})
            while k * dt <= t + 1e-9:
                k += 1
    finally:
        cap.release()
    wjson(target, {'schema': SCHEMA + '/detections', 'camera': cam, 't_start_s': t0, 't_end_s': a.t_end if a.t_end is None else t1, 'interval_s': dt, 'model_sha256': detector.weights_sha256,
                   'device': mdl['device'], 'video_sha256': cfg['cameras'][cam]['video_sha256'],
                   'note': 'bbox / keypoints / confidence exactly as returned by PersonDetector; t = media position (cv2 CAP_PROP_POS_MSEC); frame = first frame at or after the grid time',
                   'samples': samples}, indent=None)
    print(json.dumps({'camera': cam, 'samples': len(samples), 'detections': sum(len(s['dets']) for s in samples), 'file': target.name}))
    return 0


# =============================================================== evaluate helpers
def head_hip(kp, rg):
    """Head proxy / hip midpoint pixels with exactly the stage 18 real_guard rules. Returns {'head': (pixel, conf)|None, 'hip': ...}."""
    thr = rg['min_keypoint_confidence']
    ok = lambda i: kp[i] is not None and kp[i]['confidence'] >= thr  # noqa: E731
    used = [int(i) for i in rg['head_keypoints'] if ok(int(i))]
    head = None
    if used:
        head = ([sum(kp[i]['x'] for i in used) / len(used), sum(kp[i]['y'] for i in used) / len(used)], sum(kp[i]['confidence'] for i in used) / len(used))
    hips = [int(i) for i in rg['hip_keypoints']]
    hip = None
    if all(ok(i) for i in hips):
        hip = ([sum(kp[i]['x'] for i in hips) / 2, sum(kp[i]['y'] for i in hips) / 2], min(kp[i]['confidence'] for i in hips))
    # AIO-370: which head keypoints the proxy was made of, so a left/right pair can use only the keypoints BOTH phones see (pair_head)
    return {'head': head, 'hip': hip, 'head_kp': {i: (kp[i]['x'], kp[i]['y'], kp[i]['confidence']) for i in used}}


def pair_head(a, b):
    """AIO-370: head proxy of ONE person seen by both phones. head_hip averages whichever of nose / eyes / ears each phone sees on its own; a phone
    in front sees the face and a phone behind only the ears, so the two 'head' rays aim at different places on the head (measured on
    dir-1216-2-d165024: ray gap 4.1 cm, +5 cm bias of the walked distance). Here both proxies are rebuilt from the keypoints common to both phones.
    Returns (a2, b2, n_common): copies with the new 'head' when a common subset exists and differs from what a phone used; otherwise the same
    objects (n_common 0 = no keypoint in common, the proxies stay as they were and the caller counts it; None = no keypoint list to work with)."""
    ka, kb = a['hh'].get('head_kp'), b['hh'].get('head_kp')
    if not ka or not kb:
        return a, b, None
    common = sorted(set(ka) & set(kb))
    if not common or len(common) == len(ka) == len(kb):
        return a, b, len(common)

    def mk(d, k):
        head = ([sum(k[i][0] for i in common) / len(common), sum(k[i][1] for i in common) / len(common)], sum(k[i][2] for i in common) / len(common))
        return {**d, 'hh': {**d['hh'], 'head': head, 'head_kp': {i: k[i] for i in common}}}
    return mk(a, ka), mk(b, kb), len(common)


def midpoints(kp, min_conf):
    out = {}
    for name, (i, j) in {**MID_PAIRS, **UPPER_PAIRS}.items():
        if kp[i] is not None and kp[j] is not None and min(kp[i]['confidence'], kp[j]['confidence']) >= min_conf:
            out[name] = [(kp[i]['x'] + kp[j]['x']) / 2, (kp[i]['y'] + kp[j]['y']) / 2]
    return out


class LocalIdAssigner:
    """Camera-local ids by the stage 17 rule (nearest unused bbox centre within max_distance_px, forgotten after forget_after_s), one sample per call (AIO-308)."""

    def __init__(self, cam, pcfg):
        self.cam, self.pcfg, self.prev, self.n = cam, pcfg, {}, 0

    def assign(self, s):
        pcfg, prev = self.pcfg, self.prev
        for k, (_, tt) in list(prev.items()):
            if s['t'] - tt > pcfg['forget_after_s']:
                del prev[k]
        unused = set(prev)
        for d in s['dets']:
            x1, y1, x2, y2 = d['bbox_xyxy']
            c = ((x1 + x2) / 2, (y1 + y2) / 2)
            dist, key = min(((math.dist(c, prev[k][0]), k) for k in unused), default=(math.inf, None))
            if dist <= pcfg['max_distance_px']:
                unused.discard(key)
            else:
                self.n += 1
                key = f'{self.cam}#{self.n}'
            prev[key] = (c, s['t'])
            d['pid'] = key


def assign_ids(samples, cam, pcfg):
    """Camera-local ids by the stage 17 rule over a list of samples. Returns the number of ids created."""
    a = LocalIdAssigner(cam, pcfg)
    for s in samples:
        a.assign(s)
    return a.n


def merge_samples(raw, extra, cam):
    """Saved AIO-279 samples are authoritative at their times; the synchronised pass fills every other grid time."""
    saved = {round(s['t'], 3): s for s in raw['samples'][cam]}
    out, compare = [], []
    for s in extra:
        key = round(s['t'], 3)
        if key in saved:
            sv = saved.pop(key)
            compare.append((sv, s))
            out.append({'t': sv['t'], 'frame_index': sv['frame_index'], 'image_size': list(sv['image_size']), 'source': 'saved_aio279', 'sample': sv['sample'],
                        'dets': [{**d['raw'], 'saved_tid': d['tid']} for d in sv['dets']]})
        else:
            out.append({'t': s['t'], 'frame_index': s['frame_index'], 'image_size': list(s['image_size']), 'source': 'sync_pass', 'sample': None,
                        'dets': [dict(d) for d in s['dets']]})
    for sv in saved.values():   # saved sample with no synchronised-pass frame at that time
        out.append({'t': sv['t'], 'frame_index': sv['frame_index'], 'image_size': list(sv['image_size']), 'source': 'saved_aio279', 'sample': sv['sample'],
                    'dets': [{**d['raw'], 'saved_tid': d['tid']} for d in sv['dets']]})
    out.sort(key=lambda s: s['t'])
    same = n = same_index = count_differs = 0
    worst = 0.0
    for sv, s in compare:
        n += 1
        a, b = [d['raw'] for d in sv['dets']], s['dets']
        same_index += sv['frame_index'] == s['frame_index']
        if len(a) != len(b):
            count_differs += 1
            continue
        dmax = max([abs(x - y) for da, db in zip(a, b) for x, y in zip(da['bbox_xyxy'], db['bbox_xyxy'])] or [0.0])
        worst = max(worst, dmax)
        same += dmax < 1e-6
    return out, {'saved_samples': len(raw['samples'][cam]), 'saved_samples_also_in_sync_pass': n, 'identical_boxes': int(same), 'detection_count_differs': int(count_differs),
                 'max_bbox_abs_diff_px': worst, 'same_frame_index': int(same_index),
                 'frame_index_note': 'cv2 CAP_PROP_POS_FRAMES after a seek is not comparable on a variable-frame-rate file; identical boxes at the same media time show the same frame was decoded',
                 'saved_samples_without_sync_pass_frame': len(saved)}


class ZoneArrays:
    """Vectorised copy of the stage 18 DangerZone samples (same OBBs, same distance definition as dz.distance_to_obb)."""

    def __init__(self, zone):
        self.links = list(zone.samples[0]['obb'].keys())
        self.times = list(zone.times)
        self.C = np.array([[s['obb'][l]['center_m'] for l in self.links] for s in zone.samples])           # S, L, 3
        self.A = np.array([[s['obb'][l]['axes'] for l in self.links] for s in zone.samples])               # S, L, 3 (axis k), 3
        self.H = np.array([[s['obb'][l]['half_extents_m'] for l in self.links] for s in zone.samples])     # S, L, 3

    def distances(self, p):
        """Distance (m) of point p to every link OBB at every trajectory sample: array S x L."""
        local = np.einsum('slki,sli->slk', self.A, np.asarray(p, float) - self.C)
        return np.linalg.norm(np.maximum(np.abs(local) - self.H, 0.0), axis=2)

    def query(self, p, sample_index=None):
        d = self.distances(p)
        if sample_index is not None:
            d = d[sample_index:sample_index + 1]
        per_sample = d.min(axis=1)
        i = int(np.argmin(per_sample))
        return {'distance_min_m': float(per_sample[i]), 'distance_max_over_samples_m': float(per_sample.max()),
                'nearest_link': self.links[int(np.argmin(d[i]))], 'sample_index': i if sample_index is None else sample_index}


def score(za, xyz, speed, cfg18, tt, tau, tol):
    """Risk records per buffer with stage 18 risk_components. Returns (records per buffer, reason or None)."""
    p, idx = cfg18['risk'], None
    if tt['mode'] == 'explicit_offset':
        idx = ri.match_sample(type('Z', (), {'times': za.times})(), tau - tt['media_time_of_trajectory_start_s'], tol)
        if idx is None:
            return None, 'time_unmatched_to_trajectory_sample'
    q = za.query(xyz, idx)
    recs = {}
    for b in cfg18['zone']['buffers_m']:
        inside = q['distance_min_m'] <= b + 1e-9
        comp = ri.risk_components(q['distance_min_m'], inside, speed, p)
        recs[str(b)] = {'inside': bool(inside), 'risk': comp['risk'], 'f_overlap': comp['f_overlap'], 'f_distance': comp['f_distance'], 'f_speed': comp['f_speed'],
                        'alert': bool(comp['risk'] >= p['stop_threshold'])}
    return {'distance_m': q['distance_min_m'], 'distance_max_over_trajectory_samples_m': q['distance_max_over_samples_m'], 'nearest_link': q['nearest_link'],
            'trajectory_sample_index': q['sample_index'], 'buffers': recs}, None


def floor_planes_in_base(cfg):
    f = cfg.get('floor')
    if not f:
        return None
    fp = json.loads(rel(f['floor_planes']).read_text(encoding='utf-8'))
    Tbb = np.array(json.loads(rel(f['board_to_base']).read_text(encoding='utf-8'))['T_base_board'], float)
    out = {}
    for c in CAMERAS:
        b = fp['planes'][c]['board_frame']
        n = Tbb[:3, :3] @ np.array(b['normal'], float)
        d = b['d'] - float(n @ Tbb[:3, 3])
        out[c] = {'normal_base': n.tolist(), 'd': d, 'z_at_base_origin_m': -d / n[2], 'tilt_vs_base_z_deg': math.degrees(math.acos(min(1.0, abs(n[2]))))}
    return out


def height_above_floor(planes, xyz):
    if not planes:
        return None
    return float(np.mean([np.dot(planes[c]['normal_base'], xyz) + planes[c]['d'] for c in CAMERAS]))


def visual_sync_check(cams, merged, pairs0, interval_s, shifts, min_move_px):
    """Independent of the audio: for people who MOVE, the Left hip ray of the same Left id taken k grid steps earlier / later is
    intersected with the Right hip ray at the common time. The median ray gap should be smallest at shift 0 if the videos are aligned."""
    g = lambda tau: int(round(tau / interval_s))  # noqa: E731
    left = {(d['pid'], g(s['tau'])): d for s in merged['left'] for d in s['dets'] if 'hip' in d['mid']}
    right = {(d['pid'], g(s['tau'])): d for s in merged['right'] for d in s['dets'] if 'hip' in d['mid']}
    moving = []
    for tau, dl, dr in pairs0:
        prev = right.get((dr['pid'], g(tau) - 1))
        if 'hip' in dr['mid'] and 'hip' in dl['mid'] and prev is not None and math.dist(prev['mid']['hip'], dr['mid']['hip']) >= min_move_px:
            moving.append((tau, dl, dr))
    rows = []
    for k in shifts:
        gaps = []
        for tau, dl, dr in moving:
            d = left.get((dl['pid'], g(tau) + k))
            if d is not None:
                gap, mid, s, u = ray_gap(*cams['left'].ray(d['mid']['hip']), *cams['right'].ray(dr['mid']['hip']))
                if mid is not None:
                    gaps.append(gap)
        rows.append({'left_shift_s': k * interval_s, 'pairs': len(gaps), 'median_ray_gap_m': float(np.median(gaps)) if gaps else None})
    ok = [r for r in rows if r['median_ray_gap_m'] is not None]
    best = min(ok, key=lambda r: r['median_ray_gap_m'], default=None)
    conclusive = bool(best) and len(ok) > 1 and all(r['median_ray_gap_m'] >= 1.2 * best['median_ray_gap_m'] + 0.005 for r in ok if r is not best)
    return {'moving_pairs': len(moving), 'min_move_px_per_step': min_move_px, 'rows': rows, 'best_left_shift_s': best['left_shift_s'] if best else None,
            'conclusive': conclusive, 'conclusive_rule': 'the best shift must beat every other shift by 20 % + 5 mm of median ray gap',
            'weakness': 'the ray gap only sees motion out of the epipolar plane; the two phones are at almost the same height, so level walking changes it little',
            'meaning': 'video-level check at the 0.2 s grid resolution only; it cannot resolve the +-1 frame audio/video uncertainty'}


# =============================================================== evaluate
def build_cameras(cfg, T, infos=None):
    """infos = {camera: camera_info dict} from the per-phone website intrinsics (AIO-293). Required: there is no file fallback, the old Owner
    camera_info files are never read (callers: live passes the session's models, the file workflow passes file_infos(cfg))."""
    if not infos:
        _fail('沒有提供手機內參（網站逐手機檔）：不讀舊的 camera_info，不能計算')
    cams = {}
    for c in CAMERAS:
        if c not in infos:
            _fail(f'no intrinsics given for {c}')
        ci = infos[c]
        if ci.get('distortion_model') != 'plumb_bob':
            _fail(f'{c}: only plumb_bob supported')
        cams[c] = CameraModel.build(c, ci['k'], ci['d'], T[c], (ci['width'], ci['height']))
    return cams


def associate_ex(cams, dl, dr, acfg, anchor=None):
    """Left/right detections of the same person at one common time. Returns [(i, j, gap_m, n_midpoints, basis)].
    basis 'lower_body': median ray gap of the hip / knee / ankle midpoints both cameras see (as before AIO-356).
    basis 'shoulder' (AIO-356, acfg.upper_body_fallback, default on): ONLY for a left/right pair with NO lower-body midpoint common to both cameras
    (the far stand where Right sees head and shoulders but not the hips): the ray gap of the shoulder midpoint, same max_ray_gap_m limit.
    A pair whose lower-body rays exist and miss is rejected, never rescued by the shoulder. A shoulder match is one point on two rays, so it is
    ambiguous when a detection has a second shoulder candidate whose gap is not clearly worse: the better gap must be <= shoulder_ambiguity_ratio
    (default 0.5) x the other gap, otherwise the worse pair gets no shoulder pairing (no guess).
    The shoulder is one point per camera and the two phones are at almost the same height, so a DIFFERENT person standing elsewhere can give a tiny
    ray gap (a ghost on the epipolar plane). `anchor(point_xyz) -> bool` is therefore the same-person restriction: a shoulder pair counts only when its
    triangulated point lies near an already established person (FrameTracker passes the global-id gate); without a callable the gap is the only test."""
    limit = acfg['max_ray_gap_m']
    fallback = acfg.get('upper_body_fallback', True)
    ratio = acfg.get('shoulder_ambiguity_ratio', 0.5)

    def gap_of(a, b, n, with_mid=False):
        g, mid, s, u = ray_gap(*cams['left'].ray(a['mid'][n]), *cams['right'].ray(b['mid'][n]))
        ok = mid is not None and s > 0 and u > 0
        return ((g, mid) if ok else (None, None)) if with_mid else (g if ok else None)
    cand, sh = [], []
    for i, a in enumerate(dl):
        for j, b in enumerate(dr):
            common = sorted((set(a['mid']) & set(b['mid'])) & set(MID_PAIRS))
            gaps = [g for g in (gap_of(a, b, n) for n in common) if g is not None]
            if gaps:
                if float(np.median(gaps)) <= limit:
                    cand.append((float(np.median(gaps)), i, j, len(gaps), 'lower_body'))
            elif fallback and 'shoulder' in a['mid'] and 'shoulder' in b['mid']:
                g, mid = gap_of(a, b, 'shoulder', True)
                if g is not None and g <= limit and (anchor is None or anchor(mid)):
                    sh.append((g, i, j, 1, 'shoulder'))
    ambiguous = set()
    for g, i, j, n, _ in sh:
        for g2, i2, j2, _, _ in sh:
            if (i2, j2) != (i, j) and (i2 == i or j2 == j) and g > ratio * g2:
                ambiguous.add((i, j))
    cand += [c for c in sh if (c[1], c[2]) not in ambiguous]
    pairs, ul, ur = [], set(), set()
    for g, i, j, n, basis in sorted(cand, key=lambda c: (c[0], c[1], c[2])):
        if i not in ul and j not in ur:
            ul.add(i)
            ur.add(j)
            pairs.append((i, j, g, n, basis))
    return pairs


def associate(cams, dl, dr, acfg):
    """(i, j, gap_m, n_midpoints) per pair; see associate_ex for the pairing basis."""
    return [p[:4] for p in associate_ex(cams, dl, dr, acfg)]


class MotionRecorder:
    """AIO-356: one shared person-motion record per tracked (global id, point) per frame, from the rows of FrameTracker.step (single camera and two
    cameras run the same PointTracker3D and give the same schema). It only SERIALISES what the tracker holds; it decides nothing about danger / clear.
    Per record: position (m, base_link), velocity (m/s; None at 'init', never a fake zero), displacement and dt to the previous VALID observation of the
    SAME (global id, point), availability / scale source and, within `horizon_s`, an ESTIMATED predicted range. Missing / rejected / coasting /
    backwards / stale frames give valid=False and no prediction. State is per (global id, point): nothing is inherited across people or points.
    Estimated = constant-velocity extrapolation of the Kalman state; single-view depth comes from the assumed or measured head-hip length ('scale')."""

    def __init__(self, tracker, horizon_s=0.5, params=None):
        p = {'predict_sigma_k': 2.0, 'max_age_s': 0.5, 'retention_s': 5.0, **(params or {})}
        if not isinstance(horizon_s, (int, float)) or isinstance(horizon_s, bool) or not math.isfinite(horizon_s) or horizon_s <= 0:
            raise ValueError('prediction horizon must be a finite number > 0')
        for k, v in p.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0:
                raise ValueError(f'motion.{k} must be a finite number > 0')
        self.tracker, self.horizon, self.params, self._last = tracker, float(horizon_s), p, {}

    @staticmethod
    def usable(rec, now_tau):
        """True only for a valid record that is not from the future and not older than its max_age_s. Missing / stale = False (never a clear)."""
        return bool(rec and rec.get('valid') and 0 <= now_tau - rec['tau'] <= rec['max_age_s'] + 1e-9)

    def record(self, row):
        est, key, tau = row['est'], (row['global_id'], row['point']), row['tau']
        valid = est['status'] in ('init', 'updated') and bool(est.get('measurement_used')) and est['xyz'] is not None
        grp = row['group']
        views = [c for c in CAMERAS if c in (row.get('members') or {})]
        pt = row.get('obs') or {}
        scale = None
        if pt:
            scale = {'n_views': int(pt['n_views']), 'source': 'two_view' if pt['n_views'] >= 2 else pt.get('scale'),
                     'scale_id': pt.get('scale_id'), 'head_hip_length_m': pt.get('scale_length_m')}
        rec = {'schema': MOTION_SCHEMA, 'tau': float(tau), 'time_basis': 'ROG receive time of the frame, session seconds (not capture time)',
               'global_id': row['global_id'], 'point': row['point'], 'status': est['status'], 'valid': valid, 'reason': est.get('reason'),
               'max_age_s': float(self.params['max_age_s']), 'valid_until_tau': float(tau + self.params['max_age_s']),
               'cameras': views, 'pair_basis': (grp.get('basis') if grp.get('left') is not None and grp.get('right') is not None else 'single_camera'),
               'availability': scale, 'position_m': None, 'velocity_mps': None, 'speed_mps': None, 'velocity_sigma_mps': None,
               'displacement': None, 'prediction': None}
        prev = self._last.get(key)
        if prev is not None and tau - prev['tau'] > self.params['retention_s']:
            prev = self._last.pop(key)
            prev = None
        if est['status'] == 'init' and prev is not None:
            self._last.pop(key)      # a reinitialised track: the old observation does not belong to it
            prev = None
        if not valid:
            rec['reason'] = rec['reason'] or ('observation_rejected' if est['status'] == 'rejected_outlier' else 'no_valid_observation')
            return rec
        meas = np.asarray(pt['xyz'], float)
        rec['position_m'] = [float(v) for v in est['xyz']]
        if est['status'] == 'init':
            rec['reason'] = rec['reason'] or 'velocity_unavailable_first_observation'
            rec['displacement'] = {'available': False, 'reason': 'first_observation'}
        else:
            vel = np.asarray(est['vel'], float)
            rec['velocity_mps'] = [float(v) for v in vel]
            rec['speed_mps'] = float(np.linalg.norm(vel))
            rec['velocity_sigma_mps'] = [float(math.sqrt(max(v, 0.0))) for v in np.diag(est['P'])[3:]]
            if prev is None:
                rec['displacement'] = {'available': False, 'reason': 'no_previous_valid_observation'}
            else:
                dt = tau - prev['tau']
                if dt > self.tracker.params['max_coast_s']:
                    rec['displacement'] = {'available': False, 'reason': 'dt_exceeds_coast_limit', 'dt_s': float(dt)}
                else:
                    d = meas - prev['xyz']
                    rec['displacement'] = {'available': True, 'from_tau': float(prev['tau']), 'dt_s': float(dt), 'delta_m': [float(v) for v in d],
                                           'distance_m': float(np.linalg.norm(d)), 'basis': 'raw observations (not filtered)'}
            pred = self.tracker.predict(key, tau + self.horizon)
            if pred is not None:
                k = self.params['predict_sigma_k']
                sig0, sig1 = (np.sqrt(np.maximum(np.diag(m)[:3], 0.0)) for m in (est['P'], pred['P']))
                lo = np.minimum(est['xyz'] - k * sig0, pred['xyz'] - k * sig1)
                hi = np.maximum(est['xyz'] + k * sig0, pred['xyz'] + k * sig1)
                rec['prediction'] = {'basis': 'estimated', 'method': 'constant-velocity Kalman extrapolation', 'horizon_s': self.horizon, 'to_tau': float(tau + self.horizon),
                                     'xyz_end_m': [float(v) for v in pred['xyz']], 'sigma_now_m': [float(v) for v in sig0], 'sigma_end_m': [float(v) for v in sig1], 'k_sigma': float(k),
                                     'range_min_m': [float(v) for v in lo], 'range_max_m': [float(v) for v in hi],
                                     'range_meaning': 'axis-aligned box around the straight path from now to to_tau, widened by k_sigma x position sigma at both ends'}
        self._last[key] = {'tau': tau, 'xyz': meas}
        return rec


class FrameTracker:
    """Stateful per-frame core of track_and_score (AIO-308): association, 3-D observation, global id, Kalman filter and scoring of ONE frame per call.
    The batch function below and the realtime monitor (tools/stage20_realtime.py) both run exactly this code. keep=False (realtime) does not
    accumulate the validation rows / associated pairs, so memory stays bounded."""

    def __init__(self, cams, cfg, score_fn, planes=None, keep=True):
        self.cams, self.score_fn, self.planes, self.keep = cams, score_fn, planes, keep
        self.tracker = PointTracker3D({k: cfg['filter'][k] for k in ('accel_noise_std_mps2', 'initial_velocity_std_mps', 'gate_probability', 'max_coast_s')})
        self.ocfg, self.acfg = cfg['observation'], cfg['association']
        self.prior = self.ocfg['torso_prior']
        self.horizon = cfg['filter'].get('prediction_horizon_s')
        self.motion = MotionRecorder(self.tracker, self.horizon or 0.5, cfg.get('motion'))
        self.last_motion = []     # AIO-356: person-motion records of the newest step() call
        self.last_seen = {}
        self.identity = GlobalIdentity(cfg.get('identity'))
        # AIO-331: the head-hip length of a person measured at its two-view moments replaces the assumed one in its single-view frames.
        # person_scale: absent = defaults, false = off (every single-view depth keeps the assumed length, as before AIO-331).
        ps = self.ocfg.get('person_scale')
        self.scale = None if ps is False else PersonScale(ps)
        self.local_gid = {}      # (camera, camera-local pid) -> (global id, tau): only says WHICH person's measured length to use, never an identity
        self.validation, self.pairs0, self.assoc_count = [], [], 0
        self.counts = collections.Counter()

    def sig(self, conf):
        return self.ocfg['sigma_px'] / max(conf, self.ocfg['quality_floor'])

    def pix(self, cam, d, names):
        return [{'camera': self.cams[cam], 'point': n, 'pixel': d['hh'][n][0], 'sigma_px': self.sig(d['hh'][n][1])} for n in names if d['hh'][n] is not None]

    def prior_for(self, members, tau):
        """(prior, 'measured' | 'assumed', global id whose length is used | None) for one person group: the newest global id its camera-local
        tracklets carried, when that id has a measured head-hip length and is not older than the identity retention (a forgotten id is a new person)."""
        if self.scale is None:
            return self.prior, 'assumed', None
        keep_s = self.identity.params['retention_s']
        hints = sorted((h for h in (self.local_gid.get((c, d['pid'])) for c, d in members) if h is not None and tau - h[1] <= keep_s), key=lambda h: -h[1])
        for gid, _ in hints:
            prior, kind = self.scale.prior(gid, self.prior)
            if kind == 'measured':
                return prior, kind, gid
        return self.prior, 'assumed', None

    def measure_scale(self, g):
        """Head-hip distance from the pixels of both cameras alone (closest point of the two rays, no prior), or None."""
        pts = []
        for n in POINTS:
            a, b = g['left']['hh'][n], g['right']['hh'][n]
            if a is None or b is None:
                return None
            gap, mid, s, u = ray_gap(*self.cams['left'].ray(a[0]), *self.cams['right'].ray(b[0]))
            if mid is None or s <= 0 or u <= 0 or gap > self.acfg['max_ray_gap_m']:
                return None
            pts.append(mid)
        return float(np.linalg.norm(pts[1] - pts[0]))

    def _solve(self, po, prior, kind, scale_id):
        try:
            sol = solve_body_points(po, prior=prior, calibration_sigma_m=self.ocfg['calibration_sigma_m'], max_sigma_m=self.ocfg['max_sigma_m'],
                                    max_reproj_px=self.ocfg['max_reproj_px'])
        except GeometryError as e:
            _fail(f'geometry: {e}')
        for pt in sol['points'].values():      # a point seen by one camera has its depth from the head-hip length: say which length
            if pt['n_views'] < 2:
                pt['scale'], pt['scale_id'], pt['scale_length_m'] = kind, scale_id, prior['vertical_offset_m']
        return sol

    def step(self, fr):
        """fr = {'tau', 'left': sample|None, 'right': sample|None}; tau must not decrease between calls. Returns the observation rows of this frame."""
        obs_rows = []
        self.last_motion = []
        dl = fr['left']['dets'] if fr['left'] else []
        dr = fr['right']['dets'] if fr['right'] else []
        pairs = associate_ex(self.cams, dl, dr, self.acfg, lambda p: self.identity.near_xy(fr['tau'], p)) if dl and dr else []
        self.assoc_count += len(pairs)
        if self.keep:
            self.pairs0 += [(fr['tau'], dl[i], dr[j]) for i, j, _, _, _ in pairs]
        groups = []
        for i, j, g, n, b in pairs:
            le, ri_ = dl[i], dr[j]
            if self.acfg.get('head_common_keypoints', True):      # AIO-370: the same head keypoints in both phones (false = as before)
                le, ri_, nc = pair_head(le, ri_)
                if nc == 0:
                    self.counts['head_pair_no_common_keypoint'] += 1
                elif le is not dl[i]:
                    self.counts['head_pair_common_keypoints'] += 1
            groups.append({'left': le, 'right': ri_, 'gap_m': g, 'n_mid': n, 'basis': b})
        groups += [{'left': None, 'right': d} for j, d in enumerate(dr) if j not in {p[1] for p in pairs}]
        groups += [{'left': d, 'right': None} for i, d in enumerate(dl) if i not in {p[0] for p in pairs}]
        solved = []
        for g in groups:
            members = [(c, g[c]) for c in CAMERAS if g[c] is not None]
            po = [o for c, d in members for o in self.pix(c, d, POINTS)]
            prior, kind, scale_id = self.prior_for(members, fr['tau'])
            sol = self._solve(po, prior, kind, scale_id)
            solved.append((g, members, sol, po, kind, scale_id))
        # global id from the base_link position (hip, else head); camera-local pids are never the key
        refs = []
        for g, members, sol, _, _, _ in solved:
            pt = sol['points'].get('hip') or sol['points'].get('head')
            refs.append({'xyz': None if pt is None else pt['xyz'], 'sigma_m': None if pt is None else pt['sigma_max_m']})
        gids = self.identity.assign(fr['tau'], refs)
        if self.scale is not None:
            self.scale.keep_only(self.identity._tracks)
            keep_s = self.identity.params['retention_s']
            for k in [k for k, (_, t) in self.local_gid.items() if fr['tau'] - t > keep_s]:
                del self.local_gid[k]
        for (g, members, sol, po, kind, scale_id), key_person in zip(solved, gids):
            if kind == 'measured' and key_person is not None and key_person != scale_id:
                # AIO-334: the length came from a camera-local pid hint (another person had it within the retention), but the global id of this very
                # frame is a different person: the hint is wrong evidence. Never inherit the other person's length: solve again with this id's own.
                self.counts['scale_hint_rejected_id_mismatch'] += 1
                prior, kind = self.scale.prior(key_person, self.prior)
                sol = self._solve(po, prior, kind, key_person if kind == 'measured' else None)
            local_pids = {c: d['pid'] for c, d in members}
            if key_person is not None and self.scale is not None:
                for c, d in members:
                    self.local_gid[(c, d['pid'])] = (key_person, fr['tau'])
            if key_person is None:   # no reliable 3-D position: no global id, no tracker update (never matched by guess)
                for n in POINTS:
                    obs_rows.append({'tau': fr['tau'], 'person': None, 'global_id': None, 'local_pids': local_pids, 'point': n, 'members': {c: d for c, d in members}, 'group': g,
                                     'obs': None, 'obs_reject': sol['rejected'].get(n) or 'no_reliable_3d_for_global_id',
                                     'est': PointTracker3D._est('no_track', fr['tau'], None, reason='no_global_id'), 'max_reproj_px': sol['max_reproj_px'],
                                     'prior_residual_m': sol['prior_residual_m']})
                continue
            if g['left'] is not None and g['right'] is not None and 'hip' in sol['points'] and sol['points']['hip']['n_views'] >= 2:
                # what the Right camera alone would have said, with the length known BEFORE this frame (this frame's own sample is added below)
                vprior, vkind = (self.prior, 'assumed') if self.scale is None else self.scale.prior(key_person, self.prior)
                single = solve_body_points(self.pix('right', g['right'], POINTS), prior=vprior, calibration_sigma_m=self.ocfg['calibration_sigma_m'], max_sigma_m=self.ocfg['max_sigma_m']) \
                    if self.keep else {'points': {}}
                if self.scale is not None:
                    self.scale.add(key_person, self.measure_scale(g))
                if self.keep and 'hip' in single['points']:
                    e = single['points']['hip']['xyz'] - sol['points']['hip']['xyz']
                    o, dray = self.cams['right'].ray(g['right']['hh']['hip'][0])
                    self.validation.append({'tau': fr['tau'], 'right_pid': g['right']['pid'], 'left_pid': g['left']['pid'], 'ray_gap_m': g['gap_m'],
                                       'two_view_hip_base_m': sol['points']['hip']['xyz'].tolist(), 'single_view_hip_base_m': single['points']['hip']['xyz'].tolist(),
                                       'error_m': float(np.linalg.norm(e)), 'error_along_right_ray_m': float(e @ dray),
                                       'range_from_right_m': float(np.linalg.norm(sol['points']['hip']['xyz'] - o)),
                                       'single_view_sigma_max_m': single['points']['hip']['sigma_max_m'], 'single_view_scale': vkind,
                                       'single_view_length_m': vprior['vertical_offset_m'],
                                       'normalised_error_along_right_ray': abs(float(e @ dray)) / single['points']['hip']['sigma_max_m']})
            for n in POINTS:
                key = (key_person, n)
                pt = sol['points'].get(n)
                last = self.last_seen.get(key)
                if last is not None and fr['tau'] <= last:
                    continue   # same key twice at one time (two groups resolved to one id): keep the first
                self.last_seen[key] = fr['tau']
                est = self.tracker.update(key, fr['tau'], None if pt is None else pt['xyz'], None if pt is None else pt['cov'])
                row = {'tau': fr['tau'], 'person': key_person, 'global_id': key_person, 'local_pids': local_pids, 'point': n, 'members': {c: d for c, d in members}, 'group': g,
                       'obs': pt, 'obs_reject': sol['rejected'].get(n), 'est': est, 'max_reproj_px': sol['max_reproj_px'], 'prior_residual_m': sol['prior_residual_m']}
                if est['xyz'] is not None and est['status'] in ('init', 'updated'):
                    speed = None if est['status'] == 'init' else float(np.linalg.norm(est['vel']))
                    row['speed'] = speed
                    row['score'], row['score_reason'] = self.score_fn(est['xyz'], speed, fr['tau'])
                    ks = self.ocfg['conservative_sigmas']
                    worst = None
                    for kk in ks:
                        sc, _ = self.score_fn(est['xyz'] + kk * pt['sigma_max_m'] * pt['sigma_axis'], speed, fr['tau'])
                        if sc is not None and (worst is None or sc['distance_m'] < worst['distance_m']):
                            worst = sc
                    row['score_conservative'] = worst
                    if self.horizon:
                        pred = self.tracker.predict(key, fr['tau'] + self.horizon)
                        row['score_predicted'], _ = self.score_fn(pred['xyz'], speed, fr['tau'] + self.horizon)
                    row['height_above_floor_m'] = height_above_floor(self.planes, est['xyz'])
                obs_rows.append(row)
                self.last_motion.append(self.motion.record(row))
        return obs_rows


def track_and_score(frames, cams, cfg, score_fn, planes=None):
    """Shared by the file workflow and the live workflow (tools/stage20_live.py). frames: [{'tau', 'left': sample|None, 'right': sample|None}]
    in time order, every detection carrying 'pid', 'hh' and 'mid'. score_fn(xyz, speed, tau) -> (score dict with 'distance_m' and 'buffers', reason).
    Returns (rows, two-view validation rows, association count, associated pairs)."""
    ft = FrameTracker(cams, cfg, score_fn, planes)
    obs_rows = []
    for fr in frames:
        obs_rows += ft.step(fr)
    return obs_rows, ft.validation, ft.assoc_count, ft.pairs0


def evaluate(cfg, out, src=None):
    src = src or out
    c18_path = rel(cfg['stage18_config'])
    if sha(c18_path) != cfg['stage18_config_sha256']:
        _fail('stage18 config SHA mismatch')
    c18 = ri.load_config(c18_path)
    raw, res18 = ri.load_inputs(c18)
    R19 = _load_module('stage19_risk_reevaluation', ROOT / 'pipeline' / 'stage19_risk_reevaluation.py')
    c19_path = rel(cfg['stage19_config'])
    if sha(c19_path) != cfg['stage19_config_sha256']:
        _fail('stage19 config SHA mismatch')
    try:
        ext = R19.load_extrinsics(R19.load_config(c19_path))
    except R19.ReevalError as e:
        _fail(f'extrinsics rejected: {e}')
    cams = build_cameras(cfg, ext, file_infos(cfg))
    if not (src / 'sync.json').is_file():
        _fail(f'sync.json missing in {src}')
    sync = json.loads((src / 'sync.json').read_text(encoding='utf-8'))
    if sync.get('status') != 'measured' or sync['video_sha256'] != {c: cfg['cameras'][c]['video_sha256'] for c in CAMERAS}:
        _fail('sync.json is not a measured offset for these videos')
    offset = sync['offset_s']
    rg, ocfg, acfg = c18['real_guard'], cfg['observation'], cfg['association']
    planes = floor_planes_in_base(cfg)
    zone = ri.build_zone(c18)
    za = ZoneArrays(zone)
    guard = ri.real_guard(c18, raw, res18)

    # ---- merged detections per camera, camera-local ids, common time tau
    merged, merge_stats, coverage = {}, {}, {}
    for c in CAMERAS:
        extra = []
        for f in sorted(src.glob(f'detections_{c}_*.json')):
            doc = json.loads(f.read_text(encoding='utf-8'))
            if doc['video_sha256'] != cfg['cameras'][c]['video_sha256'] or doc['model_sha256'] != cfg['detection']['model']['sha256']:
                _fail(f'{f.name}: video / model SHA does not match the config')
            extra += doc['samples']
        extra.sort(key=lambda s: s['t'])
        if any(b['t'] <= a['t'] for a, b in zip(extra, extra[1:])):
            _fail(f'{c}: synchronised-pass samples overlap between chunk files')
        merged[c], merge_stats[c] = merge_samples(raw, extra, c)
        assign_ids(merged[c], c, cfg['detection']['pairing'])
        for s in merged[c]:
            s['tau'] = s['t'] - (offset if c == 'right' else 0.0)
            for d in s['dets']:
                if len(d['keypoints']) != 17:
                    _fail(f'{c}: expected 17 keypoints')
                d['hh'] = head_hip(d['keypoints'], rg)
                d['mid'] = midpoints(d['keypoints'], acfg['min_keypoint_confidence'])
        coverage[c] = {'samples': len(merged[c]), 'from_saved_aio279': sum(s['source'] == 'saved_aio279' for s in merged[c]),
                       'from_sync_pass': sum(s['source'] == 'sync_pass' for s in merged[c]), 'detections': sum(len(s['dets']) for s in merged[c]),
                       't_first_s': merged[c][0]['t'] if merged[c] else None, 't_last_s': merged[c][-1]['t'] if merged[c] else None}

    # ---- pair the two cameras in common time
    ltimes = np.array([s['tau'] for s in merged['left']])
    frames, pair_dt = [], []
    used_left = set()
    for sr in merged['right']:
        k = int(np.argmin(np.abs(ltimes - sr['tau']))) if ltimes.size else -1
        sl = merged['left'][k] if k >= 0 and abs(ltimes[k] - sr['tau']) <= cfg['sync']['pair_tolerance_s'] and k not in used_left else None
        if sl is not None:
            used_left.add(k)
            pair_dt.append(sl['tau'] - sr['tau'])
        frames.append({'tau': sr['tau'], 'left': sl, 'right': sr})
    frames += [{'tau': s['tau'], 'left': s, 'right': None} for k, s in enumerate(merged['left']) if k not in used_left]
    frames.sort(key=lambda f: f['tau'])

    # ---- per frame: association, 3-D observation, Kalman, risk
    tol = c18['zone']['time_match_tol_s']
    obs_rows, validation, assoc_count, pairs0 = track_and_score(
        frames, cams, cfg, lambda xyz, speed, tau: score(za, xyz, speed, c18, cfg['trajectory_time'], tau, tol), planes)
    vis = visual_sync_check(cams, merged, pairs0, cfg['detection']['interval_s'], cfg['sync']['visual_check_shifts'], cfg['sync']['visual_check_min_move_px'])
    return {'visual_sync': vis, 'c18': c18, 'guard': guard, 'ext': ext, 'cams': cams, 'sync': sync, 'planes': planes, 'zone': zone, 'za': za, 'merged': merged, 'merge_stats': merge_stats,
            'coverage': coverage, 'frames': frames, 'pair_dt': pair_dt, 'rows': obs_rows, 'validation': validation, 'assoc_count': assoc_count}


def candidate_records(ev):
    """One record per saved AIO-279 detection x {head, hip} (the 1096 candidates), in the stage 19 order."""
    index = {}
    for r in ev['rows']:
        for c, d in r['members'].items():
            if 'saved_tid' in d:
                index[(c, id(d), r['point'])] = r
    by_det = {}
    for c in CAMERAS:
        for s in ev['merged'][c]:
            if s['source'] == 'saved_aio279':
                for d in s['dets']:
                    by_det[(c, s['sample'], d['saved_tid'])] = (s, d)
    out = []
    for g in ev['guard']['records']:
        s, d = by_det[(g['camera'], g['sample'], g['tid'])]
        for pt in POINTS:
            o = g[pt]
            hh = d['hh'][pt]
            if (hh is None) != (o['status'] == 'missing') or (hh is not None and max(abs(hh[0][0] - o['pixel'][0]), abs(hh[0][1] - o['pixel'][1])) > 1e-9):
                _fail('head/hip rule differs from stage 18 real_guard')
            rec = {'camera': g['camera'], 'point': pt, 'source_time_s': g['source_time_s'], 'common_time_s': s['tau'], 'sample': g['sample'], 'frame_index': g['frame_index'],
                   'tid': g['tid'], 'person': d['pid'], 'bbox_confidence': g['bbox_confidence'], 'keypoint_status': o['status'], 'pixel': o['pixel'], 'confidence': o['confidence'],
                   'keypoint_reasons': list(o['reasons']), 'status': 'not_evaluated', 'method': None, 'n_views': None, 'xyz_base_observed_m': None, 'xyz_base_m': None,
                   'velocity_mps': None, 'sigma_max_m': None, 'height_above_floor_m': None, 'filter_status': None, 'distance_m': None, 'nearest_link': None,
                   'distance_conservative_m': None, 'risk': {}, 'risk_conservative': {}, 'alert': {}, 'alert_conservative': {}, 'reasons': [], 'assumptions': []}
            r = index.get((g['camera'], id(d), pt))
            if o['status'] == 'missing':
                rec['reasons'] += list(o['reasons']) + ['keypoint_missing']
            elif o['confidence'] < ev['c18']['risk']['min_confidence']:
                rec['reasons'].append('low_confidence')
            elif r is None:
                rec['reasons'].append('not_processed')
            elif r['obs'] is None:
                rec['reasons'].append(r['obs_reject'] or 'no_3d_observation')
                if r['members'].keys() == {g['camera']}:
                    rec['reasons'].append('no_associated_detection_in_other_camera')
                rec['filter_status'] = r['est']['status']
            elif r['est']['status'] not in ('init', 'updated'):
                rec['reasons'].append(f"filter_{r['est']['status']}")
                rec['filter_status'], rec['method'], rec['xyz_base_observed_m'] = r['est']['status'], r['obs']['method'], r['obs']['xyz'].tolist()
            elif r.get('score') is None:
                rec['reasons'].append(r.get('score_reason') or 'not_scored')
            else:
                sc, cs = r['score'], r['score_conservative']
                rec.update(status='evaluated', method=r['obs']['method'], n_views=r['obs']['n_views'], xyz_base_observed_m=r['obs']['xyz'].tolist(),
                           xyz_base_m=r['est']['xyz'].tolist(), velocity_mps=r['est']['vel'].tolist(), sigma_max_m=r['obs']['sigma_max_m'],
                           height_above_floor_m=r['height_above_floor_m'], filter_status=r['est']['status'], distance_m=sc['distance_m'],
                           nearest_link=sc['nearest_link'], distance_max_over_trajectory_samples_m=sc['distance_max_over_trajectory_samples_m'],
                           distance_conservative_m=cs['distance_m'], speed_mps=r['speed'],
                           distance_predicted_m=(r.get('score_predicted') or {}).get('distance_m'),
                           alert_predicted={b: v['alert'] for b, v in (r.get('score_predicted') or {}).get('buffers', {}).items()},
                           risk={b: v['risk'] for b, v in sc['buffers'].items()}, alert={b: v['alert'] for b, v in sc['buffers'].items()},
                           risk_conservative={b: v['risk'] for b, v in cs['buffers'].items()}, alert_conservative={b: v['alert'] for b, v in cs['buffers'].items()})
                rec['assumptions'] = ['T_base_phone_unverified_5cm', 'arm_pose_from_2_point_reconstructed_trajectory_not_measured_during_video',
                                      'trajectory_time_unaligned_worst_case_over_samples']
                if r['obs']['method'] == 'single_view_torso_prior':
                    rec['assumptions'].append('single_view_depth_from_upright_torso_prior')
                if r['speed'] is None:
                    rec['reasons'].append('speed_unavailable_conservative_1.0')
            out.append(rec)
    return out


def summarize(cands, buffers):
    rows = []
    for c in CAMERAS:
        for pt in POINTS:
            sel = [x for x in cands if x['camera'] == c and x['point'] == pt]
            ev = [x for x in sel if x['status'] == 'evaluated']
            reasons = {}
            for x in sel:
                if x['status'] != 'evaluated':
                    for k in {r.split(':')[0] for r in x['reasons']}:
                        reasons[k] = reasons.get(k, 0) + 1
            for b in buffers:
                rows.append({'camera': c, 'point': pt, 'buffer_m': b, 'candidates': len(sel), 'evaluated': len(ev),
                             'evaluated_two_view': sum(x['method'] == 'two_view' for x in ev),
                             'evaluated_single_view_torso_prior': sum(x['method'] == 'single_view_torso_prior' for x in ev),
                             'not_evaluated': len(sel) - len(ev), 'alerts': sum(bool(x['alert'].get(str(b))) for x in ev),
                             'alerts_conservative': sum(bool(x['alert_conservative'].get(str(b))) for x in ev),
                             'inside_buffer': sum(x['distance_m'] <= b for x in ev), 'inside_buffer_conservative': sum(x['distance_conservative_m'] <= b for x in ev),
                             'min_distance_m': min((x['distance_m'] for x in ev), default=None),
                             'median_distance_m': float(np.median([x['distance_m'] for x in ev])) if ev else None,
                             'max_risk': max((x['risk'][str(b)] for x in ev), default=None),
                             'not_evaluated_reasons_json': json.dumps(dict(sorted(reasons.items())), ensure_ascii=False)})
    return rows


def stats(v):
    v = np.asarray(v, float)
    if v.size == 0:
        return {'n': 0}
    return {'n': int(v.size), 'median': float(np.median(v)), 'p90': float(np.percentile(v, 90)), 'max': float(v.max()), 'min': float(v.min()), 'mean': float(v.mean())}


def track_rows(ev):
    out = []
    for r in ev['rows']:
        e, o, sc, cs = r['est'], r['obs'], r.get('score'), r.get('score_conservative')
        b = (sc or {}).get('buffers', {})
        out.append({'common_time_s': round(r['tau'], 4), 'person': r['person'] or '', 'global_id': r['global_id'] or '', 'local_pid_left': r['local_pids'].get('left', ''), 'local_pid_right': r['local_pids'].get('right', ''),
                    'point': r['point'], 'cameras': '+'.join(sorted(r['members'])),
                    'method': o['method'] if o else '', 'n_views': o['n_views'] if o else '', 'obs_reject': r['obs_reject'] or '', 'filter_status': e['status'],
                    **{f'obs_{a}': (round(float(o['xyz'][i]), 4) if o else '') for i, a in enumerate('xyz')},
                    **{f'filt_{a}': (round(float(e['xyz'][i]), 4) if e['xyz'] is not None else '') for i, a in enumerate('xyz')},
                    **{f'vel_{a}': (round(float(e['vel'][i]), 4) if e['vel'] is not None else '') for i, a in enumerate('xyz')},
                    'sigma_max_m': round(o['sigma_max_m'], 4) if o else '', 'mahalanobis_d2': round(e['mahalanobis_d2'], 3) if e['mahalanobis_d2'] is not None else '',
                    'height_above_floor_m': round(r['height_above_floor_m'], 3) if r.get('height_above_floor_m') is not None else '',
                    'distance_m': round(sc['distance_m'], 4) if sc else '', 'nearest_link': sc['nearest_link'] if sc else '',
                    'distance_conservative_m': round(cs['distance_m'], 4) if cs else '',
                    'distance_predicted_m': round(r['score_predicted']['distance_m'], 4) if r.get('score_predicted') else '',
                    'innovation_m': round(float(np.linalg.norm(e['innovation'])), 4) if e['innovation'] is not None else '',
                    **{f'risk_{k}': round(v['risk'], 4) for k, v in b.items()}, **{f'alert_{k}': int(v['alert']) for k, v in b.items()},
                    **{f'alert_conservative_{k}': int(v['alert']) for k, v in ((cs or {}).get('buffers', {})).items()}})
    return out


# =============================================================== figures
def draw_figures(ev, out, cfg):
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import stage18_danger_zone as dz
    rows = [r for r in ev['rows'] if r.get('score')]
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.5))
    for ax, pt in zip(axs, ('hip', 'head')):
        for link, obb in ev['zone'].samples[0]['obb'].items():
            c = np.array(dz.obb_corners(obb))[:, :2]
            hull = cv2.convexHull(c.astype(np.float32)).reshape(-1, 2)
            ax.fill(hull[:, 0], hull[:, 1], color='0.3', alpha=0.5, lw=0)
        for c in CAMERAS:
            p = ev['cams'][c].centre
            ax.plot(p[0], p[1], 'k^', ms=9)
            ax.annotate(f'{c} phone', (p[0], p[1]), textcoords='offset points', xytext=(5, 5))
        persons = sorted({r['person'] for r in rows if r['point'] == pt and r['person'] is not None}, key=lambda k: -sum(1 for r in rows if r['person'] == k and r['point'] == pt))
        cmap = plt.get_cmap('tab10')
        for i, per in enumerate(persons[:10]):
            sel = [r for r in rows if r['person'] == per and r['point'] == pt]
            xy = np.array([r['est']['xyz'][:2] for r in sel])
            tv = np.array([r['obs']['method'] == 'two_view' for r in sel])
            ax.plot(xy[~tv, 0], xy[~tv, 1], '.', ms=2, color=cmap(i), alpha=0.5, label=f'{per} ({len(sel)})')
            if tv.any():
                ax.plot(xy[tv, 0], xy[tv, 1], 'x', ms=6, color=cmap(i))
        ax.plot(0, 0, 'r+', ms=14)
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        ax.set_xlabel('base_link x (m)')
        ax.set_ylabel('base_link y (m)')
        ax.set_title(f'{pt}: filtered positions (dots: single view + torso prior = assumed scale; x: two-view)', fontsize=9)
        ax.legend(fontsize=7, loc='upper right', title='camera-local id (points)')
    fig.suptitle('AIO-289 base_link top view; grey = TM20S link OBBs at trajectory sample 0 (pose NOT measured during the video); provisional, not safety rated', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / 'topdown_xy.png', dpi=110)
    plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    bufs = ev['c18']['zone']['buffers_m']
    for ax, pt in zip(axs, ('hip', 'head')):
        sel = [r for r in rows if r['point'] == pt]
        t = np.array([r['tau'] for r in sel])
        tv = np.array([r['obs']['method'] == 'two_view' for r in sel])
        d = np.array([r['score']['distance_m'] for r in sel])
        dc = np.array([r['score_conservative']['distance_m'] for r in sel])
        ax.plot(t, dc, '.', ms=1.5, color='tab:orange', label='conservative (worst of +-2 sigma along the uncertain axis)')
        ax.plot(t[~tv], d[~tv], '.', ms=1.5, color='tab:blue', label='single view + torso prior (assumed scale)')
        ax.plot(t[tv], d[tv], 'x', ms=5, color='tab:green', label='two-view')
        for b in bufs:
            ax.axhline(b, color='r', lw=0.8, ls='--')
        ax.set_ylabel(f'{pt}: distance to nearest link OBB (m)')
        ax.set_ylim(0, 4)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc='upper right')
    axs[1].set_xlabel('common time = Left media time (s)')
    fig.suptitle('AIO-289 distance of every evaluated person point to the TM20S danger zone (minimum over all trajectory samples); red dashed = 0.10 / 0.20 m buffers', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'timeline_distance.png', dpi=110)
    plt.close(fig)

    # overlays: robot OBBs + base axes + filtered points re-projected into the real frames
    made = []
    for tsel in cfg.get('figures', {}).get('overlay_times_s', []):
        for c in CAMERAS:
            smp = min(ev['merged'][c], key=lambda s: abs(s['tau'] - tsel), default=None)
            if smp is None or abs(smp['tau'] - tsel) > 0.11:
                continue
            cap = cv2.VideoCapture(str(rel(cfg['cameras'][c]['video'])))
            cap.set(cv2.CAP_PROP_POS_FRAMES, smp['frame_index'])
            ok, img = cap.read()
            cap.release()
            if not ok:
                continue
            cam = ev['cams'][c]
            for link, obb in ev['zone'].samples[0]['obb'].items():
                uvz = [cam.project(p) for p in dz.obb_corners(obb)]
                if all(z > 0.1 for _, z in uvz):
                    hull = cv2.convexHull(np.array([uv for uv, _ in uvz], np.float32)).astype(np.int32)
                    cv2.polylines(img, [hull], True, (255, 0, 255), 2)
            o = cam.project([0, 0, 0])[0]
            for axv, col in (((0.3, 0, 0), (0, 0, 255)), ((0, 0.3, 0), (0, 255, 0)), ((0, 0, 0.3), (255, 0, 0))):
                e = cam.project(axv)[0]
                if np.all(np.isfinite(o)) and np.all(np.isfinite(e)):
                    cv2.line(img, tuple(int(v) for v in o), tuple(int(v) for v in e), col, 3)
            for r in ev['rows']:
                if abs(r['tau'] - smp['tau']) > cfg['sync']['pair_tolerance_s'] or r['est']['xyz'] is None or r['est']['status'] not in ('init', 'updated'):
                    continue
                uv, z = cam.project(r['est']['xyz'])
                if z > 0 and np.all(np.isfinite(uv)):
                    col = (0, 255, 0) if r['obs']['method'] == 'two_view' else (255, 200, 0)
                    cv2.circle(img, (int(uv[0]), int(uv[1])), 9, col, 2)
                    lab = f"{r['person']} {r['point']} [{'/'.join(f'{c[0]}:{v}' for c, v in r['local_pids'].items())}]" + (f" d={r['score']['distance_m']:.2f}m" if r.get('score') else '')
                    cv2.putText(img, lab, (int(uv[0]) + 10, int(uv[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                    cv2.putText(img, lab, (int(uv[0]) + 10, int(uv[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            for d in smp['dets']:
                for n in POINTS:
                    if d['hh'][n] is not None:
                        cv2.drawMarker(img, (int(d['hh'][n][0][0]), int(d['hh'][n][0][1])), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
            cv2.putText(img, f'{c} t={smp["t"]:.2f}s  magenta: TM20S OBB (trajectory sample 0, NOT measured pose)  red +: detected pixel  circle: filtered 3-D re-projected',
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            name = f'overlay_{c}_{int(round(tsel)):04d}.jpg'
            cv2.imwrite(str(out / name), cv2.resize(img, (1440, 810)), [cv2.IMWRITE_JPEG_QUALITY, 82])
            made.append(name)
    return ['topdown_xy.png', 'timeline_distance.png'] + made


# =============================================================== report
def report_md(res):
    t, s, v = res['candidate_totals'], res['sync'], res['two_view_validation']
    fl = res['full_video']
    L = ['# 階段20 追蹤同步 3D 位置（AIO-289）', '', f'> {CLAIM}', '', '## 結論',
         f"- 1096 筆頭／髖候選：可評估 **{t['evaluated']}**（雙視角 {t['evaluated_two_view']}、單機＋上身直立假設 {t['evaluated_single_view_torso_prior']}），未評估 {t['not_evaluated']}。",
         f"- 警報（risk ≥ {res['stop_threshold']}）：" + '；'.join(f"buffer {b} m：名目 {a['alerts']}、保守（±2σ 最壞）{a['alerts_conservative']}" for b, a in res['candidate_alerts'].items()) + '。',
         f"- 候選到手臂 OBB 的最近距離：名目最小 {t['min_distance_m']:.3f} m、中位 {t['median_distance_m']:.3f} m；保守最小 {t['min_distance_conservative_m']:.3f} m。",
         f"- 兩機對時：音軌互相關 offset = {s['offset_s'] * 1000:.1f} ms（Right − Left），{s['agreeing_windows']}/{s['usable_windows']} 個視窗一致（±{s['agree_tol_s'] * 1000:.0f} ms 內，範圍 {s['agreeing_spread_s'][0] * 1000:.1f}…{s['agreeing_spread_s'][1] * 1000:.1f} ms）。先前「兩機時鐘不同步」的假設不成立：這兩個檔案的媒體時間本來就對齊。",
         f"- 影片層級交叉檢查（與音軌無關）：移動中的人 {res['visual_sync_check']['moving_pairs']} 組髖點配對，把 Left 往前後挪 k×0.2 s 後兩射線最近距離中位：" + '、'.join(f"{r['left_shift_s']:+.1f}s→{r['median_ray_gap_m']:.3f}m" for r in res['visual_sync_check']['rows'] if r['median_ray_gap_m'] is not None) + f"；最小在 {res['visual_sync_check']['best_left_shift_s']:+.1f} s。" + ('此檢查有鑑別力，支持對時。' if res['visual_sync_check']['conclusive'] and abs(res['visual_sync_check']['best_left_shift_s']) < 1e-9 else '**曲線平坦、沒有鑑別力（兩機幾乎同高，水平走動留在對極平面內），影片層級的對時未能獨立確認**，目前只有音軌證據。'),
         '', '## 方法', '1. 對時：兩支影片各自音軌 → 8 kHz 單聲道 → 分窗 GCC-PHAT；共同時間 τ = Left 媒體時間 = Right 媒體時間 − offset。',
         '2. 偵測：1096 筆候選一律用 AIO-279 已存偵測（逐像素沿用 stage18 頭／髖規則）；其餘時間用同一模型在 0.2 s 共同格點補跑（同步通過）。',
         f"3. 跨機關聯：同一 τ 的 Left／Right 偵測，以髖／膝／踝中點的兩射線最近距離中位數 ≤ {res['params']['association']['max_ray_gap_m']} m 配對。",
         '4. 每幀 3D 觀測（`solve_body_points`，base_link）：某點兩機都看到 → 像素直接定位（two_view）；只有一機 → 加「頭在髖正上方 L」的先驗解深度（single_view_torso_prior，**尺度是假設**）；單機只有髖或只有頭 → 深度不可觀測，拒絕、不猜。',
         '5. Kalman（`PointTracker3D`，狀態 [x,y,z,vx,vy,vz]，等速模型）：每人每點一條，3 自由度卡方門檻、滑行上限；單機與雙機用同一個濾波器，只差觀測的共變異數。',
         '6. 風險：濾波後位置 → stage18 TM20S OBB 距離 → stage18 `risk_components`（未改）。軌跡時間未對齊，故取**全部軌跡取樣的最小距離**（對時間保守）。另沿最不確定方向 ±1σ、±2σ 取最壞距離（保守值）。',
         '', '## 逐項統計', '| camera | point | buffer m | 候選 | 可評估 | 雙視角 | 單機假設 | 未評估 | 警報 | 保守警報 | buffer 內 | 最小距離 m | 未評估原因 |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in res['summary_rows']:
        md = '' if r['min_distance_m'] is None else f"{r['min_distance_m']:.3f}"
        L.append(f"| {r['camera']} | {r['point']} | {r['buffer_m']} | {r['candidates']} | {r['evaluated']} | {r['evaluated_two_view']} | {r['evaluated_single_view_torso_prior']} | "
                 f"{r['not_evaluated']} | {r['alerts']} | {r['alerts_conservative']} | {r['inside_buffer']} | {md} | `{r['not_evaluated_reasons_json']}` |")
    L += ['', '## 尺度假設的實測檢核（雙視角 vs 單機）']
    if v['n']:
        L += [f"同一人同一時刻髖點同時有雙視角解與 Right 單機解的樣本 {v['n']} 筆：3D 差中位 {v['error_m']['median']:.3f} m、p90 {v['error_m']['p90']:.3f} m、最大 {v['error_m']['max']:.3f} m；"
              f"沿 Right 視線方向的有號差中位 {v['error_along_right_ray_m']['median']:+.3f} m（平均 {v['error_along_right_ray_m']['mean']:+.3f} m）。",
              f"沿視線絕對差中位 {v['abs_error_along_right_ray_m']['median']:.3f} m、p90 {v['abs_error_along_right_ray_m']['p90']:.3f} m；單機解自報 1σ 中位 {v['single_view_sigma_max_m']['median']:.2f} m；"
              f"誤差落在自報 ±2σ 內的比例 {v['fraction_within_2_sigma'] * 100:.0f}%（常態應約 95%）。雙視角兩射線最近距離中位 {v['ray_gap_m']['median']:.3f} m。",
              f"樣本的 Right 距離 {v['range_from_right_m']['min']:.2f}–{v['range_from_right_m']['max']:.2f} m，涉及 Right 單機 id {len(v['persons'])} 個。這只檢核到有共視的時段與位置（Left 視野邊緣、人常被手臂遮住），不能外推到全場；"
              '但它是目前唯一的實測，結論是**單機深度不足以支撐 10–20 cm buffer 的判斷**。']
    else:
        L.append('沒有任何髖點同時具備雙視角解與單機解，尺度假設**沒有實測檢核**。')
    L += ['', '## 全片同步通過（候選以外，僅供參考）',
          f"已存偵測與補跑在相同媒體時間的框完全相同：Left {fl['merge_check']['left']['identical_boxes']}/{fl['merge_check']['left']['saved_samples']}、Right {fl['merge_check']['right']['identical_boxes']}/{fl['merge_check']['right']['saved_samples']}（補跑重現了 AIO-279 的結果）。",
          f"共同時間樣本：Left {fl['coverage']['left']['samples']}、Right {fl['coverage']['right']['samples']}；配對幀 {fl['paired_frames']}（|Δτ| 最大 {fl['pair_dt_abs_max_s'] * 1000:.1f} ms）；跨機關聯 {fl['associations']} 次。",
          f"3D 觀測 {fl['observations']}（雙視角 {fl['observations_two_view']}、單機假設 {fl['observations_single_view']}），濾波更新 {fl['filter_updates']}、離群拒絕 {fl['filter_outliers']}；"
          f"NIS（3 自由度，理想平均 3）平均 {fl['nis_mean']:.2f}。",
          f"離地高度中位（stage17 地板平面換到 base_link，僅合理性參考）：髖 {fl['height_above_floor_m']['hip'].get('median', float('nan')):.2f} m、頭 {fl['height_above_floor_m']['head'].get('median', float('nan')):.2f} m。",
          f"一步預測（0.2 s）與下一筆觀測的差：雙視角中位 {fl['one_step_innovation_m']['two_view'].get('median', float('nan')):.3f} m、單機 {fl['one_step_innovation_m']['single_view_torso_prior'].get('median', float('nan')):.3f} m。"
          'NIS 遠小於 3 表示單機誤差是慢變的系統偏差（姿勢／遮擋）而非白雜訊：濾波能平滑抖動，**不能消掉尺度偏差**。',
          f"全片警報（名目／保守／{fl['prediction_horizon_s']} s 預測）：" + '；'.join(f"buffer {b} m：{a['alerts']}／{a['alerts_conservative']}／{a['alerts_predicted']}（點數 {a['points']}）" for b, a in fl['alerts'].items()) + '。',
          '最近的點：' + '；'.join(f"τ={c['common_time_s']:.1f}s {c['person']} {c['point']} {c['distance_m']:.2f} m（{c['nearest_link']}，{'雙視角' if c['method'] == 'two_view' else '單機'}）" for c in fl['closest_points'][:5]) + '。',
          '', '## 未驗證／假設（必讀）',
          f"- **尺度假設**：單機深度來自「頭代理點在髖中點正上方 {res['params']['torso_prior']['vertical_offset_m']} m（±{res['params']['torso_prior']['sigma_vertical_m']} m，水平 ±{res['params']['torso_prior']['sigma_horizontal_m']} m）」。彎腰、側坐、非成人會偏；不是量測。",
          f"- **外參**：T_base_phone 仍是 provisional（5 cm 未驗證）；每個觀測另加各向同性 {res['params']['calibration_sigma_m']} m（假設值）。本片只做了「基座原點／連桿 OBB 投影到兩機畫面落在實體基座上」的目視檢核（overlay 圖），不是精度量測。",
          '- **手臂姿態**：危險區用 2 點重建軌跡（RETURN_POSE_001，僅 joint_4 動 0.136 rad）；影片當下的關節角沒有紀錄，影片↔軌跡時間**沒有可用的對時資料**。本片用「全部軌跡取樣取最小距離」迴避對時；手臂若在影片中做別的動作，距離與警報都不成立。',
          f"- 軌跡內時間敏感度：同一點在各軌跡取樣間的距離差最大 {res['trajectory_time_sensitivity_max_m']:.3f} m（此軌跡幾乎靜止，對時誤差影響小；換成大動作軌跡就不是）。",
          '- **對時**：只驗了音軌；檔內影音對齊取自容器時間戳（±1 幀未驗）。未來雙手機串流要用同一時鐘的擷取時間戳餵同一介面。',
          '- 人員 id 是單機最近框配對，不是穩定身分；Left 幾乎只拍到腿與地板（頭 0 筆），所以雙視角只涵蓋少數髖點。',
          '- 警報數是啟發式風險分數過閾值的次數，不是碰撞判定；physical_stop 仍為 mock，未寫真機。', '']
    return '\n'.join(L)


def cmd_evaluate(cfg, a):
    src = None
    if a.inputs_dir:
        src = Path(a.inputs_dir).resolve()
        if src.parent != rel(cfg['output_root']).resolve() or not src.is_dir():
            _fail(f'--inputs-dir must be an existing run directory under {cfg["output_root"]}')
    out = run_dir(cfg, a.output_dir, create=src is not None)
    for n in ('result.json', 'candidate_records.json'):
        new_file(out, n)
    ev = evaluate(cfg, out, src)
    src = src or out
    input_files = {f.name: sha(f) for f in [src / 'sync.json', *sorted(src.glob('detections_*.json'))]}
    c18 = ev['c18']
    buffers = c18['zone']['buffers_m']
    cands = candidate_records(ev)
    rows = summarize(cands, buffers)
    evd = [x for x in cands if x['status'] == 'evaluated']
    scored = [r for r in ev['rows'] if r.get('score')]
    val = ev['validation']
    nis = [r['est']['mahalanobis_d2'] for r in ev['rows'] if r['est']['status'] == 'updated']
    result = {
        'schema': SCHEMA, 'ticket': cfg.get('ticket'), 'claim': CLAIM, 'head': ri.git('rev-parse', 'HEAD'), 'frame': 'base_link', 'unit': 'm',
        'stop_threshold': c18['risk']['stop_threshold'], 'buffers_m': buffers,
        'sync': {k: ev['sync'][k] for k in ('status', 'offset_s', 'agreeing_windows', 'usable_windows', 'agreeing_spread_s', 'agreeing_std_s')} | {'agree_tol_s': cfg['sync']['agree_tol_s']},
        'params': {'torso_prior': cfg['observation']['torso_prior'], 'calibration_sigma_m': cfg['observation']['calibration_sigma_m'], 'observation': cfg['observation'],
                   'filter': cfg['filter'], 'association': cfg['association'], 'trajectory_time': cfg['trajectory_time'], 'risk_params_unchanged_stage18': c18['risk']},
        'candidate_totals': {'candidates': len(cands), 'evaluated': len(evd), 'evaluated_two_view': sum(x['method'] == 'two_view' for x in evd),
                             'evaluated_single_view_torso_prior': sum(x['method'] == 'single_view_torso_prior' for x in evd), 'not_evaluated': len(cands) - len(evd),
                             'min_distance_m': min((x['distance_m'] for x in evd), default=math.nan), 'median_distance_m': float(np.median([x['distance_m'] for x in evd])) if evd else math.nan,
                             'min_distance_conservative_m': min((x['distance_conservative_m'] for x in evd), default=math.nan)},
        'candidate_alerts': {str(b): {'alerts': sum(bool(x['alert'].get(str(b))) for x in evd), 'alerts_conservative': sum(bool(x['alert_conservative'].get(str(b))) for x in evd)} for b in buffers},
        'summary_rows': rows,
        'visual_sync_check': ev['visual_sync'],
        'two_view_validation': {'n': len(val), 'error_m': stats([x['error_m'] for x in val]), 'error_along_right_ray_m': stats([x['error_along_right_ray_m'] for x in val]),
                                'range_from_right_m': stats([x['range_from_right_m'] for x in val]), 'ray_gap_m': stats([x['ray_gap_m'] for x in val]),
                                'abs_error_along_right_ray_m': stats([abs(x['error_along_right_ray_m']) for x in val]),
                                'single_view_sigma_max_m': stats([x['single_view_sigma_max_m'] for x in val]),
                                'normalised_error_along_right_ray': stats([x['normalised_error_along_right_ray'] for x in val]),
                                'fraction_within_2_sigma': (sum(x['normalised_error_along_right_ray'] <= 2.0 for x in val) / len(val)) if val else None,
                                'persons': sorted({x['right_pid'] for x in val}),
                                'meaning': 'hip from both cameras (pixels only) against hip from the Right camera alone with the torso prior, same person and time'},
        'trajectory_time_sensitivity_max_m': max((r['score']['distance_max_over_trajectory_samples_m'] - r['score']['distance_m'] for r in scored), default=0.0),
        'full_video': {'coverage': ev['coverage'], 'merge_check': ev['merge_stats'], 'paired_frames': len(ev['pair_dt']),
                       'pair_dt_abs_max_s': float(np.max(np.abs(ev['pair_dt']))) if ev['pair_dt'] else 0.0, 'associations': ev['assoc_count'],
                       'observations': sum(r['obs'] is not None for r in ev['rows']), 'observations_two_view': sum(r['obs'] is not None and r['obs']['method'] == 'two_view' for r in ev['rows']),
                       'observations_single_view': sum(r['obs'] is not None and r['obs']['method'] == 'single_view_torso_prior' for r in ev['rows']),
                       'rejected_observations': {k: sum(r['obs_reject'] == k for r in ev['rows']) for k in sorted({r['obs_reject'] for r in ev['rows'] if r['obs_reject']})},
                       'filter_updates': len(nis), 'filter_outliers': sum(r['est']['status'] == 'rejected_outlier' for r in ev['rows']),
                       'nis_mean': float(np.mean(nis)) if nis else math.nan,
                       'one_step_innovation_m': {m: stats([np.linalg.norm(r['est']['innovation']) for r in ev['rows'] if r['est']['status'] == 'updated' and r['obs']['method'] == m])
                                                 for m in ('two_view', 'single_view_torso_prior')},
                       'prediction_horizon_s': cfg['filter'].get('prediction_horizon_s'),
                       'height_above_floor_m': {pt: stats([r['height_above_floor_m'] for r in scored if r['point'] == pt and r.get('height_above_floor_m') is not None]) for pt in POINTS},
                       'alerts': {str(b): {'points': len(scored), 'alerts': sum(r['score']['buffers'][str(b)]['alert'] for r in scored),
                                           'alerts_predicted': sum(r['score_predicted']['buffers'][str(b)]['alert'] for r in scored if r.get('score_predicted')),
                                           'alerts_conservative': sum(r['score_conservative']['buffers'][str(b)]['alert'] for r in scored)} for b in buffers},
                       'distance_m': stats([r['score']['distance_m'] for r in scored]),
                       'closest_points': [{'common_time_s': r['tau'], 'person': r['person'], 'global_id': r['global_id'], 'local_pids': r['local_pids'], 'point': r['point'], 'method': r['obs']['method'], 'distance_m': r['score']['distance_m'],
                                           'nearest_link': r['score']['nearest_link'], 'xyz_base_m': r['est']['xyz'].tolist()}
                                          for r in sorted(scored, key=lambda r: r['score']['distance_m'])[:10]]},
        'floor_planes_base_link': ev['planes'], 'extrinsic_positions_base_m': {c: ev['cams'][c].centre.tolist() for c in CAMERAS},
        'real_stop_release': 'not_measured', 'physical_stop': 'mock',
        'inputs_sha256': {'config': cfg['_config_sha256'], 'stage18_config': cfg['stage18_config_sha256'], 'stage19_config': cfg['stage19_config_sha256'],
                          'raw_detections': c18['inputs']['real_raw_detections_sha256'], 'trajectory': c18['inputs']['goal_sha256'],
                          'videos': {c: cfg['cameras'][c]['video_sha256'] for c in CAMERAS}, 'model': cfg['detection']['model']['sha256']}}
    figs = [] if a.no_figures else draw_figures(ev, out, cfg)
    result['figures'] = figs

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(x) for k, x in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(x) for x in o]
        if isinstance(o, (float, np.floating)):
            return None if not math.isfinite(o) else float(o)
        if isinstance(o, (np.integer, np.bool_)):
            return o.item()
        return o
    wjson(out / 'result.json', clean(result), indent=2)
    wjson(out / 'candidate_records.json', clean({'schema': SCHEMA + '/candidates', 'claim': CLAIM, 'records': cands}))
    wjson(out / 'two_view_validation.json', clean({'schema': SCHEMA + '/validation', 'rows': val}))
    ri.write_csv(out / 'summary.csv', rows)
    tr = track_rows(ev)
    keys = sorted({k for r in tr for k in r}, key=lambda k: (list(tr[0]).index(k) if k in tr[0] else 999, k)) if tr else []
    with open(out / 'tracks_full.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys, restval='')
        w.writeheader()
        w.writerows(tr)
    (out / 'report.md').write_text(report_md(clean(result)), encoding='utf-8')
    files = {str(f.relative_to(out)): sha(f) for f in sorted(out.rglob('*')) if f.is_file()}
    wjson(out / 'manifest.json', {'schema': SCHEMA + '/manifest', 'outputs_sha256': files, 'inputs_sha256': result['inputs_sha256'],
                                  'sync_and_detection_inputs': {'directory': ri.relstr(src), 'sha256': input_files},
                                  'tool_sha256': {'stage20_sync_3d.py': sha(Path(__file__)), 'point_tracking_3d.py': sha(ROOT / 'pipeline/ws_perception/point_tracking_3d.py')},
                                  'head': result['head'], 'git_status_short_lines': len(ri.git('status', '--short').splitlines())}, indent=2)
    print(json.dumps(clean({'candidate_totals': result['candidate_totals'], 'candidate_alerts': result['candidate_alerts'], 'two_view_validation_n': len(val)}), indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--live-config', help='live config that holds the selected phone model of each camera (default: $STAGE20_LIVE_CONFIG or configs/stage20_live.json)')
    ap.add_argument('--output-dir', help='run directory, a direct child of config.output_root (not needed for check)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('check')
    sub.add_parser('sync')
    d = sub.add_parser('detect')
    d.add_argument('--camera', choices=CAMERAS, required=True)
    d.add_argument('--t-start', type=float, default=0.0, help='media time in s (default 0)')
    d.add_argument('--t-end', type=float, default=None, help='media time in s (default: end of the video)')
    e = sub.add_parser('evaluate')
    e.add_argument('--no-figures', action='store_true')
    e.add_argument('--inputs-dir', help='run directory that holds sync.json and detections_*.json (default: the output directory); with it the output directory must be new')
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config, a.live_config)
        return {'check': cmd_check, 'sync': cmd_sync, 'detect': cmd_detect, 'evaluate': cmd_evaluate}[a.cmd](cfg, a)
    except (StageError, ri.IntegrationError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
