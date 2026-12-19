"""Stage 20 live workflow (AIO-289): phones streaming to the ROG plus the arm joint states, everything stamped by the ROG clock.

Steps (tools/stage20.sh wraps them; one run = one directory under the stage 20 output root):
  check                      read-only: settings, a 3 s probe of each phone stream, frame size against the calibration, folders
  record   --run NAME        record the phone streams (and the arm joints over ssh when arm.ssh is set) until Ctrl-C -> session.json
  rehearse --run NAME        the same recorder, fed by the 1211 videos replayed as 15 fps streams and a simulated arm: no phone, no arm
  detect   --run NAME --camera left|right     pose detection on the recorded frames (same model / rules as the file workflow)
  evaluate --run NAME        3-D positions in base_link, Kalman filter, distance to the arm AT ITS RECORDED POSE, risk, report

Time: frames carry the ROG receive time, joint states the arm PC callback time moved onto the ROG clock (ping / pong). The capture
delay of the phones is unknown, so every point is scored against all arm poses in a window before its receive time (time.arm_window_*).
Without a joint log the danger zone falls back to the stage 18 trajectory pose and says so. Offline scoring only: nothing is sent to
the arm, nothing is downloaded or installed. calib=provisional, physical_stop=mock, not safety rated.
Exit codes: 0 done; 2 config / input / output error; 3 a recording source delivered nothing.
"""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shlex
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'pipeline'), str(ROOT / 'pipeline')]
import joint_state_recorder as jsr  # noqa: E402
import phone_intrinsics as PI  # noqa: E402
import phone_stream_recorder as psr  # noqa: E402
import stage18_danger_zone as dz  # noqa: E402
import stage18_risk_integration as ri  # noqa: E402
import stage20_board as BD  # noqa: E402
import stage20_predictive as PRED  # noqa: E402
import stage20_realtime as RT  # noqa: E402
import stage20_reuse as RU  # noqa: E402
import stage20_roundtrip as RR  # noqa: E402
import stage20_sync_3d as S  # noqa: E402
import stage20_warning as WARN  # noqa: E402
import stage20_warring_writer as WW  # noqa: E402
import stage20_arm_hold as HOLD  # noqa: E402
import stage20_floor_single as FS  # noqa: E402
import stage21_orientation as OR  # noqa: E402
import stage30_network as NW  # noqa: E402

SCHEMA = 'stage20-live/1'
CONFIG_SCHEMA = 'stage20-live-config/1'
CAMERAS = S.CAMERAS
StageError = S.StageError
CLAIM = ('離線評分、暫定：T_base_phone 未經 5 cm 實測，且假設手機自校正後沒有移動；影格時間是 ROG 的接收時刻，不是拍攝時刻（延遲未量測）；'
         '單機深度來自「上身直立」尺度假設；physical_stop=mock、非安全級。')


def _fail(msg):
    raise StageError(msg)


def rel(p):
    return ri.rel(p)


def load_config(path):
    try:
        cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        _fail(f'cannot read config {path}: {e}')
    if not isinstance(cfg, dict) or cfg.get('schema') != CONFIG_SCHEMA:
        _fail('wrong live config schema')
    for k in ('base_config', 'blob_root', 'phones', 'arm', 'time', 'detection_interval_s', 'rehearsal'):
        if k not in cfg:
            _fail(f'config.{k} required')
    t = cfg['time']
    for k in ('pair_tolerance_s', 'arm_window_before_s', 'arm_window_after_s', 'max_joint_gap_s', 'arm_resample_hz'):
        if not ri._fin(t.get(k)) or t[k] < 0:
            _fail(f'config.time.{k} must be a number >= 0')
    for c, v in cfg['phones'].get('cameras', {}).items():
        if c not in CAMERAS:
            _fail(f'config.phones.cameras: unknown camera {c!r} (use left / right)')
        if v.get('model') is not None and not (isinstance(v['model'], str) and PI.MODEL_RE.match(v['model'])):
            _fail(f'config.phones.cameras.{c}.model must be a phone model name (letters, digits, _) or null')
        try:
            OR.check(v.get('rotation_deg', 0))
        except OR.OrientationError as e:
            _fail(f'config.phones.cameras.{c}: {e}')
    cfg['_sha256'] = S.sha(path)
    cfg['_base'] = S.load_config(rel(cfg['base_config']))
    return cfg


def phone_urls(cfg):
    urls = {c: v.get('url') for c, v in cfg['phones'].get('cameras', {}).items() if v.get('url')}
    for u in urls.values():
        psr.check_url(u)
    return urls


def intrinsics_dir(cfg):
    d = cfg['phones'].get('intrinsics_dir')
    return rel(d) if d else None


def selected_model(cfg, c):
    return (cfg['phones'].get('cameras', {}).get(c) or {}).get('model')


def intrinsics_for(cfg, cameras, session=None):
    """{camera: PhoneIntrinsics} for the cameras, from the phone model selected for that camera (config) or, for an existing run, the model
    and file SHA-256 recorded in its session.json. No fallback of any kind: a camera without a usable file stops the step with the reason."""
    out, errs = {}, []
    for c in cameras:
        rec = ((session or {}).get('intrinsics') or {}).get(c) if session else None
        if session and not rec and c in session.get('cameras', {}):
            errs.append(f'{c}：這次錄製沒有記錄手機型號與內參（舊流程錄的），不能評估；請用選好型號的新流程重新錄製')
            continue
        try:
            out[c] = PI.load(rec['model'] if rec else selected_model(cfg, c), intrinsics_dir(cfg), rec['sha256'] if rec else None)
        except PI.IntrinsicsError as e:
            errs.append(f'{c}：{e}')
    if errs:
        _fail('手機內參不能使用：' + ' / '.join(errs))
    return out


def session_rotation(session, c):
    """rotation_deg recorded in a run's session.json (AIO-311); runs recorded before it exist = 0 = unchanged."""
    return OR.check((session.get('rotation_deg') or {}).get(c, 0))


def phone_url_set(cfg, c):
    return bool((cfg['phones'].get('cameras', {}).get(c) or {}).get('url'))


def out_root(cfg):
    return rel(cfg['_base']['output_root']).resolve()


def run_path(cfg, name, create=False):
    if not name or not all(ch.isalnum() or ch in '._-' for ch in name) or name[0] in '.-':
        _fail('run name: letters, digits, . _ - only')
    p = out_root(cfg) / name
    if create:
        if p.exists():
            _fail(f'run directory exists, nothing overwritten: {p}')
        p.mkdir(parents=True)
    elif not (p / 'session.json').is_file():
        _fail(f'not a live run (no session.json): {p}')
    return p


def load_session(run):
    s = json.loads((run / 'session.json').read_text(encoding='utf-8'))
    if s.get('schema') != SCHEMA + '/session' or s.get('t0_wall_ns') is None:
        _fail(f'{run.name}: no frame was recorded in this run')
    return s


# =============================================================== arm pose over time
class ArmTimeline:
    """Link OBBs of the arm at every recorded joint sample (base_link, metres). Same OBBs and distance as the stage 18 danger zone."""

    def __init__(self, t_s, joints, model, geoms):
        self.links = [g['link'] for g in geoms]
        self.H = np.array([g['obb_half_extents_m'] for g in geoms], float)
        cache, keep_t, C, A, self.joints = {}, [], [], [], []
        self.invalid = 0
        for t, q in zip(t_s, joints):
            key = tuple(round(q[n], 5) for n in sorted(q))
            if key not in cache:
                try:
                    poses = dz.forward_kinematics(model, q)
                    obb = [dz.obb_in_base(poses, g) for g in geoms]
                    cache[key] = (np.array([o['center_m'] for o in obb]), np.array([o['axes'] for o in obb]))
                except dz.DangerZoneError:
                    cache[key] = None
            if cache[key] is None:
                self.invalid += 1
                continue
            keep_t.append(t)
            C.append(cache[key][0])
            A.append(cache[key][1])
            self.joints.append(q)
        self.t = np.array(keep_t, float)
        self.C, self.A = np.array(C), np.array(A)
        self.distinct_poses = sum(v is not None for v in cache.values())

    def window(self, t_lo, t_hi, max_gap_s):
        """Index range of the samples covering [t_lo, t_hi] (one sample at or before t_lo, one at or after t_hi), or None when not covered."""
        if self.t.size == 0:
            return None
        i0 = int(np.searchsorted(self.t, t_lo, 'right')) - 1
        i1 = int(np.searchsorted(self.t, t_hi, 'left'))
        if i0 < 0 or i1 >= self.t.size:
            return None
        if i1 > i0 and float(np.diff(self.t[i0:i1 + 1]).max()) > max_gap_s:
            return None
        return i0, i1 + 1

    def query(self, p, t_lo, t_hi, max_gap_s):
        w = self.window(t_lo, t_hi, max_gap_s)
        if w is None:
            return None
        i0, i1 = w
        local = np.einsum('slki,sli->slk', self.A[i0:i1], np.asarray(p, float) - self.C[i0:i1])
        d = np.linalg.norm(np.maximum(np.abs(local) - self.H, 0.0), axis=2)
        per = d.min(axis=1)
        i = int(np.argmin(per))
        return {'distance_m': float(per[i]), 'distance_max_in_window_m': float(per.max()), 'nearest_link': self.links[int(np.argmin(d[i]))],
                'arm_time_s': float(self.t[i0 + i]), 'arm_samples': i1 - i0}

    def obbs(self, t):
        i = int(np.argmin(np.abs(self.t - t)))
        return {l: {'center_m': self.C[i, k].tolist(), 'axes': self.A[i, k].tolist(), 'half_extents_m': self.H[k].tolist()} for k, l in enumerate(self.links)}


def clock_model(clocks):
    """remote - local clock offset (ns) as a function of local wall ns, from the ping rows. Returns (function, description)."""
    if not clocks:
        return (lambda t: 0), {'method': 'none', 'note': 'no clock rows: the joint times are the receive times on this machine'}
    best = min(clocks, key=lambda c: c['rtt_ns'])
    good = [c for c in clocks if c['rtt_ns'] <= 2 * best['rtt_ns']]
    doc = {'samples': len(clocks), 'samples_used': len(good), 'rtt_min_s': best['rtt_ns'] / 1e9, 'uncertainty_s': best['rtt_ns'] / 2e9,
           'remote_minus_local_s': best['remote_minus_local_ns'] / 1e9}
    span = (good[-1]['local_wall_ns'] - good[0]['local_wall_ns']) / 1e9
    if len(good) >= 5 and span >= 10.0:
        x = np.array([(c['local_wall_ns'] - good[0]['local_wall_ns']) / 1e9 for c in good])
        y = np.array([c['remote_minus_local_ns'] - best['remote_minus_local_ns'] for c in good], float)
        b, a = np.polyfit(x, y, 1)
        t0, o0 = good[0]['local_wall_ns'], best['remote_minus_local_ns']
        doc.update({'method': 'line fitted to the pings with a round trip <= 2 x the shortest', 'drift_ppm': float(b) / 1e3,
                    'fit_residual_rms_s': float(np.sqrt(np.mean((y - (a + b * x)) ** 2))) / 1e9})
        return (lambda t: o0 + a + b * (t - t0) / 1e9), doc
    doc['method'] = 'constant offset of the ping with the shortest round trip'
    return (lambda t: best['remote_minus_local_ns']), doc


def load_arm(path, t0_ns, model, geoms, name_map=None, resample_hz=50.0):
    """Joint log -> (ArmTimeline on the session time axis, description). Joint time = arm PC callback time moved onto this machine's clock."""
    js, clocks = [], []
    with open(path, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d.get('type') == 'joint_state':
                js.append(d)
            elif d.get('type') == 'clock':
                clocks.append(d)
    offset, clock_doc = clock_model(clocks)
    want, name_map = dz.controlled_joints(model), name_map or {}
    times, joints, delays, seen_names, last_t, bad = [], [], [], set(), -math.inf, 0
    min_step = 0.0 if not resample_hz else 0.98 / resample_hz
    for d in js:
        names = [name_map.get(n, n) for n in d.get('name') or []]
        seen_names.update(names)
        pos = d.get('position') or []
        q = {n: p for n, p in zip(names, pos) if n in want}
        if len(names) != len(pos) or set(q) != set(want):
            bad += 1
            continue
        remote = d.get('remote_wall_ns')
        t_ns = d['local_wall_ns'] if not clocks or not isinstance(remote, int) else remote - offset(d['local_wall_ns'])
        delays.append((d['local_wall_ns'] - t_ns) / 1e9)
        t = (t_ns - t0_ns) / 1e9
        if t - last_t < max(min_step, 1e-9):
            continue
        last_t = t
        times.append(t)
        joints.append(q)
    if js and not times:
        _fail(f'joint log has no usable sample: the URDF needs joints {want}, the log has {sorted(seen_names)}; set arm.joint_name_map in the live config')
    arm = ArmTimeline(times, joints, model, geoms)
    doc = {'file': Path(path).name, 'joint_states': len(js), 'used_after_resample': len(times), 'rejected_wrong_joint_set': bad, 'rejected_outside_urdf_limits': arm.invalid,
           'ignored_joint_names': sorted(seen_names - set(want)), 'clock': clock_doc, 'distinct_poses': arm.distinct_poses}
    if arm.t.size > 1:
        gaps = np.diff(arm.t)
        qa = np.array([[q[n] for n in want] for q in arm.joints])
        tip = arm.C[:, -1, :]
        step = np.linalg.norm(np.diff(tip, axis=0), axis=1)
        doc.update({'t_first_s': float(arm.t[0]), 't_last_s': float(arm.t[-1]), 'rate_hz': float((arm.t.size - 1) / (arm.t[-1] - arm.t[0])),
                    'gap_max_s': float(gaps.max()), 'joint_travel_rad': {n: float(qa[:, i].max() - qa[:, i].min()) for i, n in enumerate(want)},
                    'last_link': arm.links[-1], 'last_link_centre_travel_m': float(np.linalg.norm(tip.max(axis=0) - tip.min(axis=0))),
                    'last_link_centre_step_max_m': float(step.max()), 'last_link_centre_speed_max_mps': float((step / gaps).max()),
                    'receive_minus_callback_s': S.stats(delays),
                    'receive_minus_callback_meaning': 'this machine receive time minus the callback time moved onto this clock: the ssh pipe delay; it must be small and positive'})
    return arm, doc


def live_score(arm, xyz, speed, c18, tau, tcfg):
    q = arm.query(xyz, tau - tcfg['arm_window_before_s'], tau + tcfg['arm_window_after_s'], tcfg['max_joint_gap_s'])
    if q is None:
        return None, 'arm_pose_unavailable'
    p, recs = c18['risk'], {}
    for b in c18['zone']['buffers_m']:
        inside = q['distance_m'] <= b + 1e-9
        comp = ri.risk_components(q['distance_m'], inside, speed, p)
        recs[str(b)] = {'inside': bool(inside), 'risk': comp['risk'], 'f_overlap': comp['f_overlap'], 'f_distance': comp['f_distance'], 'f_speed': comp['f_speed'],
                        'alert': bool(comp['risk'] >= p['stop_threshold'])}
    return {**q, 'buffers': recs}, None


# =============================================================== frame selection
def select_frames(times, dt, tol, master='right'):
    """times: {camera: increasing receive times (s)}. Returns [{'k', camera: frame index | None}]: on a grid of dt (every master frame when
    dt <= 0) the master frame nearest to the grid time, and the frame of the other camera nearest to THAT frame within tol."""
    cams = [c for c in CAMERAS if len(times.get(c, ()))]
    if not cams:
        return []
    master = master if master in cams else cams[0]
    tm = np.asarray(times[master], float)
    if dt > 0:
        t0 = min(times[c][0] for c in cams)
        t1 = max(times[c][-1] for c in cams)
        grid = t0 + dt * np.arange(int(math.floor((t1 - t0) / dt + 1e-9)) + 1)
    else:
        grid = tm

    def nearest(t, target, lo, limit):
        i = int(np.searchsorted(t, target))
        best = min((j for j in (i - 1, i) if lo <= j < len(t)), key=lambda j: abs(t[j] - target), default=None)
        return best if best is not None and abs(t[best] - target) <= limit else None

    out, used = [], {c: 0 for c in cams}
    for k, tg in enumerate(grid):
        row = {'k': k, **{c: None for c in CAMERAS}}
        i = nearest(tm, tg, used[master], dt / 2 if dt > 0 else 0.0)
        if i is not None:
            row[master], used[master] = i, i + 1
        for c in cams:
            if c != master:
                t = np.asarray(times[c], float)
                j = nearest(t, tm[i], used[c], tol) if i is not None else nearest(t, tg, used[c], dt / 2 if dt > 0 else tol)
                if j is not None:
                    row[c], used[c] = j, j + 1
        if any(row[c] is not None for c in cams):
            out.append(row)
    return out


def session_frames(run, session):
    """{camera: (frame rows, receive times in session seconds, blob path)}."""
    out = {}
    for c, info in session['cameras'].items():
        _, rows, _, _ = psr.read_index(run / info['index'])
        out[c] = (rows, [(r['t_wall_ns'] - session['t0_wall_ns']) / 1e9 for r in rows], rel(info['blob']))
    return out


# =============================================================== check
def probe_stream(url, seconds=3.0, timeout_s=5.0):
    resp, boundary = psr.open_stream(url, timeout_s)
    try:
        reader, times, size, stamped = psr.PartReader(resp.read1, boundary), [], None, False
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            headers, body, wall, mono = reader.next_part()
            if body.startswith(psr.SOI):
                times.append(mono)
                size = size or psr.jpeg_size(body)
                stamped = stamped or 'x-timestamp' in headers
    except (EOFError, OSError) as e:
        raise psr.StreamError(f'stream stopped during the probe: {e}')
    finally:
        resp.close()
    fps = (len(times) - 1) / ((times[-1] - times[0]) / 1e9) if len(times) > 1 else 0.0
    return {'frames': len(times), 'fps': fps, 'image_size': size, 'source_timestamp_header': stamped}


def size_rule(stream_size, cam_size):
    """Stream size must equal the calibration image_size exactly (AIO-293): no rescaling of K or of pixels. Returns (1.0, None) or (None, error)."""
    (w, h), (W, H) = stream_size, cam_size
    if (w, h) != (W, H):
        return None, f'串流尺寸 {w}x{h} 與這支手機內參的 image_size {W}x{H} 不一致：直接拒絕（不縮放）。請把 IP Webcam 解析度設成 {W}x{H}，或用該解析度重拍內參'
    return 1.0, None


def cmd_check(cfg, a):
    base = cfg['_base']
    rows = [r for r in S.preflight(base) if not r[0].endswith((' video', '（檔案流程）')) and r[0] != 'ffmpeg']
    add = lambda name, ok, detail='': rows.append((name, ok, str(detail)))  # noqa: E731
    intr = {}
    for c in CAMERAS:       # the phone model selected for each camera; the Owner camera_info files of the 1211 file workflow are NOT a fallback
        model = selected_model(cfg, c)
        try:
            intr[c] = PI.load(model, intrinsics_dir(cfg))
            add(f'{c} 手機內參', True, f'{model}：{intr[c].file}，image_size {intr[c].size[0]}x{intr[c].size[1]}，RMS {intr[c].rms:g} px（SHA-256 {intr[c].sha256[:12]}…）')
        except PI.IntrinsicsError as e:
            add(f'{c} 手機內參', False if (phone_url_set(cfg, c)) else None, e)
    try:
        urls = phone_urls(cfg)
    except psr.StreamError as e:
        urls = {}
        add('phone stream addresses', False, e)
    if not urls:
        add('phone stream addresses', False, f'none set: fill phones.cameras.<left|right>.url in {a.config} (IP Webcam: http://<phone address>:8080/video)')
    for c in CAMERAS:
        if c not in urls:
            if urls:
                add(f'{c} phone', None, 'no address set: this camera is not recorded')
            continue
        try:
            p = probe_stream(urls[c])
        except psr.StreamError as e:
            add(f'{c} phone stream', False, e)
            continue
        if not p['frames'] or not p['image_size']:
            add(f'{c} phone stream', False, 'connected but no JPEG frame arrived in 3 s')
            continue
        if c not in intr:
            add(f'{c} phone stream', False, f"{p['image_size'][0]}x{p['image_size'][1]}：沒有可用的手機內參，不能判斷尺寸是否相符")
            continue
        rot = OR.camera_rotations(cfg).get(c, 0)
        scale, err = size_rule(OR.rotated_size(p['image_size'], rot), intr[c].size)
        add(f'{c} phone stream', err is None, err or f"{p['image_size'][0]}x{p['image_size'][1]} at {p['fps']:.1f} fps (recorded at <= {cfg['phones']['max_fps']} fps)" + (f'；旋轉 {rot}°（順時針）後 {"x".join(map(str, OR.rotated_size(p["image_size"], rot)))}' if rot else '')
            + ('' if abs(scale - 1) < 1e-9 else f'; pixels are scaled x{scale:.3f} to the calibration size, same field of view ASSUMED'))
    arm = cfg['arm']
    if arm.get('ssh'):
        ok = bool(jsr.TARGET_RE.match(arm['ssh'])) and bool(jsr.TOPIC_RE.match(arm.get('topic') or ''))
        add('arm settings', ok, f"{arm['ssh']} topic {arm.get('topic')} (ssh asks for the password during record; not contacted by this check)" if ok else 'arm.ssh must be USER@HOST or a Host name from ~/.ssh/config, and arm.topic like /joint_states')
    else:
        add('arm settings', None, 'arm.ssh not set: only the phones are recorded and the danger zone uses the ASSUMED stage 18 pose')
    for name, p in (('recording folder', rel(cfg['blob_root'])),):
        probe = p
        while not probe.exists():
            probe = probe.parent
        ok = os.access(probe, os.W_OK | os.X_OK)
        add(f'{name} writable', ok, p if ok else f'no write permission for this user: {probe}')
    for name, ok, detail in rows:
        print(f"{'OK  ' if ok else 'INFO' if ok is None else 'FAIL'} {name}: {detail}")
    bad = sum(ok is False for _, ok, _ in rows)
    print(f'check: {sum(ok is True for _, ok, _ in rows)} OK, {bad} FAIL')
    return 0 if bad == 0 else 2


# =============================================================== record / rehearse
def joint_timeout_message(path, topic, waited_s, domain_id):
    """AIO-311: Chinese explanation when no joint_state arrived: what DID arrive (hello / clock) and the arm PC's read-only report."""
    rows = []
    try:
        for ln in path.read_text(encoding='utf-8', errors='replace').splitlines():
            try:
                rows.append(json.loads(ln))
            except ValueError:
                pass
    except OSError:
        pass
    n = lambda t: sum(r.get('type') == t for r in rows)  # noqa: E731
    diag = next((r for r in rows if r.get('type') == 'diag'), None)
    if n('hello') or n('clock'):
        head = f'ssh 通了：收到 hello {n("hello")} 筆、時鐘 {n("clock")} 筆，但等了 {waited_s:g} 秒沒有收到任何 {topic}（joint_state 0 筆）。'
    else:
        head = f'等了 {waited_s:g} 秒，連手臂電腦的 hello 都沒收到（ssh 或遠端 ROS 2 環境沒有起來）；沒有收到任何 {topic}。'
    lines = [head, '最可能的原因：',
             f'  1. ROS_DOMAIN_ID／RMW_IMPLEMENTATION／ROS_LOCALHOST_ONLY 和 Owner 終端機不同（本工具只設 ROS_DOMAIN_ID={domain_id}，其餘不設）；',
             f'  2. topic 名稱不是 {topic}；', '  3. 手臂驅動（/tm_driver_node）沒有在發佈。']
    if diag:
        lines.append('手臂電腦回報（唯讀）：')
        lines.append(f'  環境：{json.dumps(diag.get("env"), ensure_ascii=False)}')
        pubs = diag.get('publishers')
        if pubs is None:
            lines.append(f'  {topic} 的發佈者：讀取失敗 {diag.get("publishers_error")}')
        elif not pubs:
            lines.append(f'  {topic} 的發佈者：0 個（這個 DDS 環境裡看不到發佈者）')
        else:
            lines.append(f'  {topic} 的發佈者：' + json.dumps(pubs, ensure_ascii=False))
        topics = diag.get('topics')
        lines.append('  ros2 topic list（rclpy 看到的）：' + (', '.join(topics[:40]) if topics else '（空）' if topics == [] else '讀取失敗 ' + str(diag.get('topics_error'))))
        if diag.get('ros2_topic_info'):
            lines.append(f'  ros2 topic info {topic} -v（rclpy 圖查詢）：{diag["ros2_topic_info"]}')
    else:
        lines.append('手臂電腦沒有回報診斷（遠端程式沒有送出，或連線已中斷）。')
    lines.append('下一步：在手臂電腦的終端機跑 `echo $ROS_DOMAIN_ID $RMW_IMPLEMENTATION $ROS_LOCALHOST_ONLY`、`ros2 topic list`、`ros2 topic info /joint_states -v`，和上面比對；'
                 '或勾選「只錄手機（不接手臂）」先錄手機（此時危險區用假設的 stage 18 姿態）。')
    return '\n'.join(lines)


def _wait_first_joint(path, child, say, timeout_s=None, topic='/joint_states', domain_id=None, clock=time.monotonic, sleep=time.sleep):
    """Blocks until the joint log has a joint_state row. False when the recorder ended first. AIO-311: gives up after timeout_s (None = never):
    the recorder is stopped and _fail explains why. Progress is reported every 5 s with the seconds waited."""
    t0, told, last = clock(), False, -5.0
    grace_end = None
    while True:
        if path.is_file() and '"type": "joint_state"' in path.read_text(encoding='utf-8', errors='replace'):
            return True
        if child.poll() is not None:
            return False
        waited = clock() - t0
        if not told:
            say('等待手臂電腦的第一筆 joint state（ssh 若問密碼請直接輸入）…' + (f'最多等 {timeout_s:g} 秒。' if timeout_s else ''))
            told = True
        elif waited - last >= 5.0:
            last = waited
            say(f'已等待 {waited:.0f} 秒' + (f'／{timeout_s:g} 秒' if timeout_s else '') + '，還沒收到手臂的 joint state…')
        if timeout_s and waited >= timeout_s:
            has_diag = path.is_file() and '"type": "diag"' in path.read_text(encoding='utf-8', errors='replace')
            if has_diag or waited >= timeout_s + 6.0:      # the arm PC's report may arrive a few seconds after the timeout
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                _fail(joint_timeout_message(path, topic, timeout_s, domain_id) + '\n手機串流還沒開始錄；請換一個新的執行名稱再試。')
        sleep(0.2)


def do_record(cfg, run_name, urls, arm_cmd_args, duration_s=None, rehearsal=None, say=lambda m: print(m, file=sys.stderr, flush=True)):
    """arm_cmd_args: joint_state_recorder arguments after `record --output FILE` (['--ssh', target, ...]) or None."""
    if not urls:
        _fail('no phone stream address set')
    intr = intrinsics_for(cfg, list(urls))     # before any folder is created: no model / missing / blocked file -> nothing is recorded
    blob_dir = rel(cfg['blob_root']).resolve() / run_name
    if blob_dir.exists():
        _fail(f'recording folder exists, nothing overwritten: {blob_dir}')
    run = run_path(cfg, run_name, create=True)
    blob_dir.mkdir(parents=True)
    child, joints = None, run / 'joints.jsonl'
    if arm_cmd_args:
        child = subprocess.Popen([sys.executable, '-I', str(ROOT / 'pipeline' / 'joint_state_recorder.py'), 'record', '--output', str(joints), *arm_cmd_args],
                                 stdout=subprocess.DEVNULL)
        try:
            ready = _wait_first_joint(joints, child, say, (cfg['arm'].get('first_joint_timeout_s', 20) or None), cfg['arm'].get('topic') or '/joint_states', cfg['arm'].get('ros_domain_id'))
        except KeyboardInterrupt:
            child.wait()
            _fail('cancelled before the recording started; use a new run name')
        if not ready:
            _fail(f'the arm joint recorder ended before any joint state arrived (exit code {child.returncode}); see the messages above and {joints}. '
                  'Nothing was recorded from the phones; use a new run name.')
        say('手臂 joint state 已開始進來，開始錄手機串流。')
    say(f"錄製中（{'、'.join(urls)}）…{'' if duration_s else '按 Ctrl-C 結束。'}")

    def status(st):
        msg = ' | '.join(f"{n}: {v['frames']} 幀" + (f"（斷線 {v['disconnects']} 次：{v['last_error']}）" if v['disconnects'] else '') for n, v in st.items())
        if child is not None:
            msg += ' | 手臂紀錄：' + ('進行中' if child.poll() is None else f'已中斷（結束碼 {child.returncode}）')
        say(msg)

    network = NW.describe_phones(urls)       # AIO-341: address type + tailscale direct/relay at the START of the recording; never fails the recording
    started = time.time_ns()
    summaries = psr.record(urls, blob_dir, run, cfg['phones']['max_fps'], duration_s, status)
    if child is not None:
        if child.poll() is None:
            child.send_signal(signal.SIGINT)
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    arm_doc = None
    if arm_cmd_args:
        arm_doc = {'file': joints.name, 'recorder_exit_code': child.returncode, 'summary': jsr.summarize(joints) if joints.is_file() else None}
    firsts = [s['first_wall_ns'] for s in summaries.values() if s.get('first_wall_ns')]
    session = {'schema': SCHEMA + '/session', 'run': run_name, 'head': ri.git('rev-parse', 'HEAD'), 'config_sha256': cfg['_sha256'], 'started_wall_ns': started,
               'ended_wall_ns': time.time_ns(), 't0_wall_ns': min(firsts) if firsts else None,
               'time_axis': 'session seconds = (wall ns on this machine - t0_wall_ns) / 1e9; t0 = first recorded frame',
               'cameras': {c: {'index': f'{c}.frames.jsonl', 'blob': ri.relstr(blob_dir / f'{c}.mjpeg'), 'summary': s} for c, s in summaries.items()},
               'arm': arm_doc, 'rehearsal': rehearsal, 'intrinsics': {c: i.record() for c, i in intr.items()},
               'rotation_deg': {} if rehearsal else OR.camera_rotations(cfg, list(urls)),
               'network': network,
               'rotation_note': 'AIO-311: clockwise degrees applied to every decoded frame of this camera (stage21_orientation.decode); the blobs are raw. Absent / {} = 0.'}
    S.wjson(run / 'session.json', session, indent=1)
    ok_cams = all(s['frames'] > 0 for s in summaries.values())
    ok_arm = arm_doc is None or bool(arm_doc['summary'] and arm_doc['summary']['joint_states'])
    say(json.dumps({'run': run_name, 'cameras': {c: {k: s.get(k) for k in ('frames', 'fps', 'image_size', 'gap_max_s', 'disconnects')} for c, s in summaries.items()},
                    'arm': arm_doc and arm_doc['summary'] and {k: arm_doc['summary'].get(k) for k in ('joint_states', 'rate_hz', 'max_gap_s', 'max_joint_travel_rad')}}, indent=1))
    return 0 if ok_cams and ok_arm else 3


def arm_args(cfg):
    arm = cfg['arm']
    if not arm.get('ssh'):
        return None
    args = ['--ssh', arm['ssh'], '--topic', arm.get('topic') or '/joint_states']
    if arm.get('ros_domain_id') is not None:
        args += ['--ros-domain-id', str(int(arm['ros_domain_id']))]
    if arm.get('remote_setup'):
        args += ['--remote-setup', arm['remote_setup']]
    for o in arm.get('ssh_options') or []:
        args += [f'--ssh-option={o}']
    t = arm.get('first_joint_timeout_s', 20)
    if t:
        args += ['--diag-after-s', f'{max(1.0, t * 0.4):g}']       # AIO-311: the arm PC explains itself before the timeout (read-only)
    return args


def cmd_record(cfg, a):
    if getattr(a, 'no_arm', False):
        print('只錄手機（不接手臂）：沒有手臂 joint state，危險區之後用「假設的 stage 18 姿態」，不是真實手臂位置。', file=sys.stderr, flush=True)
        return do_record(cfg, a.run, phone_urls(cfg), None, a.duration)
    return do_record(cfg, a.run, phone_urls(cfg), arm_args(cfg), a.duration)


class ReplayServer:
    """Rehearsal only: serves video files as live MJPEG streams on 127.0.0.1 (/<camera>/video), all on one media clock.
    Each part carries X-Timestamp = media time of the frame, so a test can compare receive-time pairing with the truth."""

    def __init__(self, videos, start_s, fps, phase=None, delay_s=None, quality=90, scenario=None):
        import http.server
        self.videos, self.start_s, self.fps, self.phase, self.delay_s, self.quality = videos, start_s, fps, phase or {}, delay_s or {}, quality
        self.scenario = scenario        # AIO-309 synthetic person: {'present_media_s', 'absent_media_s', 'windows_s': [[on, off], ...]} (seconds after the stream start)
        self.t0, self.t0_wall_ns, self._t0_lock = None, None, threading.Lock()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                cam = self.path.strip('/').split('/')[0]
                if cam not in outer.videos or not self.path.endswith('/video'):
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=replayframe')
                self.end_headers()
                try:
                    outer.stream(cam, self.wfile)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self._stop = threading.Event()

    def url(self, cam):
        return f'http://127.0.0.1:{self.port}/{cam}/video'

    def _start_clock(self):
        with self._t0_lock:
            if self.t0 is None:
                self.t0 = time.monotonic() + 0.5
                self.t0_wall_ns = time.time_ns() + 500_000_000

    def stream_scenario(self, cam, wfile):
        """Synthetic person: two real frames of the video (one with the person, one without) shown on the frame grid; the person frame is shown
        during the scheduled windows only. The detector, the 3-D association and the decision then run on these frames like on any live frame."""
        import cv2
        sc, cap, jpgs = self.scenario, cv2.VideoCapture(str(self.videos[cam])), {}
        try:
            for key in ('present', 'absent'):
                cap.set(cv2.CAP_PROP_POS_MSEC, sc[f'{key}_media_s'] * 1000.0)
                ok, frame = cap.read()
                if not ok:
                    return
                ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                jpgs[key] = jpg.tobytes()
        finally:
            cap.release()
        self._start_clock()
        period = 1.0 / self.fps
        phase = self.phase.get(cam, 0.0) * period
        while not self._stop.is_set():
            k = max(0, math.ceil((time.monotonic() - self.t0 - phase) / period))
            due = self.t0 + phase + k * period
            wait = due + self.delay_s.get(cam, 0.0) - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            el = due - self.t0
            key = 'present' if any(on <= el < off for on, off in sc['windows_s']) else 'absent'
            data = jpgs[key]
            wfile.write(b'--replayframe\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\nX-Timestamp: %.6f\r\n\r\n' % (len(data), sc[f'{key}_media_s']) + data + b'\r\n')
            wfile.flush()

    def stream(self, cam, wfile):
        import cv2
        if self.scenario:
            return self.stream_scenario(cam, wfile)
        cap = cv2.VideoCapture(str(self.videos[cam]))
        try:
            if self.start_s > 2.0:
                cap.set(cv2.CAP_PROP_POS_MSEC, (self.start_s - 2.0) * 1000.0)
            if self.t0 is None:
                self.t0 = time.monotonic() + 0.5
            period, phase = 1.0 / self.fps, self.phase.get(cam, 0.0) / self.fps
            while not self._stop.is_set():
                k = max(0, math.ceil((time.monotonic() - self.t0 - phase) / period))
                due = self.t0 + phase + k * period
                target = self.start_s + phase + k * period
                t = -1.0
                while t + 1e-6 < target:
                    if not cap.grab():
                        return
                    t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                ok, frame = cap.retrieve()
                if not ok:
                    return
                ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                wait = due + self.delay_s.get(cam, 0.0) - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                data = jpg.tobytes()
                wfile.write(b'--replayframe\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\nX-Timestamp: %.6f\r\n\r\n' % (len(data), t) + data + b'\r\n')
                wfile.flush()
        finally:
            cap.release()

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.httpd.shutdown()
        self.httpd.server_close()


_FAKE = {}


def fake_arm_q0(c18):
    if 'q0' not in _FAKE:
        traj = dz.read_trajectory(rel(c18['inputs']['goal']))
        _FAKE['q0'] = dict(zip(traj['joint_names'], traj['points'][0]['positions']))
    return _FAKE['q0']


def fake_arm_pose(c18, t, amplitude=0.4, period=20.0):
    """Simulated arm for the rehearsal: the first pose of the stage 18 trajectory with joint_1 swinging +-amplitude rad (default 0.4), period 20 s.
    t is the motion phase in seconds: the wall clock in the plain rehearsal, the run phase (stops while the mock stop is asserted) in rt-roundtrip."""
    q = fake_arm_q0(c18)
    first = next(iter(q))
    return {**q, first: q[first] + amplitude * math.sin(2 * math.pi * t / period)}


def fake_arm_pose_reach(c18, weight, reach):
    """Reciprocating simulated arm (AIO-309): q = q0 + weight * reach, weight 0..1..0 follows the run phase; reach = {joint: offset rad} (an assumption)."""
    q0 = fake_arm_q0(c18)
    return {n: v + weight * float(reach.get(n, 0.0)) for n, v in q0.items()}


def cmd_fake_arm(cfg, a):
    """Prints the joint_state / pong lines of the remote node (tools/joint_state_recorder.py protocol) on a clock that is off by --clock-offset-s."""
    c18 = ri.load_config(rel(cfg['_base']['stage18_config']))
    off, lock = int(a.clock_offset_s * 1e9), threading.Lock()

    def out(d):
        with lock:
            sys.stdout.write(json.dumps(d) + '\n')
            sys.stdout.flush()

    def pings():
        for line in sys.stdin:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict) and d.get('type') == 'ping':
                out({'type': 'pong', 'id': d.get('id'), 'remote_wall_ns': time.time_ns() + off})
        os._exit(0)

    threading.Thread(target=pings, daemon=True).start()
    out({'type': 'hello', 'topic': '/joint_states', 'remote_wall_ns': time.time_ns() + off})
    phase_mode = a.stop_file is not None
    if phase_mode and not a.arm_log_dir:
        _fail('--stop-file needs --arm-log-dir')
    if phase_mode:      # AIO-309: run-phase driven reciprocating arm that follows the mock stop of the same run copy
        arm, watcher = RR.PhaseArm(a.amplitude_rad, a.period_s), RR.StopFileWatcher(a.stop_file)
        reach = json.loads(a.reach_json) if a.reach_json else None
        log_ev, log_ser = open(a.arm_log_dir + '/arm_mock_events.jsonl', 'a', encoding='utf-8'), open(a.arm_log_dir + '/arm_series.jsonl', 'a', encoding='utf-8')
        frozen, last_mono, tick = False, time.monotonic(), 0
    try:
        while True:
            now = time.time_ns()
            if phase_mode:
                mono = time.monotonic()
                want, ev = watcher.poll()
                arm.step(mono - last_mono, frozen)      # time up to now moved the phase (or not) under the OLD state
                last_mono = mono
                q = fake_arm_pose_reach(c18, arm.weight(), reach) if reach else fake_arm_pose(c18, arm.phase, a.amplitude_rad, a.period_s)
                if want != frozen:
                    frozen = want
                    log_ev.write(json.dumps({'event': 'arm_frozen' if frozen else 'arm_resumed', 'wall_ns': now, 'phase_s': arm.phase, 'joints': q,
                                             'trigger_wall_ns': ev['wall_ns'], 'trigger_event': ev['event'], 'physical_stop': 'mock'}) + '\n')
                    log_ev.flush()
                tick += 1
                log_ser.write(json.dumps({'wall_ns': now, 'phase_s': arm.phase, 'frozen': frozen, 'joints': q}) + '\n')
                if tick % 20 == 0:
                    log_ser.flush()
            else:
                q = fake_arm_pose(c18, now / 1e9)
            out({'type': 'joint_state', 'remote_wall_ns': now + off, 'stamp_ns': now + off, 'name': list(q), 'position': list(q.values()), 'velocity': []})
            time.sleep(1.0 / a.rate)
    except (KeyboardInterrupt, BrokenPipeError):
        return 0
    finally:
        if phase_mode:
            log_ev.close()
            log_ser.close()


def cmd_rehearse(cfg, a):
    base, rh = cfg['_base'], cfg['rehearsal']
    videos = {}
    for c in CAMERAS:
        p = rel(base['cameras'][c]['video'])
        if not p.is_file():
            _fail(f'rehearsal video missing: {p}')
        videos[c] = p
    duration = a.duration or rh['duration_s']
    fake = f"{shlex.quote(sys.executable)} -I {shlex.quote(str(Path(__file__).resolve()))} --config {shlex.quote(str(Path(a.config).resolve()))} fake-arm --rate {rh['arm_rate_hz']} --clock-offset-s {rh['arm_clock_offset_s']}"
    with ReplayServer(videos, rh['start_s'], rh['fps'], rh.get('phase'), rh.get('delay_s')) as srv:
        return do_record(cfg, a.run, {c: srv.url(c) for c in CAMERAS}, ['--source-cmd', fake], duration,
                         rehearsal={'note': 'REHEARSAL: the 1211 videos replayed as live streams and a simulated arm; not a measurement of the site',
                                    'videos_sha256': {c: base['cameras'][c]['video_sha256'] for c in CAMERAS}, **rh})


# =============================================================== detect
def cmd_detect(cfg, a):
    import cv2
    base = cfg['_base']
    run = run_path(cfg, a.run)
    session = load_session(run)
    cam = a.camera
    if cam not in session['cameras']:
        _fail(f'{cam} was not recorded in this run (recorded: {sorted(session["cameras"])})')
    target = S.new_file(run, f'detections_{cam}.json')
    rot = session_rotation(session, cam)
    fr = session_frames(run, session)
    sel = select_frames({c: v[1] for c, v in fr.items()}, cfg['detection_interval_s'], cfg['time']['pair_tolerance_s'])
    rows, times, blob = fr[cam]
    mdl = base['detection']['model']
    from ws_perception.detector import PersonDetector
    try:
        detector = PersonDetector(ROOT, mdl['weights_path'], mdl['confidence_threshold'], task=mdl['task'], device=cfg.get('detection_device') or mdl['device'])
    except Exception as e:
        _fail(f'model_unavailable: {e}')
    if detector.weights_sha256 != mdl['sha256']:
        _fail(f'model SHA mismatch: {detector.weights_sha256}')
    samples, t_shown = [], time.monotonic()
    with open(blob, 'rb') as f:
        for s in sel:
            i = s[cam]
            if i is None:
                continue
            r = rows[i]
            f.seek(r['offset'])
            try:
                frame = OR.decode(f.read(r['size']), rot)
            except OR.OrientationError as e:
                _fail(f'{cam}: {e}')
            if frame is None:
                _fail(f'{cam}: frame {r["seq"]} cannot be decoded')
            h, w = frame.shape[:2]
            dets = [{'bbox_xyxy': list(d.bbox_xyxy), 'confidence': d.confidence,
                     'keypoints': [None if p is None else {'x': p.x, 'y': p.y, 'confidence': p.confidence} for p in d.keypoints]}
                    for d in detector.detect(frame) if d.label == 'person']
            samples.append({'camera': cam, 'k': s['k'], 't': times[i], 'seq': r['seq'], 'image_size': [w, h], 'dets': dets})
            if time.monotonic() - t_shown >= 30:
                t_shown = time.monotonic()
                print(f'{cam}: {len(samples)} frames done', file=sys.stderr, flush=True)
    S.wjson(target, {'schema': SCHEMA + '/detections', 'camera': cam, 'rotation_deg': rot, 'interval_s': cfg['detection_interval_s'], 'model_sha256': detector.weights_sha256,
                     'device': cfg.get('detection_device') or mdl['device'],
                     'note': 'bbox / keypoints / confidence exactly as returned by PersonDetector, in stream pixels AFTER rotation_deg (upright picture, AIO-311); t = receive time in session seconds',
                     'samples': samples}, indent=None)
    print(json.dumps({'camera': cam, 'samples': len(samples), 'detections': sum(len(s['dets']) for s in samples), 'file': target.name}))
    return 0


# =============================================================== realtime (AIO-308)
class StreamingArm(ArmTimeline):
    """ArmTimeline that grows while the arm is recorded: append(t, joints) per joint sample, only the newest keep_s seconds are kept.
    query() holds the newest pose for a frame that is newer than the newest sample, but refuses (None = arm_pose_unavailable) when the newest sample
    is older than stale_s: a stale arm pose is never used."""

    def __init__(self, model, geoms, keep_s=30.0, stale_s=1.0):
        self.model, self.geoms, self.keep_s, self.stale_s = model, geoms, keep_s, stale_s
        self._raw, self.regressed = collections.deque(), False      # AIO-357: joint samples with their velocity (rad/s) for the estimated extrapolation
        self.links = [g['link'] for g in geoms]
        self.H = np.array([g['obb_half_extents_m'] for g in geoms], float)
        self._cache, self._rows, self._dirty = {}, collections.deque(), True
        self.invalid = self.appended = 0
        self.t, self.C, self.A, self.joints = np.zeros(0), np.zeros((0, len(geoms), 3)), np.zeros((0, len(geoms), 3, 3)), []

    def append(self, t, q, v=None, v_reason=None):
        """v: {joint: rad/s} (finite) or None with v_reason (velocity_missing / velocity_not_finite). A sample that is not newer than the newest one
        (time backwards or repeated) is refused and makes the prediction unavailable until a newer sample is accepted (AIO-357)."""
        if self._rows and t <= self._rows[-1][0]:
            self.regressed = True
            return False
        key = tuple(round(q[n], 5) for n in sorted(q))
        if key not in self._cache:
            try:
                poses = dz.forward_kinematics(self.model, q)
                obb = [dz.obb_in_base(poses, g) for g in self.geoms]
                self._cache[key] = (np.array([o['center_m'] for o in obb]), np.array([o['axes'] for o in obb]))
            except dz.DangerZoneError:
                self._cache[key] = None
            if len(self._cache) > 5000:
                self._cache.clear()
        if self._cache.get(key) is None:
            self.invalid += 1
            return False
        self._rows.append((t, self._cache[key][0], self._cache[key][1]))
        self._raw.append({'t': t, 'q': dict(q), 'v': None if v is None else dict(v), 'v_reason': v_reason})
        self.regressed = False
        while self._rows and self._rows[0][0] < t - self.keep_s:
            self._rows.popleft()
        while self._raw and self._raw[0]['t'] < t - self.keep_s:
            self._raw.popleft()
        self.appended += 1
        self._dirty = True
        return True

    def newest_t(self):
        return self._rows[-1][0] if self._rows else None

    def predict(self, tau, now, params):
        """AIO-357: ESTIMATED arm range over [tau, tau + horizon] from the joint velocity (see stage20_predictive). Never available for a stale source
        (older than stale_s at `now`: the horizon does not extend the life of a source), for a time that went backwards, or without a velocity."""
        if not self._raw:
            return {'available': False, 'reason': 'arm_no_sample', 'basis': 'estimated'}
        if not self.is_fresh(now):
            return {'available': False, 'reason': 'arm_source_stale', 'basis': 'estimated'}
        if self.regressed:
            return {'available': False, 'reason': 'arm_time_regressed', 'basis': 'estimated'}
        return PRED.arm_envelope(self.model, self.geoms, list(self._raw)[-2:], tau, params)

    def is_fresh(self, now):
        n = self.newest_t()
        return n is not None and now - n <= self.stale_s

    def _sync(self):
        if self._dirty:
            self.t = np.array([r[0] for r in self._rows], float)
            self.C = np.array([r[1] for r in self._rows])
            self.A = np.array([r[2] for r in self._rows])
            self._dirty = False

    def query(self, p, t_lo, t_hi, max_gap_s):
        self._sync()
        if self.t.size == 0 or t_lo - self.t[-1] > self.stale_s:
            return None
        return super().query(p, t_lo, min(t_hi, float(self.t[-1])), max_gap_s)


class LineTail:
    """Reads the complete new lines of a file that another process is still writing."""

    def __init__(self, path):
        self.path, self.pos = Path(path), 0

    def lines(self):
        if not self.path.is_file():
            return []
        with open(self.path, 'rb') as f:
            f.seek(self.pos)
            data = f.read()
        end = data.rfind(b'\n')
        if end < 0:
            return []
        self.pos += end + 1
        return [json.loads(x) for x in data[:end].split(b'\n') if x.strip()]


class RealtimeFeeder:
    """Follows the files the recorder is writing (<cam>.frames.jsonl + .mjpeg blob, joints.jsonl), detects the newest selected frames and feeds the
    RealtimeMonitor. One thread. Frames the detector cannot keep up with are skipped (newest kept) and counted; nothing is read ahead of the recorder."""

    def __init__(self, cfg, run, cams_models, monitor, arm, detector, cameras, blob_dir, say, rotations=None, hold=None):
        self.cfg, self.run, self.mon, self.arm, self.det, self.cameras, self.say = cfg, run, monitor, arm, detector, cameras, say
        self.hold, self.last_q, self.hold_said = hold, None, 0      # AIO-370: HOLD.DriverAbsentHold or None (off)
        self.model_cams, self.blob_dir, rotations = cams_models, blob_dir, rotations or {}
        self.rot = {c: rotations.get(c, 0) for c in cameras}      # the SAME values do_record writes into session.json
        self.idx = {c: LineTail(run / f'{c}.frames.jsonl') for c in cameras}
        self.joints = LineTail(run / 'joints.jsonl')
        self.pending = {c: collections.deque() for c in cameras}
        self.master = 'right' if 'right' in cameras else cameras[0]
        self.last_taken, self.want, self.recent = None, collections.deque(), {c: collections.deque() for c in cameras}
        self.last_sel = {c: -math.inf for c in cameras}      # AIO-370: receive time of the newest frame of a non-master camera handed to detection
        self.t0_ns = None
        self.clocks, self.offset_fn, self.last_arm_t = [], (lambda t: 0), -math.inf
        self.dt = cfg['detection_interval_s']
        self.skipped = collections.Counter()
        self.last_det_t = None      # AIO-370: receive time of the frame detected last (its partner is never skipped)
        self.want_joints = dz.controlled_joints(arm.model) if arm is not None else None
        self.name_map = cfg['arm'].get('joint_name_map') or {}
        self.min_step = 0.0 if not cfg['time']['arm_resample_hz'] else 0.98 / cfg['time']['arm_resample_hz']

    def now(self):
        return None if self.t0_ns is None else (time.time_ns() - self.t0_ns) / 1e9

    def _read_index(self):
        """New frame rows -> selected frames. With two cameras the master (right, else the only one) is taken every detection_interval_s and the
        other camera contributes the row nearest to that master time (within pair_tolerance_s, like select_frames), so the pair is one moment."""
        for c, tail in self.idx.items():
            for d in tail.lines():
                if d.get('type') == 'event' and d.get('event') == 'disconnected' and self.t0_ns is not None:
                    self.mon.mark_disconnected(c, self.now())
                if d.get('type') != 'frame':
                    continue
                if self.t0_ns is None:
                    self.t0_ns = d['t_wall_ns']
                    S.wjson(self.mon.out / 'realtime_t0.json', {'t0_wall_ns': self.t0_ns, 'note': 'first frame seen by the realtime follower; every time in this folder is seconds after it'})
                t = (d['t_wall_ns'] - self.t0_ns) / 1e9
                if c == self.master:
                    if self.last_taken is not None and self.dt > 0 and t - self.last_taken < self.dt - 1e-9:
                        continue
                    self.last_taken = t
                    self._queue(c, t, d)
                    self.want.append(t)
                else:
                    self.recent[c].append((t, d))
        for c in self.cameras:
            if c == self.master:
                continue
            rec, now = self.recent[c], self.now()
            while self.want:
                tm = self.want[0]
                later = [x for x in rec if x[0] >= tm]
                if not later and not (now is not None and now - tm > self.cfg['realtime']['source_stale_s']):
                    break                                  # the other camera has not shown a frame after tm yet
                self.want.popleft()
                best = min(rec, key=lambda x: abs(x[0] - tm), default=None)
                if best is not None and abs(best[0] - tm) <= self.cfg['time']['pair_tolerance_s']:
                    self._queue(c, best[0], best[1])
                    self.last_sel[c] = max(self.last_sel[c], best[0])
                else:
                    self.skipped[f'no_pair_frame_{c}'] += 1
                    # AIO-370 (run final-2-s225548: the left phone delivered frames with gaps <= 0.29 s, but 57 master moments had no left
                    # frame within pair_tolerance_s, three of them in a row left the monitor without a left frame for > source_stale_s and
                    # the driver was stopped at once for `source_stale:left`): the camera IS delivering, so its nearest newer frame is
                    # detected alone. It is not a pair (the monitor pairs by its own tolerance), it only keeps the source fresh.
                    alone = min((x for x in rec if x[0] > self.last_sel[c]), key=lambda x: abs(x[0] - tm), default=None)
                    if alone is not None and abs(alone[0] - tm) <= self.cfg['realtime']['source_stale_s']:
                        self._queue(c, alone[0], alone[1])
                        self.last_sel[c] = alone[0]
                        self.skipped[f'unpaired_frame_detected_alone_{c}'] += 1
            while len(rec) > 60:
                rec.popleft()

    def _queue(self, c, t, d):
        q = self.pending[c]
        q.append((t, d))
        while len(q) > self.cfg['realtime']['max_backlog_frames']:
            q.popleft()
            self.skipped[f'skipped_before_detection_{c}'] += 1

    def _keep_newest(self):
        """AIO-370 (run 1216-3-s170001: detection went from ~20 to ~200 ms per frame, the per-camera backlog filled, the
        oldest-first order with per-camera drops split every pair and the decisions stayed ~0.9 s behind): when more than
        one moment is waiting, skip (and count) everything older than the newest moment every camera with pending frames
        has reached. The partner of the frame detected last is kept, so a started pair is always finished."""
        newest = [q[-1][0] for q in self.pending.values() if q]
        if not newest:
            return
        tol, t_keep = self.cfg['time']['pair_tolerance_s'], min(newest)
        for c, q in self.pending.items():
            keep = [x for x in q if x[0] >= t_keep - tol or (self.last_det_t is not None and abs(x[0] - self.last_det_t) <= tol)]
            if len(keep) != len(q):
                self.skipped[f'skipped_stale_before_detection_{c}'] += len(q) - len(keep)
                q.clear()
                q.extend(keep)
    def _read_arm(self):
        if self.arm is None or self.t0_ns is None:
            return
        for d in self.joints.lines():
            if d.get('type') == 'clock':
                self.clocks.append(d)
                self.offset_fn = clock_model(self.clocks)[0]
            elif d.get('type') == 'joint_state':
                names = [self.name_map.get(n, n) for n in d.get('name') or []]
                pos = d.get('position') or []
                q = {n: p for n, p in zip(names, pos) if n in self.want_joints}
                if len(names) != len(pos) or set(q) != set(self.want_joints):
                    self.skipped['arm_rows_wrong_joint_set'] += 1
                    continue
                remote = d.get('remote_wall_ns')
                t_ns = d['local_wall_ns'] if not self.clocks or not isinstance(remote, int) else remote - self.offset_fn(d['local_wall_ns'])
                t = (t_ns - self.t0_ns) / 1e9
                if t <= self.last_arm_t:
                    self.arm.regressed = True      # AIO-357: the arm time went backwards (or repeated): no prediction until a newer sample
                    self.skipped['arm_rows_time_not_increasing'] += 1
                    continue
                if t - self.last_arm_t < max(self.min_step, 1e-9):
                    continue
                self.last_arm_t = t
                v, v_why = PRED.parse_velocity(d.get('name') or [], self.name_map, self.want_joints, d.get('velocity'))
                if self.arm.append(t, q, v, v_why) and self.hold is not None:
                    self.last_q = q
                    self.hold.real(t)
            elif d.get('type') == 'source' and self.hold is not None:
                # AIO-370: the listener's publisher count. While the driver is confirmed absent the newest pose is appended again with zero velocity
                # (ASSUMPTION HOLD.ASSUMPTION), so the arm stays `fresh` for exactly as long as this evidence keeps arriving.
                n, remote = d.get('publishers'), d.get('remote_wall_ns')
                if isinstance(n, bool) or not isinstance(n, int) or not isinstance(d.get('local_wall_ns'), int):
                    continue
                t_ns = d['local_wall_ns'] if not self.clocks or not isinstance(remote, int) else remote - self.offset_fn(d['local_wall_ns'])
                t = (t_ns - self.t0_ns) / 1e9
                m = d.get('driver_procs')       # absent in rows of an older listener: the publisher count decides, as before
                m = m if isinstance(m, int) and not isinstance(m, bool) and m >= 0 else None
                if t > self.last_arm_t and self.hold.source(t, n, m) and self.arm.append(t, self.last_q, {j: 0.0 for j in self.want_joints}):
                    self.last_arm_t = t
                    self.skipped['arm_pose_held_driver_absent'] += 1
        if self.hold is not None:
            for t, name, detail in self.hold.events[self.hold_said:]:
                self.say(f'手臂姿態沿用（假設驅動不在時手臂不動）：{name} t={t:.2f}s {detail}')
            self.hold_said = len(self.hold.events)

    def _detect_one(self, c):
        import cv2
        t, d = self.pending[c][0]
        blob = self.blob_dir / f'{c}.mjpeg'
        if not blob.is_file() or blob.stat().st_size < d['offset'] + d['size']:
            return False                        # the recorder has not written this frame's bytes to the file yet: try again next pass
        self.pending[c].popleft()
        self.last_det_t = t
        t_read = time.perf_counter()
        queue_ms = max(0.0, (self.now() - t) * 1e3)        # receive time (this machine's clock) -> start of this frame's detection
        with open(blob, 'rb') as f:
            f.seek(d['offset'])
            try:
                frame = OR.decode(f.read(d['size']), self.rot[c])
            except OR.OrientationError as e:
                _fail(f'{c}: {e}')
        read_ms = (time.perf_counter() - t_read) * 1e3
        t_det = time.perf_counter()
        if frame is None:
            self.skipped[f'undecodable_{c}'] += 1
            return True
        h, w = frame.shape[:2]
        k, err = size_rule([w, h], self.model_cams[c].size)
        if err:
            _fail(f'{c}: {err}')
        dets = [{'bbox_xyxy': list(x.bbox_xyxy), 'confidence': x.confidence,
                 'keypoints': [None if p is None else {'x': p.x, 'y': p.y, 'confidence': p.confidence} for p in x.keypoints]}
                for x in self.det.detect(frame) if x.label == 'person']
        self._live_view(c, t, d, dets)
        dn, tn = d.get('done_wall_ns'), d.get('t_wall_ns')
        transfer_s = (dn - tn) / 1e9 if isinstance(dn, int) and isinstance(tn, int) else None     # receive duration of this frame (AIO-342), not its age
        self.mon.ingest(c, {'t': t, 'transfer_s': transfer_s, 'dets': dets, 'detect_ms': (time.perf_counter() - t_det) * 1e3, 'read_ms': read_ms, 'queue_ms': queue_ms})
        return True

    def _live_view(self, c, t, d, dets):
        """AIO-370 operator view: which frame was just detected and the person boxes found in it (realtime/live_<cam>.json, replaced each time).
        Display only: nothing reads it back into a decision, and a failed write is counted and never stops the detection."""
        out = getattr(self.mon, 'out', None)
        if out is None:
            return
        try:
            tmp = Path(out) / f'live_{c}.json.tmp'
            tmp_text = json.dumps({'cam': c, 't': t, 't_wall_ns': d.get('t_wall_ns'), 'offset': d['offset'], 'size': d['size'], 'rotation_deg': self.rot[c],
                                   'persons': [{'bbox_xyxy': x['bbox_xyxy'], 'confidence': x['confidence'],
                                                'keypoints': [None if q is None else [round(q['x'], 1), round(q['y'], 1), round(q['confidence'], 3)] for q in x['keypoints']]}
                                               for x in dets]})
            tmp.write_text(tmp_text, encoding='utf-8')
            os.replace(tmp, Path(out) / f'live_{c}.json')
            with open(Path(out) / f'dets_{c}.jsonl', 'a', encoding='utf-8') as f:      # AIO-370: every detected frame, for the saved detection / prediction videos
                f.write(tmp_text + '\n')
        except OSError:
            self.skipped['live_view_write_failed'] += 1

    def step(self):
        """One pass: read new rows, detect the oldest pending frame (if any), advance the monitor. Returns True when something was done."""
        self._read_index()
        self._keep_newest()
        self._read_arm()
        busy = False
        ready = [c for c in self.cameras if self.pending[c]]
        for c in sorted(ready, key=lambda c: self.pending[c][0][0]):
            if self._detect_one(c):
                busy = True
                break
        if self.t0_ns is not None:
            self.mon.advance(self.now())
        return busy

    def run_until(self, stop_event):
        while not stop_event.is_set():
            if not self.step():
                time.sleep(0.02)
        for _ in range(3):            # rows the recorder wrote last
            self.step()
        t_end = time.monotonic() + 30.0
        while any(self.pending[c] for c in self.cameras) and time.monotonic() < t_end:
            if not self.step():
                time.sleep(0.02)
        return self.mon.finish(self.now() if self.t0_ns is not None else 0.0)


def iter_initial_frames(url, n, max_fps, timeout_s=None, stop=None):
    """Generator over the first frames of a live stream, spaced like the recorder (max_fps): yields ({'seq', 't_wall_ns'}, jpeg bytes). Ends after n frames, when
    timeout_s (default BD.PREFLIGHT['grab_timeout_s']) has passed, when `stop` (threading.Event) is set, or when the stream ends. The timeout is measured
    here, on the receiving side only: it never includes the time the consumer needs to detect (AIO-348). Raises psr.StreamError when the stream cannot be opened."""
    timeout_s = BD.PREFLIGHT['grab_timeout_s'] if timeout_s is None else timeout_s
    resp, boundary = psr.open_stream(url, 5.0)
    count, limiter = 0, psr.FpsLimiter(max_fps)
    try:
        reader, t_end = psr.PartReader(resp.read1, boundary), time.monotonic() + timeout_s
        while count < n and time.monotonic() < t_end and not (stop is not None and stop.is_set()):
            _, body, wall, mono = reader.next_part()
            if not body.startswith(psr.SOI) or not limiter.keep(mono):
                continue
            yield {'seq': count, 't_wall_ns': wall}, body
            count += 1
    except (EOFError, OSError):
        pass
    finally:
        resp.close()


def grab_initial_frames(url, n, max_fps, timeout_s=None, stop=None):
    """List form of iter_initial_frames: fewer than n frames when the stream ends or the timeout passes."""
    return list(iter_initial_frames(url, n, max_fps, timeout_s, stop))


class FrameFeed:
    """Receives the frames of one camera in a thread of its own and hands them over in order. The consumer (the preflight) takes frames while they arrive;
    settle() stops the receiver and returns the frames that were already received but not yet taken (AIO-348: they are measured as well). `received` keeps
    every frame (jpeg bytes), which is the exact batch the calibration then uses."""

    def __init__(self, grab, url, max_n, max_fps, timeout_s):
        self.grab, self.args, self.timeout_s, self.max_n = grab, (url, max_n, max_fps), timeout_s, max_n
        self.q, self.stop, self.received, self.error, self.grab_seconds, self.reason = queue.Queue(), threading.Event(), [], None, None, None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        t0 = time.monotonic()
        try:
            for item in self.grab(*self.args, timeout_s=self.timeout_s, stop=self.stop):
                self.received.append(item)
                self.q.put(item)
        except (psr.StreamError, OSError) as e:
            self.error = f'{type(e).__name__}: {e}'
        finally:
            self.grab_seconds = round(time.monotonic() - t0, 2)
            self.reason = ('target_met' if self.stop.is_set() else 'max_frames' if len(self.received) >= self.max_n else
                           'grab_timeout' if self.grab_seconds >= self.timeout_s else 'stream_ended')
            self.q.put(None)

    def start(self):
        self.thread.start()
        return self

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                self.q.put(None)
                return
            yield item

    def settle(self):
        self.stop.set()
        self.thread.join()
        left = []
        while True:
            try:
                item = self.q.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                left.append(item)
        return left, {'grab_seconds': self.grab_seconds, 'stop': self.reason, 'received_total': len(self.received)}


class _SizeRefused(Exception):
    pass


def live_board_init(cfg, run_name, urls, intr, base, grab=iter_initial_frames):
    """AIO-328 initialization of a LIVE realtime session, measured on the frames of the streams of THIS start (nothing is read from an earlier run or file):
    (1) the visibility preflight of both cameras (AIO-348: frames are received from the start until every id 0-3 has min_qualified_per_id qualified observations,
    at most max_frames frames / grab_timeout_s of receiving), (2) only when it passes, the unchanged calibration gates on exactly the frames the preflight received.
    -> {'status': 'ok' | 'refused', 'preflight', 'calibration', 'ext': {camera: T_base_phone} only when ok, ...}. No historical extrinsics anywhere.
    grab(url, max_n, max_fps, timeout_s=, stop=) -> iterable of (row, jpeg bytes); raises psr.StreamError when the stream cannot be opened."""
    P = BD.PREFLIGHT
    rots = OR.camera_rotations(cfg, list(urls))
    feeds = {c: FrameFeed(grab, urls[c], P['max_frames'], cfg['phones'].get('max_fps'), P['grab_timeout_s']) for c in CAMERAS if c in urls}

    def decoded(c, feed):
        checked = False
        for row, data in feed:
            try:
                im = OR.decode(data, rots.get(c, 0))
            except OR.OrientationError:
                im = None
            if im is not None and not checked:
                checked = True
                err = size_rule([im.shape[1], im.shape[0]], intr[c].size)[1]
                if err:
                    raise _SizeRefused(err)
            yield row, im

    def settle_decoded(c, feed):
        left, info = feed.settle()
        out = []
        for row, data in left:
            try:
                out.append((row, OR.decode(data, rots.get(c, 0))))
            except OR.OrientationError:
                out.append((row, None))
        return out, info

    def work(c):
        feed = feeds[c].start()
        try:
            res = BD.preflight_camera(c, decoded(c, feed), settle=lambda: settle_decoded(c, feed))
        except _SizeRefused as e:
            feed.settle()
            return BD.camera_not_available(c, str(e)), None
        if feed.error and not feed.received:
            return BD.camera_not_available(c, f'讀不到這支手機串流的初始影格：{feed.error}'), None
        return res
    per, aux = {}, {}
    with ThreadPoolExecutor(max_workers=2) as ex:      # AIO-348: each camera receives (own thread) and detects at the same time; the two cameras run in parallel
        futs = {c: ex.submit(work, c) for c in feeds}
        for c, f in futs.items():
            per[c], aux[c] = f.result()
    got = {c: feeds[c].received for c in feeds}
    pf = finish_preflight(per, run_name, {'kind': 'live_stream_initial_frames', 'frames_received': {c: len(v) for c, v in got.items()},
                                          'frame_seqs': {c: [r['seq'] for r, _ in v] for c, v in got.items()}})
    cal, cal_aux, bi = {}, {}, board_inputs(base)
    if pf['status'] == 'pass':
        for c in CAMERAS:
            batch = []
            for row, data in got[c]:
                try:
                    batch.append((row, OR.decode(data, rots.get(c, 0))))
                except OR.OrientationError:
                    pass
            cal[c], cal_aux[c] = BD.calibrate_camera(c, batch, intr[c].K, intr[c].D, bi['layout'], bi['T_base_board'])
            cal[c]['intrinsics'], cal[c]['rotation_deg'] = intr[c].record(), rots.get(c, 0)
            cal[c]['frame_source'] = frame_source('preflight_received_frames', [r['seq'] for r, _ in batch], pf['cameras'][c]['measured']['frame_seqs'])
    ok = pf['status'] == 'pass' and all(cal[c]['status'] == 'ok' for c in CAMERAS)
    lines = list(pf['operator_text'])
    if pf['status'] == 'pass':
        lines.append('原有校正品質門檻（與可見性預檢分開判定）：' + ('通過' if ok else '拒絕'))
        for c in CAMERAS:
            r = cal[c]
            lines.append(f"  {c}：{r['status']}" + (f"（{r['reason']}）" if r.get('reason') else '') + f"；檢查 {r['frames_examined']} 幀（與預檢收到的是同一批），逐幀門檻合格 {r['frames_accepted']} 幀、一致性保留 {r['frames_kept']} 幀（至少要 {BD.PARAMS['min_accepted_frames']} 幀）")
    return {'status': 'ok' if ok else 'refused', 'preflight': pf, 'calibration': cal, 'ext': {c: np.array(cal[c]['T_base_phone'], float) for c in CAMERAS} if ok else {},
            'operator_text': lines, 'board': bi, '_aux': aux, '_cal_aux': cal_aux, '_intr': intr}


REUSE_RESULT = 'calibration_reuse.json'


def live_reuse_check(cfg, run_name, urls, intr, base, source_path, grab=iter_initial_frames):
    """AIO-352: realtime on a saved, fully passed calibration. (1) the source is loaded and every binding is verified (RU.load_source; ReuseError = refused before any
    stream is opened), (2) both cameras receive a SHORT stretch of their live stream (<= RU.CHECK max_seconds / max_frames) and the saved extrinsics are checked
    against the board seen inside the saved ROI. Nothing is carried over from an earlier call. -> {'status': 'ok' | 'refused', 'doc', 'ext', 'operator_text', 'source'}."""
    t_wall = time.time()
    rots = OR.camera_rotations(cfg, list(urls))
    bi = board_inputs(base)
    try:
        src = RU.load_source(rel(source_path) if not Path(source_path).is_absolute() else Path(source_path), intr, rots, bi)
    except RU.ReuseError as e:
        return {'status': 'refused', 'doc': {'schema': RU.SCHEMA, 'ticket': 'AIO-352', 'status': 'rejected', 'source_error': str(e), 'source_path': str(source_path)},
                'ext': {}, 'operator_text': [f'沿用校正被拒絕：{e}'], 'source': None}
    lim = RU.CHECK

    def work(c):
        if c not in urls:
            return {'camera': c, 'verdict': 'reject', 'reason': 'camera_not_available: 沒有這支相機的串流位址', 'seconds': 0.0}
        try:
            frames = grab(urls[c], lim['max_frames'], cfg['phones'].get('max_fps'), timeout_s=lim['max_seconds'])
            decoded = ((row, _decode_or_none(data, rots.get(c, 0))) for row, data in frames)
            return RU.check_camera(c, decoded, src['cameras'][c], intr[c].K, intr[c].D, bi['layout'], bi['T_base_board'])
        except (psr.StreamError, OSError) as e:
            return {'camera': c, 'verdict': 'reject', 'reason': f'stream_error: {type(e).__name__}: {e}', 'seconds': None}
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {c: ex.submit(work, c) for c in CAMERAS}
        results = {c: f.result() for c, f in futs.items()}
    doc = RU.result_document(src, results, t_wall)
    ok = doc['status'] == 'ok'
    lines = [f"沿用校正（{src['path']}，校正時間 {src['calibrated_at']['utc']}）短檢查：" + ('通過' if ok else '拒絕')]
    for c in CAMERAS:
        r = results[c]
        bc = r.get('board_check') or {}
        lines.append(f"  {c}：{r['verdict']}" + (f"（{r['reason']}）" if r.get('reason') else '') + (f"；殘差中位 {bc.get('median_px')} px / p95 {bc.get('p95_px')} px" if bc else '')
                     + f"；合格 {r.get('qualified_frames')} 幀 / 檢查 {r.get('frames_examined')} 幀 / {r.get('seconds')} 秒")
    if ok:
        lines.append('注意：這只驗證「現在」板仍在校正記錄的位置；相機、板、內參或旋轉有變就必須重新完整校正。這不是新校正、也不是新的 5 cm 實測。')
    else:
        lines.append('沿用被拒絕：沒有啟動定位與警示。請重新做完整校正（不會自動換來源或改用歷史外參）。')
    return {'status': 'ok' if ok else 'refused', 'doc': doc, 'source': src, 'operator_text': lines,
            'ext': {c: src['cameras'][c]['T_base_phone'] for c in CAMERAS} if ok else {}}


def _decode_or_none(data, rot):
    try:
        return OR.decode(data, rot)
    except OR.OrientationError:
        return None


EVAL_REUSE = 'evaluate_reuse.json'
EVAL_REUSE_SCHEMA = RU.SCHEMA + '/evaluate'
REUSED_SOURCE = 'reused_calibration (verified source + short check on this recording)'


def recording_reuse_check(cfg, run, session, base, source_path):
    """AIO-353: evaluate on a calibration of ANOTHER run. Same verification and the same short check as realtime (RU.load_source / RU.check_camera, limits unchanged), but on the
    frames of THIS recording: its first <= RU.CHECK max_frames frames within max_seconds of its start, decoded with THIS session's rotation, checked against THIS session's
    intrinsics (sha256, model, true decoded image size). Nothing is read from an earlier check. Written next to the run (never over the source).
    -> {'status': 'ok' | 'refused', 'doc', 'source'}."""
    t_wall = time.time()
    lim = RU.CHECK
    bi = board_inputs(base)
    cams = list(session['cameras'])
    miss = [c for c in CAMERAS if c not in cams]
    try:
        if miss:
            raise RU.ReuseError(f'這次錄影沒有 {miss} 相機的影像，沒有辦法檢查；請用兩支相機都錄到的影片，或重新做完整校正')
        intr = intrinsics_for(cfg, cams, session)
        rots = {c: session_rotation(session, c) for c in CAMERAS}
        src = RU.load_source(rel(source_path) if not Path(source_path).is_absolute() else Path(source_path), intr, rots, bi)
    except (RU.ReuseError, StageError) as e:
        return {'status': 'refused', 'source': None, 'doc': {'schema': EVAL_REUSE_SCHEMA, 'ticket': 'AIO-353', 'status': 'rejected', 'target_run': run.name, 'source_error': str(e),
                                                              'source_path': str(source_path), 'checked_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t_wall))}}
    results, target = {}, {}
    for c in CAMERAS:
        index, blob, rot = run / session['cameras'][c]['index'], ROOT / session['cameras'][c]['blob'], rots[c]
        rows = BD.frame_rows(index)
        t0 = rows[0]['t_wall_ns'] if rows else 0
        rows = [r for r in rows[:lim['max_frames']] if (r['t_wall_ns'] - t0) / 1e9 <= lim['max_seconds']]
        want = list(intr[c].record()['image_size'])
        size = {}

        def images(rows=rows, blob=blob, rot=rot, size=size, want=want):
            for r in rows:
                try:
                    img = BD.read_jpeg(blob, r, rot)
                except (BD.BoardError, OSError):
                    yield r, None
                    continue
                size.setdefault('seen', [int(img.shape[1]), int(img.shape[0])])
                if size['seen'] != want:
                    return        # a picture of another size than the intrinsics: no frame of it counts
                yield r, img
        res = RU.check_camera(c, images(), src['cameras'][c], intr[c].K, intr[c].D, bi['layout'], bi['T_base_board'])
        if size.get('seen') not in (None, want):
            res = {**res, 'verdict': 'reject', 'reason': f"image_size_mismatch: 錄影畫面 {size['seen']}（轉正後）與內參的影像尺寸 {want} 不同，不縮放、不接受"}
        results[c] = res
        target[c] = {'index': session['cameras'][c]['index'], 'index_sha256': S.sha(index), 'rotation_deg': rot, 'image_size_seen': size.get('seen'), 'image_size_intrinsics': want,
                     'frames_in_window': len(rows)}
    doc = {**RU.result_document(src, results, t_wall), 'schema': EVAL_REUSE_SCHEMA, 'ticket': 'AIO-353', 'target_run': run.name, 'target': target, 'source_path': src['path'],
           'claim': 'the saved calibration (source) was re-validated against the frames of THIS recording (target) by the short board consistency check inside the saved ROI. It is not a new '
                    'calibration and not a 5 cm measurement; without a tape-measure truth comparison the position stays unverified.'}
    return {'status': doc['status'] if doc['status'] == 'ok' else 'refused', 'doc': doc, 'source': src}


def frame_source(kind, used_seqs, preflight_seqs):
    """Where the calibration frames came from, and whether they are exactly the frames the preflight measured (AIO-348)."""
    return {'kind': kind, 'frames': len(used_seqs), 'seq_first_last': [used_seqs[0], used_seqs[-1]] if used_seqs else None, 'seqs': list(used_seqs),
            'equals_preflight_frame_seqs': list(used_seqs) == list(preflight_seqs)}


def write_board_init(folder, init):
    """Diagnostics of live_board_init: board_preflight.json + pictures, board_init.json (both results, kept apart) and the calibration overlays."""
    write_preflight(folder, init['preflight'], init['_aux'])
    bi = init['board']
    for c, a in init['_cal_aux'].items():
        if a is not None:
            name = f'board_candidates_{c}.jpg'
            BD.draw_candidates(a['image'], a['tags'], a['group'], bi['layout'], a['pose'], init['_intr'][c].K, init['_intr'][c].D, folder / name, diagnostic=init['calibration'][c]['status'] != 'ok')
            init['calibration'][c]['overlay'] = name
    S.wjson(folder / BOARD_INIT, {
        'schema': 'stage26-board-init/1', 'ticket': 'AIO-328', 'status': init['status'], 'head': ri.git('rev-parse', 'HEAD'),
        'claim': 'initialization of a live realtime session from the initial frames of this start: visibility preflight and the unchanged calibration gates, two separate '
                 'results. status ok = both passed for both cameras. Refused = no localization was started and the historical extrinsics were not used. '
                 'T_base_phone is still unverified against a 5 cm measurement; physical_stop=mock.',
        'preflight': {'status': init['preflight']['status'], 'measurement_sha256': init['preflight']['measurement_sha256'], 'file': BOARD_PREFLIGHT},
        'calibration_gates': {'params': BD.PARAMS, 'cameras': init['calibration'], 'evaluated': bool(init['calibration']),
                              'note': None if init['calibration'] else 'not evaluated: the visibility preflight was rejected'},
        'board_to_base': bi['source'], 'operator_text': init['operator_text']}, indent=1)


def do_realtime(cfg, run_name, urls, arm_cmd_args, duration_s=None, rehearsal=None, say=lambda m: print(m, file=sys.stderr, flush=True), extrinsics_ack=False, board_init=live_board_init, reuse_calibration=None, reuse_check=live_reuse_check, warning_fixture=None, warring_dir=None):
    """Records exactly like `record` / `rehearse` and, at the same time, follows the files: detection -> base_link tracking -> arm zone ->
    mock stop per frame. Outputs of the monitor go to <run>/realtime/ (a new directory). Nothing is sent to the arm.
    AIO-328: a live session (rehearsal None) starts only after the board initialization of THIS start passed for both cameras; a refusal writes the
    diagnostics into the run folder and nothing else (no recording, no realtime folder, no position, no stop event)."""
    base, tcfg, rt = cfg['_base'], cfg['time'], cfg.get('realtime')
    if not rt:
        _fail('config.realtime is missing')
    c18 = ri.load_config(rel(base['stage18_config']))
    if warning_fixture:      # AIO-358: naming a fixture file switches the warning release gate on (a path is never guessed); the file is only read
        rt = {**rt, 'warning': {**(rt.get('warning') or {'max_age_s': 1.0}), 'enabled': True}}
    RT.check_config(rt, [float(b) for b in c18['zone']['buffers_m']])
    warning = WARN.FixtureWarningReader(warning_fixture, rt['warning']['max_age_s']) if (rt.get('warning') or {}).get('enabled') else None
    if not urls:
        _fail('no phone stream address set')
    if rehearsal is None and extrinsics_ack:
        _fail('realtime refused: --historical-extrinsics is no longer accepted for a live session (AIO-328). The historical 1211 extrinsics are never a fallback: '
              'a live session starts only when the board is cleanly visible to both cameras in its initial frames and the calibration gates pass on them.')
    if rehearsal is None and ((out_root(cfg) / run_name).exists() or (rel(cfg['blob_root']).resolve() / run_name).exists()):
        _fail(f'run name already used, nothing overwritten: {run_name}')
    intr = intrinsics_for(cfg, list(CAMERAS))     # both cameras need a selected phone model, never a default
    infos = {c: i.camera_info() for c, i in intr.items()}
    R19 = S._load_module('stage19_risk_reevaluation', ROOT / 'pipeline' / 'stage19_risk_reevaluation.py')
    try:
        ext = R19.load_extrinsics(R19.load_config(rel(base['stage19_config'])))
    except R19.ReevalError as e:
        _fail(f'extrinsics rejected: {e}')
    init, reuse = None, None
    if reuse_calibration and rehearsal is not None:
        _fail('--reuse-calibration applies to a live session only')
    if rehearsal is None and reuse_calibration:
        say(f'沿用校正：{reuse_calibration}（不重做完整初始化；最多 {RU.CHECK["max_seconds"]:g} 秒／{RU.CHECK["max_frames"]} 幀的短檢查，只看校正框選內的板）…')
        reuse = reuse_check(cfg, run_name, urls, intr, base, reuse_calibration)
        say('\n'.join(reuse['operator_text']))
        if reuse['status'] != 'ok':
            folder = run_path(cfg, run_name, create=True)
            S.wjson(folder / REUSE_RESULT, reuse['doc'])
            _fail(f'realtime refused: the reused calibration did not pass the short check (see above). No localization was started, the historical extrinsics were NOT used, '
                  f'no position / stop event was written. Diagnostics: {folder / REUSE_RESULT}. Calibrate again and start with a new run name; every start is checked.')
        ext = {c: reuse['ext'][c] for c in CAMERAS}
    elif rehearsal is None:
        say(f"初始化：從兩支手機串流開頭收幀，直到 id 0–3 各累積 {BD.PREFLIGHT['min_qualified_per_id']} 個合格觀測（最多 {BD.PREFLIGHT['max_frames']} 幀、收幀逾時 {BD.PREFLIGHT['grab_timeout_s']:g} 秒；請保持畫面乾淨、手機與板不要動）…")
        init = board_init(cfg, run_name, urls, intr, base)
        say('\n'.join(init['operator_text']))
        if init['status'] != 'ok':
            folder = run_path(cfg, run_name, create=True)
            write_board_init(folder, init)
            _fail(f'realtime refused: the board initialization of this start did not pass (see above). No localization was started, the historical extrinsics were NOT used, '
                  f'no position / stop event was written. Diagnostics: {folder}. Fix the setup and start again with a new run name; every start is checked from scratch.')
        ext = {c: init['ext'][c] for c in CAMERAS}      # only the extrinsics of this start; the historical values are not kept for any camera
    cams = S.build_cameras(base, ext, infos)
    mdl = base['detection']['model']
    from ws_perception.detector import PersonDetector
    try:
        detector = PersonDetector(ROOT, mdl['weights_path'], mdl['confidence_threshold'], task=mdl['task'], device=cfg.get('detection_device') or mdl['device'])
    except Exception as e:
        _fail(f'model_unavailable: {e}')
    if detector.weights_sha256 != mdl['sha256']:
        _fail(f'model SHA mismatch: {detector.weights_sha256}')
    model = dz.parse_urdf(rel(c18['inputs']['urdf']))
    geoms = dz.load_collision_geometry(model)
    arm = StreamingArm(model, geoms, 30.0, rt['source_stale_s']) if arm_cmd_args else None
    try:
        hold_cfg = HOLD.check_params(rt.get('driver_absent_hold')) if arm is not None else None
    except ValueError as e:
        _fail(str(e))
    hold = HOLD.DriverAbsentHold(**hold_cfg) if hold_cfg else None
    if arm is None:
        say('沒有手臂來源：手臂姿態不可用，所有判斷都會是 unknown（不會是安全）。')
    pred_cfg = PRED.check_params(rt['predictive']) if rt.get('predictive') and rt['predictive'].get('enabled', True) else None
    predictor = (lambda tau, now: arm.predict(tau, now, pred_cfg)) if (pred_cfg and arm is not None) else None
    score_fn = (lambda xyz, speed, tau: live_score(arm, xyz, speed, c18, tau, tcfg)) if arm is not None else (lambda xyz, speed, tau: (None, 'arm_pose_unavailable'))
    run = out_root(cfg) / run_name
    blob_dir = rel(cfg['blob_root']).resolve() / run_name
    stop_ev, box = threading.Event(), {}
    meta = {'schema': RT.SCHEMA + '/meta', 'run': run_name, 'head': ri.git('rev-parse', 'HEAD'), 'claim': RT.CLAIM, 'physical_stop': 'mock', 'config_sha256': cfg['_sha256'],
            'source_sha256': {n: S.sha(ROOT / 'pipeline' / n) for n in ('stage20_realtime.py', 'stage20_sync_3d.py', 'stage20_live.py')}, 'rehearsal': rehearsal,
            'extrinsics': {'source': 'historical', 'config': base['stage19_config'], 'valid_for_this_run': False, 'acknowledged_by_operator': False,
                           'note': 'REHEARSAL: T_base_phone is the 1211 calibration that belongs to the replayed 1211 videos; not a new calibration'} if init is None and reuse is None else
                          {'source': 'reused_calibration', 'file': REUSE_RESULT, 'valid_for_this_run': True, 'calibration_source': reuse['doc']['source'],
                           'note': 'AIO-352: T_base_phone of both cameras is a saved, fully passed calibration, re-validated by a short board check (saved ROI) at this start; '
                                   'not a new calibration, unverified against a 5 cm measurement; the phones are assumed not to have moved since'} if reuse is not None else
                          {'source': 'board_init_of_this_start', 'file': BOARD_INIT, 'valid_for_this_run': True, 'preflight_measurement_sha256': init['preflight']['measurement_sha256'],
                           'note': 'AIO-328: T_base_phone of both cameras recomputed from the board in the initial frames of this start (visibility preflight passed, unchanged '
                                   'calibration gates passed); unverified against a 5 cm measurement; the phones are assumed not to move afterwards'},
            'assumptions': (['T_base_phone_historical_not_recomputed_from_this_run'] if init is None and reuse is None else
                                                      ['T_base_phone_from_a_reused_calibration_checked_at_start'] if reuse is not None else ['T_base_phone_from_the_initial_frames_of_this_start'])
                           + ['T_base_phone_unverified_5cm', 'phones_not_moved_since_calibration',
                              'frame_time_is_receive_time_capture_delay_unknown', 'arm_joint_names_joint_1_to_joint_6_assumed', 'arm_pose_held_from_newest_sample_up_to_stale_s']
                           + ([HOLD.ASSUMPTION] if hold is not None else []),
            'driver_absent_hold': hold_cfg}

    def follow():
        try:
            while not run.is_dir() or not all((run / f'{c}.frames.jsonl').is_file() for c in urls):     # the recorder creates them
                if stop_ev.is_set():
                    return
                time.sleep(0.05)
            if init is not None:
                write_board_init(run, init)
            if reuse is not None:
                S.wjson(run / REUSE_RESULT, reuse['doc'])
            try:      # AIO-370: single-phone floor rule; no usable plane = the rule is off for this run (unknown as before), said aloud
                floor_single, floor_info = FS.build(rt.get('single_view_floor'), cams, ROOT)
            except FS.FloorError as e:
                _fail(str(e))
            meta['single_view_floor'] = floor_info if floor_single is None else floor_single.public()
            if floor_single is not None:
                meta['assumptions'] += FS.ASSUMPTIONS
                say('單機地板判定：啟用（只判「夠遠」；地板為估計值 ' + '、'.join(f"{c} z={v['z_at_base_origin_m']:.3f} m" for c, v in floor_single.planes.items())
                    + f"；保守距離 > {floor_single.p['clear_distance_m']} m 才不算有人；候選門檻，未量測）。")
            elif floor_info.get('status') != 'off':
                say(f"單機地板判定：未啟用（{floor_info.get('reason')}）；只有一支手機看到的人照舊視為有人。")
            mon = RT.RealtimeMonitor(cams, base, c18, score_fn, rt, cameras=tuple(urls), out_dir=run / 'realtime', planes=S.floor_planes_in_base(base), floor_single=floor_single,
                                     arm_fresh_fn=(lambda now: arm.is_fresh(now)) if arm is not None else (lambda now: False),
                                     predictor=predictor, warning=warning,
                                     warring=None if not warring_dir else WW.WarringWriter(warring_dir, max_input_age_s=rt['source_stale_s']))
            S.wjson(run / 'realtime' / 'realtime_meta.json', meta)
            try:      # AIO-370: what the display-only overlay / saved videos need to draw base_link points into the pictures; never read back into a decision
                S.wjson(run / 'realtime' / 'overlay_cams.json', {'note': 'display only (AIO-370 overlay / videos)', 'urdf': str(rel(c18['inputs']['urdf'])),
                                                                'cameras': {c: {'K': cams[c].K.tolist(), 'D': cams[c].D.tolist(), 'T_base_phone': cams[c].T_frame_cam.tolist(),
                                                                                'size': list(cams[c].size)} for c in urls}})
            except Exception:      # noqa: BLE001  display only
                pass
            feeder = RealtimeFeeder(cfg, run, cams, mon, arm, detector, tuple(urls), blob_dir, say, {} if rehearsal else OR.camera_rotations(cfg, list(urls)), hold=hold)
            box['summary'] = feeder.run_until(stop_ev)
            box['skipped'] = dict(feeder.skipped)
        except BaseException as e:      # noqa: BLE001  the recorder thread must still end cleanly
            box['error'] = e

    th = threading.Thread(target=follow, daemon=True)
    th.start()
    old_flush, psr.FLUSH_INTERVAL_S = psr.FLUSH_INTERVAL_S, 0.0      # the follower must see every frame at once
    try:
        rc = do_record(cfg, run_name, urls, arm_cmd_args, duration_s, rehearsal, say)
    finally:
        psr.FLUSH_INTERVAL_S = old_flush
        stop_ev.set()
        th.join(timeout=300)
    if 'error' in box:
        raise box['error']
    summ = box.get('summary')
    if summ is None:
        _fail('the realtime follower produced no summary (the recorder ended before the first frame)')
    summ['feeder_skipped'] = box.get('skipped')
    if hold is not None:
        summ['arm_hold'] = {'assumption': HOLD.ASSUMPTION, **hold_cfg, 'held_samples': (box.get('skipped') or {}).get('arm_pose_held_driver_absent', 0),
                            'events': [{'t': t, 'event': n, 'detail': d} for t, n, d in hold.events]}
    S.wjson(run / 'realtime' / 'realtime_summary.json', summ)
    say(json.dumps({k: summ[k] for k in ('final_status', 'final_reasons', 'stop_events', 'first_stop_before_source_end', 'counts')}, ensure_ascii=False, indent=1))
    say(f'輸出：{run / "realtime"}（停止只有 mock 事件：stop_events.jsonl；逐階段耗時：timings.jsonl）')
    return rc


def cmd_realtime(cfg, a):
    return do_realtime(cfg, a.run, phone_urls(cfg), arm_args(cfg), a.duration, extrinsics_ack=a.historical_extrinsics, reuse_calibration=getattr(a, 'reuse_calibration', None),
                       warning_fixture=getattr(a, 'warning_fixture', None), warring_dir=getattr(a, 'warring_dir', None))


def cmd_rt_rehearse(cfg, a):
    base, rh = cfg['_base'], cfg['rehearsal']
    videos = {}
    for c in CAMERAS:
        p = rel(base['cameras'][c]['video'])
        if not p.is_file():
            _fail(f'rehearsal video missing: {p}')
        videos[c] = p
    duration = a.duration or rh['duration_s']
    fake = f"{shlex.quote(sys.executable)} -I {shlex.quote(str(Path(__file__).resolve()))} --config {shlex.quote(str(Path(a.config).resolve()))} fake-arm --rate {rh['arm_rate_hz']} --clock-offset-s {rh['arm_clock_offset_s']}"
    rtc = rh.get('round_trip') or {}
    scenario = None
    if getattr(a, 'scenario', False):      # a person enters / leaves on a schedule; the simulated arm reaches towards that person and freezes while the mock stop is asserted
        if not rtc:
            _fail('config.rehearsal.round_trip is missing')
        scenario = {k: rtc[k] for k in ('present_media_s', 'absent_media_s', 'windows_s')}
        run = out_root(cfg) / a.run
        fake += (f" --stop-file {shlex.quote(str(run / 'realtime' / 'stop_events.jsonl'))} --arm-log-dir {shlex.quote(str(run))}"
                 f" --amplitude-rad {rtc['amplitude_rad']} --period-s {rtc['period_s']}"
                 + (f" --reach-json {shlex.quote(json.dumps(rtc['reach_offsets_rad']))}" if rtc.get('reach_offsets_rad') else ''))
    with ReplayServer(videos, rh['start_s'], rh['fps'], rh.get('phase'), rh.get('delay_s'), scenario=scenario) as srv:
        return do_realtime(cfg, a.run, {c: srv.url(c) for c in CAMERAS}, ['--source-cmd', fake], duration, warring_dir=getattr(a, 'warring_dir', None),
                           rehearsal={'note': 'REHEARSAL: the 1211 videos replayed as live streams and a simulated arm; not a measurement of the site',
                                      'videos_sha256': {c: base['cameras'][c]['video_sha256'] for c in CAMERAS}, **rh})


def cmd_rt_roundtrip(cfg, a):
    """AIO-309: the whole entry on a rehearsal copy. The 1211 frames of one scene (person present / person absent) are replayed as live streams
    on a schedule (SYNTHETIC person), detection -> base_link track -> arm zone -> mock stop run per frame, and a simulated arm moves back and forth by
    run phase, freezes while the mock stop is asserted and continues from the paused pose. Writes round_trip_report.json / .md."""
    base, rh = cfg['_base'], cfg['rehearsal']
    rtc = rh.get('round_trip')
    if not rtc:
        _fail('config.rehearsal.round_trip is missing')
    videos = {}
    for c in CAMERAS:
        p = rel(base['cameras'][c]['video'])
        if not p.is_file():
            _fail(f'rehearsal video missing: {p}')
        videos[c] = p
    duration = a.duration or rtc['duration_s']
    run = out_root(cfg) / a.run
    c18 = ri.load_config(rel(base['stage18_config']))
    stop_file = run / 'realtime' / 'stop_events.jsonl'
    fake = (f"{shlex.quote(sys.executable)} -I {shlex.quote(str(Path(__file__).resolve()))} --config {shlex.quote(str(Path(a.config).resolve()))} fake-arm --rate {rh['arm_rate_hz']} "
            f"--clock-offset-s {rh['arm_clock_offset_s']} --stop-file {shlex.quote(str(stop_file))} --arm-log-dir {shlex.quote(str(run))} "
            f"--amplitude-rad {rtc['amplitude_rad']} --period-s {rtc['period_s']}" + (f" --reach-json {shlex.quote(json.dumps(rtc['reach_offsets_rad']))}" if rtc.get('reach_offsets_rad') else ''))
    scenario = {k: rtc[k] for k in ('present_media_s', 'absent_media_s', 'windows_s')}
    with ReplayServer(videos, rh['start_s'], rh['fps'], rh.get('phase'), rh.get('delay_s'), scenario=scenario) as srv:
        rc = do_realtime(cfg, a.run, {c: srv.url(c) for c in CAMERAS}, ['--source-cmd', fake], duration,
                         rehearsal={'kind': 'round_trip', 'note': 'REHEARSAL (AIO-309 round trip): 1211 frames replayed as live streams, SYNTHETIC person (a still image that appears and disappears on a schedule), simulated reciprocating arm; not a measurement of the site',
                                    'videos_sha256': {c: base['cameras'][c]['video_sha256'] for c in CAMERAS}, 'round_trip': rtc, **{k: v for k, v in rh.items() if k != 'round_trip'}})
        t0_wall_ns = srv.t0_wall_ns
    if t0_wall_ns is None or not (run / 'realtime').is_dir():
        _fail('the replay never started: no round trip report')
    S.wjson(run / 'synthetic_truth.json', {'kind': 'synthetic', 't0_wall_ns': t0_wall_ns, 'windows_s': rtc['windows_s'], 'present_media_s': rtc['present_media_s'],
                                          'absent_media_s': rtc['absent_media_s'], 'person_hip_base_m': rtc['person_hip_base_m'], 'person_hip_source': rtc['person_hip_source'],
                                          'stop_buffer_m': cfg['realtime']['stop_buffer_m'], 'lost_inside_hold_s': cfg['realtime']['lost_inside_hold_s'],
                                          'note': 'ground truth of the synthetic person: the person image is shown only inside windows_s (seconds after t0_wall_ns on the wall clock of this machine)'})
    model = dz.parse_urdf(rel(c18['inputs']['urdf']))
    geoms = dz.load_collision_geometry(model)
    p = np.asarray(rtc['person_hip_base_m'], float)
    buf = float(cfg['realtime']['stop_buffer_m'])

    def overlap(q):
        poses = dz.forward_kinematics(model, q)
        for g in geoms:
            o = dz.obb_in_base(poses, g)
            local = np.asarray(o['axes'], float) @ (p - np.asarray(o['center_m'], float))
            if float(np.linalg.norm(np.maximum(np.abs(local) - np.asarray(g['obb_half_extents_m'], float), 0.0))) <= buf + 1e-9:
                return True
        return False

    rep = RR.write_report(run, overlap)
    say = lambda m: print(m, file=sys.stderr, flush=True)      # noqa: E731
    say(json.dumps({k: rep[k] for k in ('cycles_planned', 'cycles_with_stop', 'cycles_with_freeze', 'cycles_with_resume')} | {'latency_ms': rep['latency_ms']}, ensure_ascii=False, indent=1))
    say(f'報告：{run / "round_trip_report.md"}')
    return rc


# =============================================================== evaluate
def scale_detection(d, k):
    if k == 1.0:
        return
    d['bbox_xyxy'] = [v * k for v in d['bbox_xyxy']]
    for p in d['keypoints']:
        if p is not None:
            p['x'], p['y'] = p['x'] * k, p['y'] * k


BOARD_POSE = 'board_pose.json'
HISTORICAL_SOURCE = 'historical_1211_extrinsics (configs/stage19_risk_reevaluation.json); NOT recomputed from this run: run the calibrate step'


BOARD_PREFLIGHT = 'board_preflight.json'
BOARD_INIT = 'board_init.json'


def _archive(path):
    """An existing file gets a UTC time stamp in its name: an earlier version is never overwritten, even within the same second."""
    if not path.is_file():
        return
    stamp, n = time.strftime('%Y%m%dT%H%M%S', time.gmtime()), 0
    while (path.parent / f'{path.stem}.{stamp}{f"-{n}" if n else ""}{path.suffix}').exists():
        n += 1
    path.rename(path.parent / f'{path.stem}.{stamp}{f"-{n}" if n else ""}{path.suffix}')


def finish_preflight(per, run_name, source):
    """BD.preflight verdict + what it was measured on. measurement_sha256 identifies this exact measurement (frames, states, sizes, limits)."""
    doc = BD.preflight(per)
    core = {'thresholds': doc['thresholds'], 'source': source, 'cameras': {c: {k: v[k] for k in ('status', 'reasons', 'per_frame')} for c, v in doc['cameras'].items()}}
    doc.update(run=run_name, ticket='AIO-328', head=ri.git('rev-parse', 'HEAD'), source=source,
               measurement_sha256=hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest())
    doc['operator_text'] = BD.preflight_lines(doc)
    return doc


def write_preflight(folder, doc, aux):
    """<folder>/board_preflight.json (an earlier, different measurement is archived, never overwritten) and one diagnostic picture per camera."""
    f = folder / BOARD_PREFLIGHT
    for c, a in aux.items():
        if a is not None:
            name = f'board_preflight_{c}.jpg'
            BD.draw_preflight(a['image'], a['tags'], c, doc['cameras'][c]['status'], doc['cameras'][c]['reasons'], folder / name, roi=a.get('roi'), outside=a.get('outside') or ())
            doc['cameras'][c]['overlay'] = name
    try:
        same = f.is_file() and json.loads(f.read_text(encoding='utf-8')).get('measurement_sha256') == doc['measurement_sha256']
    except ValueError:
        same = False
    if not same:
        _archive(f)
        S.wjson(f, doc, indent=1)


def saved_rois(run):
    """AIO-337: {camera: [x, y, w, h]} = the ROI the operator gave to the last calibrate of each camera of this run (board_pose.json 'selection').
    Only the operator's input is read back, never a result."""
    f = run / BOARD_POSE
    try:
        cams = (json.loads(f.read_text(encoding='utf-8')) if f.is_file() else {}).get('cameras') or {}
    except ValueError:
        return {}
    return {c: list(r['selection']['roi']) for c, r in cams.items() if isinstance(r, dict) and (r.get('selection') or {}).get('roi')}


def board_preflight(run, session, write=True, rois=None):
    """AIO-328: visibility of the board in the FIRST consecutive recorded frames of both cameras of this run, measured again on every call
    (nothing is read back from an earlier result). -> the preflight document; with write=True also <run>/board_preflight.json + pictures.
    rois (AIO-337, Owner 2026-12-14): {camera: [x, y, w, h]} the operator drew; that camera's checks then use only the tags inside it. The ROI is part
    of the measured inputs, so measurement_sha256 only matches a preflight made with the same ROI."""
    per, aux, inputs, todo, rois = {}, {}, {}, {}, dict(rois or {})
    for c in BD.PREFLIGHT_CAMERAS:
        if c not in session['cameras']:
            continue
        index, blob, rot = run / session['cameras'][c]['index'], ROOT / session['cameras'][c]['blob'], session_rotation(session, c)
        if not index.is_file() or not blob.is_file():
            per[c] = BD.camera_not_available(c, f'這支相機的錄影檔不存在（{index.name if not index.is_file() else blob.name}）：沒有初始影格可以檢查')
            inputs[c] = {'index': session['cameras'][c]['index'], 'index_sha256': None, 'blob': str(session['cameras'][c]['blob']), 'rotation_deg': rot, 'frame_seqs': []}
            continue
        rows = BD.frame_rows(index)       # AIO-348: taken lazily from the start; preflight_camera stops at the target / max_frames and reports the seqs it used

        def images(rows=rows, blob=blob, rot=rot):
            for r in rows:
                try:
                    yield r, BD.read_jpeg(blob, r, rot)
                except (BD.BoardError, OSError):
                    yield r, None
        todo[c] = images
        inputs[c] = {'index': session['cameras'][c]['index'], 'index_sha256': S.sha(index), 'blob': str(session['cameras'][c]['blob']), 'rotation_deg': rot,
                     'frames_in_index': len(rows), 'frame_seqs': None, **({'roi_xywh': list(rois[c])} if rois.get(c) else {})}
    with ThreadPoolExecutor(max_workers=2) as ex:      # both cameras at once (full-frame multi-scale detection)
        futs = {c: ex.submit(BD.preflight_camera, c, fn(), roi=rois.get(c)) for c, fn in todo.items()}
        for c, f in futs.items():
            per[c], aux[c] = f.result()
            inputs[c]['frame_seqs'] = per[c]['measured']['frame_seqs']
    doc = finish_preflight(per, run.name, {'kind': 'recorded_initial_frames', 'inputs': inputs})
    if write:
        write_preflight(run, doc, aux)
    return doc


def cmd_preflight(cfg, a):
    run = run_path(cfg, a.run)
    try:
        rois = {**saved_rois(run), **BD.parse_selector(getattr(a, 'roi', None) or [], BD.parse_roi, '--roi')}      # AIO-337: the ROI saved by calibrate, or given here
    except BD.BoardError as e:
        _fail(str(e))
    doc = board_preflight(run, load_session(run), rois=rois)
    ok = doc['status'] == 'pass'
    print('\n'.join(doc['operator_text']), file=sys.stdout if ok else sys.stderr)
    print(f'wrote {run / BOARD_PREFLIGHT}')
    return 0 if ok else 2


def require_board_init(run, session, base, bp):
    """AIO-328: a LIVE recording is only evaluated when (1) the visibility preflight of its initial frames passes for both cameras, measured now,
    and (2) both cameras have a calibration of THIS run that passed the unchanged gates and was made under that same preflight measurement.
    There is no fallback to the historical extrinsics and no reuse of an earlier success. A rehearsal replays the 1211 videos on purpose and is exempt."""
    if session.get('rehearsal'):
        return
    pf = board_preflight(run, session, rois=saved_rois(run))      # AIO-337: with the ROI the operator gave to calibrate (the calibration was bound to that measurement)
    if pf['status'] != 'pass':
        _fail('evaluate refused: the board visibility preflight of this run did not pass, so no localization is started and the historical extrinsics are NOT used '
              '(no position, no alert is written).\n' + '\n'.join(pf['operator_text']) + f'\ndetails: {run / BOARD_PREFLIGHT}')
    f = run / BOARD_POSE
    doc = json.loads(f.read_text(encoding='utf-8')) if f.is_file() else {}
    bound = (doc.get('preflight') or {})
    if not f.is_file() or bound.get('status') != 'pass' or bound.get('measurement_sha256') != pf['measurement_sha256']:
        _fail('evaluate refused: the board visibility preflight passes, but this run has no calibration made under this preflight '
              f'({BOARD_POSE} is missing, older than the preflight, or was made while the preflight was rejected). An earlier result is not reused and the historical '
              f'extrinsics are NOT used: run the calibrate step again (tools/stage20.sh calibrate {run.name}).')
    missing = [c for c in CAMERAS if c not in bp]
    if missing:
        why = '; '.join(f"{c}: {(doc.get('cameras', {}).get(c) or {}).get('status', 'not calibrated')} - {(doc.get('cameras', {}).get(c) or {}).get('reason')}" for c in missing)
        _fail('evaluate refused: the board is visible (preflight passed) but the calibration of this run did not pass the unchanged quality gates for '
              f'{missing} ({why}). The historical extrinsics are NOT used and no position / alert is written; details in {BOARD_POSE}.')


def board_inputs(base):
    """T_base_board (never changed) and the board layout, from the same pinned board_to_base.json that the historical extrinsics chain uses."""
    R19 = S._load_module('stage19_risk_reevaluation', ROOT / 'pipeline' / 'stage19_risk_reevaluation.py')
    c19 = R19.load_config(rel(base['stage19_config']))
    p = rel(c19['extrinsics']['board_to_base'])
    if S.sha(p) != c19['extrinsics']['board_to_base_sha256']:
        _fail('board_to_base.json SHA mismatch')
    doc = json.loads(p.read_text(encoding='utf-8'))
    b = doc['board']
    if b.get('ids') != [[0, 1], [2, 3]] or b.get('family') != 'tag36h11' or any(v for r in b.get('tag_rotations_deg', [[1]]) for v in r):
        _fail('board definition is not the fixed 2x2 tag36h11 ids 0-3 board')
    T = np.array(doc['T_base_board'], float)
    return {'T_base_board': T, 'layout': BD.B16.board_layout(b['ids'], b['tag_size_m'], b['gap_x_m'], b['gap_y_m']),
            'source': {'path': str(p), 'sha256': S.sha(p)}, 'board': b}


def load_board_pose(run, session, base):
    """{camera: {'T': 4x4, 'info': {...}}} from <run>/board_pose.json, or {} when the run was not calibrated. A file that does not belong to this
    run (other intrinsics file, other board_to_base, not rigid) stops the step: no silent fallback to the historical extrinsics."""
    f = run / BOARD_POSE
    if not f.is_file():
        return {}
    doc = json.loads(f.read_text(encoding='utf-8'))
    if doc.get('schema') != BD.SCHEMA or doc.get('run') != run.name:
        _fail(f'{f.name}: wrong schema or belongs to another run')
    bi = board_inputs(base)
    if doc['board_to_base']['sha256'] != bi['source']['sha256'] or not np.allclose(doc['T_base_board'], bi['T_base_board']):
        _fail(f'{f.name}: board_to_base differs from the pinned one')
    out = {}
    for c, r in doc['cameras'].items():
        if r.get('status') != 'ok':
            continue
        want = (session.get('intrinsics') or {}).get(c)
        if not want or doc['intrinsics'].get(c, {}).get('sha256') != want['sha256']:
            _fail(f'{f.name}: {c} was calibrated with other intrinsics than this recording used')
        if r.get('rotation_deg', 0) != session_rotation(session, c):
            _fail(f'{f.name}: {c} was calibrated on pictures rotated {r.get("rotation_deg", 0)} deg, this recording uses {session_rotation(session, c)} deg: calibrate again')
        T = np.array(r['T_base_phone'], float)
        R = T[:3, :3]
        if T.shape != (4, 4) or not np.all(np.isfinite(T)) or np.abs(R @ R.T - np.eye(3)).max() > 1e-6 or abs(np.linalg.det(R) - 1) > 1e-6 or list(T[3]) != [0, 0, 0, 1]:
            _fail(f'{f.name}: {c} T_base_phone is not a rigid transform')
        out[c] = {'T': T, 'info': {'frame_seq': r['chosen']['seq'], 'ids': r['chosen']['solve']['ids_used'], 'mode': r['chosen']['selection_mode'],
                                   'rms_px': r['chosen']['solve']['rms_px'], 'max_corner_px': r['chosen']['solve'].get('max_corner_px'),
                                   'selection': r.get('selection')}}
    return out


def contradicted_historical(run, session, calibrated):
    """AIO-326: {camera: historical_board_check} for the recorded cameras that would be evaluated on the HISTORICAL extrinsics (not in
    `calibrated`) although the calibrate step measured that the board seen in this run is not where those extrinsics put it."""
    f = run / BOARD_POSE
    if not f.is_file():
        return {}
    cams = json.loads(f.read_text(encoding='utf-8')).get('cameras', {})
    return {c: cams[c]['historical_board_check'] for c in session['cameras']
            if c not in calibrated and ((cams.get(c) or {}).get('historical_board_check') or {}).get('verdict') == 'contradicted'}


def refuse_contradicted_historical(run, session, calibrated):
    """A live recording only, like the realtime step: a rehearsal replays the 1211 videos on purpose and its report says so."""
    if session.get('rehearsal'):
        return
    bad = contradicted_historical(run, session, calibrated)
    if bad:
        def px(v):
            return 'board behind the camera' if v is None else f'{v:.0f} px'
        _fail('evaluate refused: the historical 1211 extrinsics do not belong to this recording (the phone or the board has moved), and no calibration of this run passed the gates. '
              + '; '.join(f"{c}: the board is seen {px(k['median_px'])} (median of {k['corners']} corners in {k['frames']} frames) from where the historical T_base_phone puts it, "
                          f"limit {k['limits']['median_px']} px median / {k['limits']['p95_px']} px p95" for c, k in sorted(bad.items()))
              + f'. Positions and alerts computed with these extrinsics would be wrong, so none are written. Get a passing calibrate for {sorted(bad)} '
                '(all four tags larger / closer in the picture) or record again after calibrating; details in ' + BOARD_POSE)


def cmd_calibrate(cfg, a):
    base = cfg['_base']
    run = run_path(cfg, a.run)
    session = load_session(run)
    cams = [a.camera] if a.camera else [c for c in CAMERAS if c in session['cameras']]
    try:
        tags_sel = BD.parse_selector(a.tags, BD.parse_ids, '--tags')
        rois = BD.parse_selector(a.roi, BD.parse_roi, '--roi')
    except BD.BoardError as e:
        _fail(str(e))
    for c in list(tags_sel) + list(rois):
        if c not in cams:
            _fail(f'--tags / --roi given for {c}, which is not being calibrated ({cams})')
    if a.frames is not None and a.frames < 1:
        _fail('--frames must be >= 1')
    infos = intrinsics_for(cfg, cams, session)
    bi = board_inputs(base)
    saved_roi = saved_rois(run)

    def roi_of(c):      # AIO-337: the ROI this call's calibration of c uses (explicit, or the saved selection when none is given); other cameras: their saved one
        if rois.get(c) is not None:
            return rois[c]
        return None if (c in cams and tags_sel.get(c) is not None) else saved_roi.get(c)
    pf = board_preflight(run, session, rois={c: roi_of(c) for c in BD.PREFLIGHT_CAMERAS if roi_of(c) is not None})      # AIO-328: measured again on every call, both cameras, full frame; AIO-337: checked inside the operator ROI
    pf_ok = pf['status'] == 'pass'
    print('\n'.join(pf['operator_text']), file=sys.stdout if pf_ok else sys.stderr)
    prev_f = run / BOARD_POSE
    prev = json.loads(prev_f.read_text(encoding='utf-8')) if prev_f.is_file() else None
    R19 = S._load_module('stage19_risk_reevaluation', ROOT / 'pipeline' / 'stage19_risk_reevaluation.py')
    hist = R19.load_extrinsics(R19.load_config(rel(base['stage19_config'])))
    doc = {'schema': BD.SCHEMA, 'run': run.name, 'head': ri.git('rev-parse', 'HEAD'), 'ticket': 'AIO-303',
           'claim': 'T_base_phone recomputed from the board tags in this run\'s frames; still unverified against a 5 cm measurement; T_base_board and the intrinsics are unchanged inputs',
           'board_to_base': bi['source'], 'T_base_board': bi['T_base_board'].tolist(), 'params': BD.PARAMS,
           'intrinsics': {c: session['intrinsics'][c] for c in session['intrinsics']}, 'cameras': dict((prev or {}).get('cameras', {})),
           'preflight': {'status': pf['status'], 'measurement_sha256': pf['measurement_sha256'], 'file': BOARD_PREFLIGHT,
                         'note': 'AIO-328: the visibility preflight is a separate result. evaluate uses a calibration only when this status is pass and the '
                                 'preflight it measures itself has the same measurement_sha256. AIO-337 (Owner, 2026-12-14): for a camera with an operator --roi the preflight '
                                 'checks only the tags inside it (the ROI is part of the measurement); --tags never changes the preflight.'}}
    rc = 0
    for c in cams:
        info = infos[c]
        err = size_rule(OR.rotated_size(session['cameras'][c]['summary']['image_size'], session_rotation(session, c)), list(info.size))[1]
        if err:
            _fail(f'{c}: {err}')
        sel = {'tags': tags_sel.get(c), 'roi': rois.get(c)}
        reused = False
        saved = ((prev or {}).get('cameras', {}).get(c) or {}).get('selection') or {}
        if sel['tags'] is None and sel['roi'] is None and (saved.get('tags') is not None or saved.get('roi') is not None):
            sel, reused = prev['cameras'][c]['selection'], True
            print(f'{c}: reusing the selection saved in {BOARD_POSE}: {sel}', file=sys.stderr)
        index = run / session['cameras'][c]['index']
        blob = ROOT / session['cameras'][c]['blob']
        all_rows = BD.frame_rows(index)
        pf_cam = pf['cameras'].get(c) or {}
        if a.frames is None and pf_cam.get('status') == 'pass':      # AIO-348: the calibration uses exactly the frames this call's preflight received
            want = pf_cam['measured']['frame_seqs']
            by_seq = {r['seq']: r for r in all_rows}
            rows, src = [by_seq[q] for q in want], 'preflight_received_frames'
        elif a.frames is None:
            rows, src = BD.pick_rows(all_rows, BD.DEFAULT_FRAMES), 'spread_default (this camera did not pass the preflight: diagnostic)'
        else:
            rows, src = BD.pick_rows(all_rows, a.frames), 'spread_explicit_--frames'
        frames = [(r, BD.read_jpeg(blob, r, session_rotation(session, c))) for r in rows]
        res, aux = BD.calibrate_camera(c, frames, info.K, info.D, bi['layout'], bi['T_base_board'], sel['tags'], sel['roi'], hist[c])
        res['frame_source'] = frame_source(src, [r['seq'] for r in rows], (pf_cam.get('measured') or {}).get('frame_seqs') or [])
        res['selection'] = {'tags': sel['tags'], 'roi': sel['roi'], 'reused_from_saved': reused, 'given': 'explicit' if (sel['tags'] or sel['roi']) else 'none (auto only when a single candidate exists)'}
        res['blob_sha256_note'] = 'frames read from ' + str(blob.relative_to(ROOT)) if blob.is_relative_to(ROOT) else str(blob)
        res['intrinsics'] = session['intrinsics'][c]
        res['rotation_deg'] = session_rotation(session, c)
        img_path = run / f'board_candidates_{c}.jpg'
        if aux is not None:
            BD.draw_candidates(aux['image'], aux['tags'], aux['group'], bi['layout'], aux['pose'], info.K, info.D, img_path, diagnostic=res['status'] != 'ok')
            res['overlay'] = img_path.name
        else:
            seq = res.get('example_seq', rows[0]['seq'])
            row = next(r for r in rows if r['seq'] == seq)
            im = next(i for r, i in frames if r['seq'] == seq)
            BD.draw_candidates(im, BD.detect_all(im), None, bi['layout'], None, info.K, info.D, img_path)
            res['overlay'] = img_path.name
        doc['cameras'][c] = res
        ps = res.get('physical_selection')
        if ps:      # AIO-344: both IPPE branches with the upright test, whatever the verdict
            for br in ps['branches']:
                print(f"{c}:   IPPE branch {br['index']}: rms {br.get('rms_px', float('nan')):.2f}px  camera+y.base+z {br.get('cam_y_dot_base_z', float('nan')):+.3f}  "
                      f"phone {[round(v, 3) for v in br.get('phone_position_base_m', [])]}  {'UPRIGHT' if br['upright'] else 'mirror'}{'  <- selected' if br['selected'] else ''}", file=sys.stderr)
            print(f"{c}:   {ps['basis']}", file=sys.stderr)
        ok = res['status'] == 'ok'
        rc = rc or (0 if ok else 2)
        if ok:
            ch = res['chosen']
            print(f"{c}: OK  frame seq {ch['seq']}  mode {ch['selection_mode']}  tags {ch['solve']['ids_used']}  rms {ch['solve']['rms_px']:.2f}px  max corner {ch['solve']['max_corner_px']:.2f}px  "
                  f"position_base_m {[round(v, 3) for v in res['position_base_m']]}  vs historical: {res['vs_historical_T_base_phone']['translation_m']:.3f} m / {res['vs_historical_T_base_phone']['rotation_deg']:.1f} deg")
            for e in ch['excluded']:
                print(f"{c}:   excluded id {e['id']} at {e['centre_px']}: {e['why']}")
        else:
            print(f"{c}: {res['status'].upper()}  {res['reason']}", file=sys.stderr)
            print(f"{c}:   frames examined {res['frames_examined']}, accepted by the per-frame gates {res['frames_accepted']}, kept by the consensus {res['frames_kept']} "
                  f"(need >= {BD.PARAMS['min_accepted_frames']}); not used by evaluate" + ('; candidate pose is a diagnostic only' if res.get('candidate_diagnostic') else ''), file=sys.stderr)
            hk = res.get('historical_board_check') or {}
            if hk.get('verdict') == 'contradicted':
                print(f"{c}:   the historical extrinsics are CONTRADICTED by this run: the board is seen "
                      + ('behind the camera of' if hk['median_px'] is None else f"{hk['median_px']:.0f} px (median, {hk['corners']} corners in {hk['frames']} frames) from")
                      + f" where they put it (limit {hk['limits']['median_px']} px)"
                      + (': a rehearsal, evaluate still runs' if session.get('rehearsal') else ': evaluate will refuse this camera until a calibrate passes'), file=sys.stderr)
            if res.get('tags_detected_in_frames'):
                td = res['tags_detected_in_frames']
                print(f"{c}:   full-frame detector: {td['total_tags']} tags in {td['frames_with_any_tag']}/{res['frames_examined']} frames; the full-frame (no --roi) path"
                      + (f"; crop re-detection probe (diagnostic, not a pose) in the ROI: ids {res['roi_probe_diagnostic']['ids']} per scale {res['roi_probe_diagnostic']['by_scale']}" if res.get('roi_probe_diagnostic') else ''), file=sys.stderr)
            for k in res.get('candidates') or []:
                print(f"{c}:   candidate {k['candidate']}: ids {k['ids']} centre {k['centre_px']} bbox {k['bbox_xywh_px']} tag side {k['tag_side_px']}", file=sys.stderr)
            if res['status'] == 'ambiguous':
                print(f"{c}:   choose one: tools/stage20.sh calibrate {run.name} --roi {c}=x,y,w,h  (around the real board) and / or --tags {c}=0,1,2,3", file=sys.stderr)
    _archive(prev_f)
    S.wjson(prev_f, doc, indent=1)
    live = not session.get('rehearsal')
    print(f'wrote {prev_f}' + ('' if rc == 0 else ' (failed cameras are listed in it; '
                                + ('evaluate refuses this live run until BOTH cameras pass: the historical extrinsics are not a fallback)' if live else 'a rehearsal: they keep the historical extrinsics)')))
    if not pf_ok:
        print('board visibility preflight: REJECTED (see above). ' + ('The calibration results of this call are a DIAGNOSTIC for adjusting the setup only: evaluate refuses this run '
              'until the preflight passes (a --roi around the real board keeps the tags outside it out of the check; --tags does not).' if live else 'A rehearsal: informational, evaluate still runs.'), file=sys.stderr)
        if live:
            rc = rc or 2
    return rc



def evaluate(cfg, run, reuse_source=None):
    base, tcfg = cfg['_base'], cfg['time']
    session = load_session(run)
    c18 = ri.load_config(rel(base['stage18_config']))
    R19 = S._load_module('stage19_risk_reevaluation', ROOT / 'pipeline' / 'stage19_risk_reevaluation.py')
    try:
        ext = R19.load_extrinsics(R19.load_config(rel(base['stage19_config'])))
    except R19.ReevalError as e:
        _fail(f'extrinsics rejected: {e}')
    reuse = None
    if reuse_source:       # AIO-353: the calibration of another run, re-validated on THIS recording; there is no fallback to anything else
        if session.get('rehearsal'):
            _fail('evaluate refused: --reuse-calibration applies to a live recording only (a rehearsal replays the 1211 videos)')
        reuse = recording_reuse_check(cfg, run, session, base, reuse_source)
        _archive(run / EVAL_REUSE)
        S.wjson(run / EVAL_REUSE, reuse['doc'], indent=1)
        if reuse['status'] != 'ok':
            why = reuse['doc'].get('source_error') or '; '.join(f"{c}: {r['verdict']} {r.get('reason') or ''}" for c, r in reuse['doc']['check'].items())
            _fail(f"evaluate refused: the reused calibration {reuse_source} does not fit this recording ({why}). The historical extrinsics are NOT used and no position / alert is written. "
                  f'Calibrate this run (tools/stage20.sh calibrate {run.name}) or choose another source. Details: {run / EVAL_REUSE}')
        bp = {c: {'T': reuse['source']['cameras'][c]['T_base_phone'], 'info': {'source': REUSED_SOURCE, 'reuse_file': EVAL_REUSE, 'source_path': reuse['source']['path'],
                                                                                'source_sha256': reuse['source']['sha256'], 'source_run': reuse['source']['run'],
                                                                                'calibrated_at': reuse['source']['calibrated_at'], 'target_run': run.name,
                                                                                'source_rms_px': reuse['source']['cameras'][c]['rms_px'], 'roi': reuse['source']['cameras'][c]['roi'],
                                                                                'check': {k: reuse['doc']['check'][c].get(k) for k in ('verdict', 'qualified_frames', 'frames_examined', 'seconds')},
                                                                                'check_median_px': reuse['doc']['check'][c]['board_check']['median_px'],
                                                                                'check_p95_px': reuse['doc']['check'][c]['board_check']['p95_px']}} for c in CAMERAS}
    else:
        bp = load_board_pose(run, session, base)
        refuse_contradicted_historical(run, session, bp)      # AIO-326: read-only, the more specific message first
        require_board_init(run, session, base, bp)      # AIO-328: live run = preflight pass + both cameras calibrated on this run, or nothing at all
    ext = dict(ext)
    for c, v in bp.items():
        ext[c] = v['T']
    calibration = {c: (({'source': 'board_pose.json (recomputed from this run)', **bp[c]['info']} if reuse is None else dict(bp[c]['info'])) if c in bp else {'source': HISTORICAL_SOURCE}) for c in CAMERAS}
    if reuse is None and (run / BOARD_POSE).is_file():      # AIO-326: what the calibrate step measured about the historical extrinsics of a camera that still uses them
        bdoc = json.loads((run / BOARD_POSE).read_text(encoding='utf-8')).get('cameras', {})
        for c in CAMERAS:
            hk = (bdoc.get(c) or {}).get('historical_board_check')
            if c not in bp and hk:
                calibration[c]['historical_board_check'] = {k: hk.get(k) for k in ('verdict', 'frames', 'corners', 'median_px', 'p95_px', 'limits')}
    infos = {c: i.camera_info() for c, i in intrinsics_for(cfg, list(session['cameras']), session).items()}
    for c in CAMERAS:       # a camera that was not recorded still needs a model for its pose; it must be a usable selected one, never a default
        if c not in infos:
            infos[c] = intrinsics_for(cfg, [c])[c].camera_info()
    cams = S.build_cameras(base, ext, infos)
    rg, acfg = c18['real_guard'], base['association']
    assumptions = ['T_base_phone_unverified_5cm', 'phones_not_moved_since_calibration', 'frame_time_is_receive_time_capture_delay_unknown']
    assumptions += [f'T_base_phone_{c}_historical_not_recomputed_from_this_run' for c in CAMERAS if c not in bp]
    if reuse is not None:
        assumptions.append('T_base_phone_reused_calibration_checked_on_this_recording_not_a_new_calibration')
    samples, scales = {c: [] for c in CAMERAS}, {}
    for c in session['cameras']:
        f = run / f'detections_{c}.json'
        if not f.is_file():
            _fail(f'{f.name} missing: run the detect step for {c} first')
        doc = json.loads(f.read_text(encoding='utf-8'))
        if doc['model_sha256'] != base['detection']['model']['sha256']:
            _fail(f'{f.name}: model SHA does not match the config')
        if doc.get('rotation_deg', 0) != session_rotation(session, c):
            _fail(f'{f.name}: detected on pictures rotated {doc.get("rotation_deg", 0)} deg, this recording uses {session_rotation(session, c)} deg: run the detect step again')
        for s in doc['samples']:
            k, err = size_rule(s['image_size'], cams[c].size)
            if err:
                _fail(f'{c}: {err}')
            scales[c] = k
            for d in s['dets']:
                if len(d['keypoints']) != 17:
                    _fail(f'{c}: expected 17 keypoints')
                scale_detection(d, k)
            s['tau'] = s['t']
        samples[c] = doc['samples']
        S.assign_ids(samples[c], c, base['detection']['pairing'])
        for s in samples[c]:
            for d in s['dets']:
                d['hh'] = S.head_hip(d['keypoints'], rg)
                d['mid'] = S.midpoints(d['keypoints'], acfg['min_keypoint_confidence'])
    if any(abs(k - 1.0) > 1e-9 for k in scales.values()):
        assumptions.append('stream_pixels_scaled_to_calibration_size_same_field_of_view_assumed')
    by_k = {c: {s['k']: s for s in samples[c]} for c in CAMERAS}
    frames, pair_dt = [], []
    for k in sorted(set(by_k['left']) | set(by_k['right'])):
        sl, sr = by_k['left'].get(k), by_k['right'].get(k)
        if sl is not None and sr is not None and abs(sl['tau'] - sr['tau']) > tcfg['pair_tolerance_s']:
            frames += [{'tau': sl['tau'], 'left': sl, 'right': None}, {'tau': sr['tau'], 'left': None, 'right': sr}]
            continue
        if sl is not None and sr is not None:
            pair_dt.append(sl['tau'] - sr['tau'])
        frames.append({'tau': (sr or sl)['tau'], 'left': sl, 'right': sr})
    frames.sort(key=lambda f: f['tau'])

    model = dz.parse_urdf(rel(c18['inputs']['urdf']))
    geoms = dz.load_collision_geometry(model)
    arm = arm_doc = zone = None
    if session.get('arm') and (run / session['arm']['file']).is_file():
        arm, arm_doc = load_arm(run / session['arm']['file'], session['t0_wall_ns'], model, geoms, cfg['arm'].get('joint_name_map'), tcfg['arm_resample_hz'])
        arm_doc['mode'] = 'recorded'
        score_fn = lambda xyz, speed, tau: live_score(arm, xyz, speed, c18, tau, tcfg)  # noqa: E731
    else:
        zone = ri.build_zone(c18)
        za, tt = S.ZoneArrays(zone), {'mode': 'worst_case_over_trajectory_samples'}
        arm_doc = {'mode': 'assumed', 'note': 'no joint log in this run: the danger zone is the stage 18 trajectory (RETURN_POSE), minimum over its samples'}
        assumptions.append('arm_pose_assumed_from_stage18_trajectory_not_recorded')
        score_fn = lambda xyz, speed, tau: S.score(za, xyz, speed, c18, tt, tau, c18['zone']['time_match_tol_s'])  # noqa: E731
    planes = S.floor_planes_in_base(base)
    rows, validation, assoc, _ = S.track_and_score(frames, cams, base, score_fn, planes)
    return {'session': session, 'c18': c18, 'cams': cams, 'samples': samples, 'frames': frames, 'pair_dt': pair_dt, 'rows': rows, 'validation': validation, 'assoc': assoc,
            'arm': arm, 'arm_doc': arm_doc, 'zone': zone, 'scales': scales, 'assumptions': assumptions, 'calibration': calibration}


DRAW_ABS_LIMIT = 1e6       # OBB corners: far outside the frame is fine for cv2 line clipping, but must be finite and far from the int32 limit


def draw_pixel(uv, z, size):
    """Projection (uv, z) -> (int u, int v) for cv2, or (None, reason). cv2 wants C ints: a finite but huge uv (point almost in the camera
    plane) made int(uv) overflow OpenCV's int ("Can't parse 'center'"). Invalid or off-image projections (image = size, no margin) are skipped, never clipped or invented."""
    if not z > 0:
        return None, 'behind_camera'
    u, v = float(uv[0]), float(uv[1])
    if not (math.isfinite(u) and math.isfinite(v)):
        return None, 'non_finite'
    if not (-0.5 <= u < size[0] - 0.5 and -0.5 <= v < size[1] - 0.5):      # the pixel it rounds to must be inside the image: 0..W-1, 0..H-1
        return None, 'outside_frame'
    return (int(round(u)), int(round(v))), None


def draw_figures(ev, run, cfg, skips=None):
    """skips: optional dict, filled with {'overlay_circle': {reason: n}, 'overlay_arm_obb': {reason: n}} for what was not drawn."""
    import cv2
    skips = {} if skips is None else skips

    def skip(kind, reason):
        d = skips.setdefault(kind, {})
        d[reason] = d.get(reason, 0) + 1
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scored = [r for r in ev['rows'] if r.get('score')]
    bufs = ev['c18']['zone']['buffers_m']
    fig, axs = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    for ax, pt in zip(axs, ('hip', 'head')):
        sel = [r for r in scored if r['point'] == pt]
        t = np.array([r['tau'] for r in sel])
        tv = np.array([r['obs']['method'] == 'two_view' for r in sel], bool)
        d = np.array([r['score']['distance_m'] for r in sel])
        dc = np.array([(r['score_conservative'] or r['score'])['distance_m'] for r in sel])
        if len(sel):
            ax.plot(t, dc, '.', ms=2, color='tab:orange', label='conservative (worst of +-2 sigma along the uncertain axis)')
            ax.plot(t[~tv], d[~tv], '.', ms=2, color='tab:blue', label='single view + torso prior (assumed scale)')
            ax.plot(t[tv], d[tv], 'x', ms=5, color='tab:green', label='two-view')
            ax.legend(fontsize=7, loc='upper right')
        for b in bufs:
            ax.axhline(b, color='r', lw=0.8, ls='--')
        ax.set_ylabel(f'{pt}: distance to nearest link OBB (m)')
        ax.set_ylim(0, 4)
        ax.grid(alpha=0.3)
    axs[1].set_xlabel('session time (s) = ROG receive time of the frame')
    fig.suptitle(f"AIO-289 live run {run.name}: distance of every person point to the arm ({'RECORDED joint states' if ev['arm'] is not None else 'ASSUMED stage 18 pose'}); "
                 'red dashed = buffers; provisional, not safety rated', fontsize=9)
    fig.tight_layout()
    fig.savefig(run / 'timeline_distance.png', dpi=110)
    plt.close(fig)

    picks = []
    for r in sorted(scored, key=lambda r: r['score']['distance_m']):
        if all(abs(r['tau'] - p) > 5.0 for p in picks):
            picks.append(r['tau'])
        if len(picks) == 2:
            break
    if ev['frames']:
        picks.append(ev['frames'][0]['tau'])
    fr, made = session_frames(run, ev['session']), []
    for n, tsel in enumerate(picks):
        for c in ev['session']['cameras']:
            smp = min(ev['samples'][c], key=lambda s: abs(s['tau'] - tsel), default=None)
            if smp is None or abs(smp['tau'] - tsel) > cfg['time']['pair_tolerance_s'] + 1e-9:
                continue
            row = fr[c][0][smp['seq']]
            img = OR.decode(psr.read_frame_bytes(fr[c][2], row), session_rotation(ev['session'], c))
            cam, k = ev['cams'][c], ev['scales'].get(c, 1.0)
            if k != 1.0:
                img = cv2.resize(img, cam.size)
            obbs = ev['arm'].obbs(smp['tau']) if ev['arm'] is not None and ev['arm'].t.size else ev['zone'].samples[0]['obb'] if ev['zone'] else {}
            for obb in obbs.values():
                uvz = [cam.project(p) for p in dz.obb_corners(obb)]
                if not all(z > 0.1 for _, z in uvz):
                    skip('overlay_arm_obb', 'behind_camera')
                elif not all(np.all(np.isfinite(uv)) and np.all(np.abs(uv) <= DRAW_ABS_LIMIT) for uv, _ in uvz):
                    skip('overlay_arm_obb', 'non_finite_or_huge')
                else:
                    cv2.polylines(img, [cv2.convexHull(np.array([uv for uv, _ in uvz], np.float32)).astype(np.int32)], True, (255, 0, 255), 2)
            for r in ev['rows']:
                if abs(r['tau'] - smp['tau']) > cfg['time']['pair_tolerance_s'] or r['est']['xyz'] is None or r['est']['status'] not in ('init', 'updated'):
                    continue
                uv, z = cam.project(r['est']['xyz'])
                px, why = draw_pixel(uv, z, img.shape[1::-1])
                if px is None:
                    skip('overlay_circle', why)
                else:
                    col = (0, 255, 0) if r['obs']['method'] == 'two_view' else (255, 200, 0)
                    lab = f"{r['person']} {r['point']}" + (f" [{'/'.join(f'{c[0]}:{v}' for c, v in r['local_pids'].items())}]" if r.get('local_pids') else '') + (f" d={r['score']['distance_m']:.2f}m" if r.get('score') else '')
                    cv2.circle(img, px, 9, col, 2)
                    cv2.putText(img, lab, (px[0] + 10, px[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                    cv2.putText(img, lab, (px[0] + 10, px[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
            cv2.putText(img, f"{c} t={smp['tau']:.2f}s  magenta: arm OBB ({'recorded joints' if ev['arm'] is not None else 'ASSUMED pose'})  circle: filtered 3-D re-projected",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            name = f'overlay_{n + 1}_{c}_{int(round(smp["tau"])):04d}s.jpg'
            cv2.imwrite(str(run / name), cv2.resize(img, (1440, 810)), [cv2.IMWRITE_JPEG_QUALITY, 82])
            made.append(name)
    return ['timeline_distance.png'] + made


def report_md(res):
    s, f, arm = res['session'], res['frames'], res['arm']
    L = [f"# 階段20 即時串流執行 {res['run']}（AIO-289）", '', f'> {CLAIM}', '']
    if s.get('rehearsal'):
        L += ['> **這是排練資料**：1211 影片重播成兩路串流＋模擬手臂，不是現場量測。', '']
    L += ['## 結論',
          '- 錄製：' + '；'.join(f"{c} {v['frames']} 幀、{v['fps']:.1f} fps、{v['image_size'][0]}×{v['image_size'][1]}、最大間隔 {v['gap_max_s'] * 1000:.0f} ms、斷線 {v['disconnects']} 次" for c, v in s['cameras'].items()) + f"；長度 {s['duration_s']:.1f} s。",
          f"- 偵測格點 {f['grid_frames']} 格，兩機配對 {f['paired']} 格（|Δt| 中位 {f['pair_dt_abs_s'].get('median', float('nan')) * 1000:.1f} ms、最大 {f['pair_dt_abs_s'].get('max', float('nan')) * 1000:.1f} ms）；跨機關聯 {f['associations']} 次。",
          f"- 3D 觀測 {f['observations']}（雙視角 {f['observations_two_view']}、單機＋上身直立假設 {f['observations_single_view']}）；已評分 {f['scored']} 點，未評分 {f['not_scored']} 點（{json.dumps(f['not_scored_reasons'], ensure_ascii=False)}）。",
          f"- 警報（risk ≥ {res['stop_threshold']}；名目／保守 ±2σ／{res['prediction_horizon_s']} s 預測）：" + '；'.join(f"buffer {b} m：{a['alerts']}／{a['alerts_conservative']}／{a['alerts_predicted']}" for b, a in res['alerts'].items()) + '。',
          '- 最近的點：' + ('；'.join(f"t={c['t_s']:.1f}s {c['person']} {c['point']} {c['distance_m']:.2f} m（{c['nearest_link']}，{'雙視角' if c['method'] == 'two_view' else '單機'}）" for c in res['closest_points'][:5]) or '無') + '。',
          '- 疊圖略過（無效或畫面外的投影，不畫、不裁切）：' + (json.dumps(res.get('figure_skips'), ensure_ascii=False) if res.get('figure_skips') else '無') + '。',
          '', '## 手臂姿態']
    if arm['mode'] == 'recorded':
        ck = arm['clock']
        L += [f"- 用**錄到的關節角**：{arm['joint_states']} 筆（使用 {arm['used_after_resample']} 筆、{arm.get('rate_hz', float('nan')):.1f} Hz、最大間隔 {arm.get('gap_max_s', float('nan')) * 1000:.0f} ms），不同姿態 {arm['distinct_poses']} 個；"
              f"末端連桿中心移動範圍 {arm.get('last_link_centre_travel_m', 0.0):.3f} m、最大速度 {arm.get('last_link_centre_speed_max_mps', 0.0):.2f} m/s。",
              '- 兩台電腦的時鐘差：' + (f"{ck['remote_minus_local_s']:+.4f} s（{ck['samples']} 次 ping，最短來回 {ck['rtt_min_s'] * 1000:.2f} ms，不確定度 ±{ck['uncertainty_s'] * 1000:.2f} ms；{ck['method']}）。" if ck.get('samples') else '沒有量到（改用 ROG 的接收時刻）。')
              + (f"關節訊息從手臂電腦到 ROG 的延遲中位 {arm['receive_minus_callback_s']['median'] * 1000:.1f} ms、最大 {arm['receive_minus_callback_s']['max'] * 1000:.1f} ms。" if arm.get('receive_minus_callback_s', {}).get('n') else ''),
              f"- 每個人點對「接收時刻前 {res['time']['arm_window_before_s']} s 到後 {res['time']['arm_window_after_s']} s」內所有手臂姿態取最小距離（手機拍攝延遲未知，這是假設的上限）。"
              f"被拒絕的關節紀錄：關節名稱不符 {arm['rejected_wrong_joint_set']}、超出 URDF 限位 {arm['rejected_outside_urdf_limits']}。"]
    else:
        L += ['- **這次沒有關節紀錄**：危險區是 stage 18 軌跡（RETURN_POSE）的假設姿態，不是手臂當下的姿態。']
    v = res['two_view_validation']
    L += ['', '## 尺度假設的檢核（雙視角 vs 單機）',
          (f"同一人同一時刻髖點同時有雙視角解與 Right 單機解 {v['n']} 筆：沿視線絕對差中位 {v['abs_error_along_right_ray_m']['median']:.3f} m、p90 {v['abs_error_along_right_ray_m']['p90']:.3f} m；兩射線最近距離中位 {v['ray_gap_m']['median']:.3f} m。"
           if v['n'] else '沒有任何髖點同時具備雙視角解與單機解，尺度假設沒有檢核。'),
          '', '## 未驗證／假設（必讀）',
          '- **影格時間是 ROG 收到的時刻**，不是手機拍攝的時刻；拍攝→編碼→Wi-Fi 的延遲沒有量測，兩支手機的延遲也可能不同（會讓移動中的人的雙視角位置偏掉）。',
          '- **外參沿用 1211 的校正**，前提是手機沒有被移動、串流畫面與校正時的錄影視野相同。請看 overlay 圖：洋紅框（手臂 OBB）要落在實體手臂上；沒有對上就代表外參、視野或關節對時有一項不成立。' + ('（排練時模擬手臂在擺動，洋紅框本來就不會對上實體手臂，只有基座會對上。）' if s.get('rehearsal') else ''),
          '- 單機深度來自「頭在髖正上方」的尺度假設（上一份報告實測誤差中位 0.41 m）；T_base_phone 的 5 cm 精度未驗證。',
          '- 法蘭端的相機／工具不在 URDF 內；警報數是啟發式風險分數過閾值的次數，不是碰撞判定；physical_stop 仍為 mock，未寫真機。',
          '- 假設清單：' + '、'.join(f'`{x}`' for x in res['assumptions']) + '。',
          '- 手機→base_link 外參來源：' + '；'.join(f"{c}＝{v['source']}" + (f"（影格 seq {v['frame_seq']}、tag {v['ids']}、重投影 rms {v['rms_px']:.2f} px、選擇方式 {v['mode']}）" if 'frame_seq' in v else '')
                                              + (f"（沿用校正：來源 {v['source_path']}（run {v.get('source_run')}、校正時間 {(v.get('calibrated_at') or {}).get('utc')}、當時 rms {v.get('source_rms_px')} px）；本錄影的短檢查 {v['check']['verdict']}，殘差中位 {v['check_median_px']:.2f} px / p95 {v['check_p95_px']:.2f} px、合格 {v['check']['qualified_frames']} 幀；這不是新校正，也不是 5 cm 實測）"
                                                 if v.get('reuse_file') else '')
                                              + (f"（本次影格的校正板檢核：{v['historical_board_check']['verdict']}，{v['historical_board_check']['corners']} 個角點與歷史外參投影的差距中位 {v['historical_board_check']['median_px']:.1f} px）"
                                                 if (v.get('historical_board_check') or {}).get('median_px') is not None else '')
                                              for c, v in res.get('calibration', {}).items()) + '。', '']
    return '\n'.join(L)


def cmd_evaluate(cfg, a):
    run = run_path(cfg, a.run)
    for n in ('result.json', 'report.md'):
        S.new_file(run, n)
    ev = evaluate(cfg, run, getattr(a, 'reuse_calibration', None))
    c18, session, rows = ev['c18'], ev['session'], ev['rows']
    buffers = c18['zone']['buffers_m']
    scored = [r for r in rows if r.get('score')]
    active = [r for r in rows if r['est']['xyz'] is not None and r['est']['status'] in ('init', 'updated')]
    reasons = {}
    for r in active:
        if not r.get('score'):
            reasons[r.get('score_reason') or 'not_scored'] = reasons.get(r.get('score_reason') or 'not_scored', 0) + 1
    val = ev['validation']
    t_all = [v['summary'] for v in session['cameras'].values() if v['summary'].get('first_wall_ns')]
    result = {
        'schema': SCHEMA, 'ticket': cfg.get('ticket'), 'run': run.name, 'claim': CLAIM, 'head': ri.git('rev-parse', 'HEAD'), 'frame': 'base_link', 'unit': 'm',
        'stop_threshold': c18['risk']['stop_threshold'], 'buffers_m': buffers, 'prediction_horizon_s': cfg['_base']['filter'].get('prediction_horizon_s'),
        'session': {'rehearsal': session.get('rehearsal'), 't0_wall_ns': session['t0_wall_ns'], 'rotation_deg': session.get('rotation_deg') or {},
                    'duration_s': (max(s['last_wall_ns'] for s in t_all) - session['t0_wall_ns']) / 1e9 if t_all else 0.0,
                    'cameras': {c: {k: v['summary'].get(k) for k in ('frames', 'fps', 'image_size', 'gap_median_s', 'gap_max_s', 'disconnects', 'skipped_over_max_fps')} for c, v in session['cameras'].items()}},
        'time': cfg['time'], 'pixel_scale_to_calibration': ev['scales'], 'assumptions': ev['assumptions'], 'calibration': ev['calibration'], 'arm': ev['arm_doc'],
        'frames': {'grid_frames': len({s['k'] for c in CAMERAS for s in ev['samples'][c]}), 'paired': len(ev['pair_dt']), 'pair_dt_abs_s': S.stats(np.abs(ev['pair_dt'])),
                   'detections': {c: sum(len(s['dets']) for s in ev['samples'][c]) for c in session['cameras']}, 'associations': ev['assoc'],
                   'observations': sum(r['obs'] is not None for r in rows), 'observations_two_view': sum(r['obs'] is not None and r['obs']['method'] == 'two_view' for r in rows),
                   'observations_single_view': sum(r['obs'] is not None and r['obs']['method'] == 'single_view_torso_prior' for r in rows),
                   'scored': len(scored), 'not_scored': len(active) - len(scored), 'not_scored_reasons': reasons},
        'alerts': {str(b): {'alerts': sum(r['score']['buffers'][str(b)]['alert'] for r in scored),
                            'alerts_conservative': sum(r['score_conservative']['buffers'][str(b)]['alert'] for r in scored if r.get('score_conservative')),
                            'alerts_predicted': sum(r['score_predicted']['buffers'][str(b)]['alert'] for r in scored if r.get('score_predicted'))} for b in buffers},
        'distance_m': S.stats([r['score']['distance_m'] for r in scored]),
        'closest_points': [{'t_s': r['tau'], 'person': r['person'], 'global_id': r['global_id'], 'local_pids': r['local_pids'], 'point': r['point'], 'method': r['obs']['method'], 'distance_m': r['score']['distance_m'],
                            'nearest_link': r['score']['nearest_link'], 'xyz_base_m': r['est']['xyz'].tolist(), 'arm_time_s': r['score'].get('arm_time_s')}
                           for r in sorted(scored, key=lambda r: r['score']['distance_m'])[:10]],
        'two_view_validation': {'n': len(val), 'abs_error_along_right_ray_m': S.stats([abs(x['error_along_right_ray_m']) for x in val]), 'ray_gap_m': S.stats([x['ray_gap_m'] for x in val])},
        'real_stop_release': 'not_measured', 'physical_stop': 'mock'}
    skips = {}
    result['figures'] = [] if a.no_figures else draw_figures(ev, run, cfg, skips)
    result['figure_skips'] = skips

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
    result = clean(result)
    S.wjson(run / 'result.json', result, indent=2)
    tr = S.track_rows(ev)
    for r_out, r in zip(tr, rows):
        r_out['arm_time_s'] = round(r['score']['arm_time_s'], 4) if r.get('score') and r['score'].get('arm_time_s') is not None else ''
        r_out['not_scored_reason'] = r.get('score_reason') or ''
    if tr:
        keys = list(tr[0]) + sorted({k for r in tr for k in r} - set(tr[0]))
        import csv
        with open(run / 'tracks.csv', 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=keys, restval='')
            w.writeheader()
            w.writerows(tr)
    (run / 'report.md').write_text(report_md(result), encoding='utf-8')
    print(json.dumps({'frames': result['frames'], 'alerts': result['alerts'], 'distance_m': result['distance_m'], 'arm_mode': result['arm']['mode']}, indent=1, ensure_ascii=False))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', required=True)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('check')
    for name in ('record', 'rehearse'):
        r = sub.add_parser(name)
        r.add_argument('--run', required=True)
        r.add_argument('--duration', type=float, help='seconds (record: default until Ctrl-C; rehearse: default from the config)')
        if name == 'record':
            r.add_argument('--no-arm', action='store_true', help='AIO-311: record the phones only (the arm is not contacted; the danger zone uses the ASSUMED stage 18 pose)')
    d = sub.add_parser('detect')
    d.add_argument('--run', required=True)
    d.add_argument('--camera', choices=CAMERAS, required=True)
    e = sub.add_parser('evaluate')
    e.add_argument('--run', required=True)
    e.add_argument('--no-figures', action='store_true')
    e.add_argument('--reuse-calibration', metavar='PATH', help='AIO-353: board_pose.json (or its run folder) of ANOTHER run whose calibration fully passed; this recording is checked against it (<= 5 s / 30 frames per camera, saved ROI) instead of using its own board_pose.json. Refused = no result, no fallback')
    k = sub.add_parser('calibrate', help='T_base_phone from the board tags in the recorded frames (select the board with --tags / --roi when several are in view)')
    k.add_argument('--run', required=True)
    k.add_argument('--camera', choices=CAMERAS, help='only this camera (default: every recorded camera)')
    k.add_argument('--tags', action='append', metavar='CAM=ID,ID', help='board tag ids for a camera; must be exactly left=0,1,2,3 (all four are required, a board missing any id is refused); repeatable')
    k.add_argument('--roi', action='append', metavar='CAM=X,Y,W,H', help='pixel region (stream pixels) around the real board for a camera, e.g. left=700,500,400,300; repeatable')
    k.add_argument('--frames', type=int, default=None, help='frames examined, spread evenly over the recording; default: the frames the preflight of this call received (when this camera passed it), '
                   f'else {BD.DEFAULT_FRAMES} spread over the recording; the gates need >= 10 accepted frames')
    pfp = sub.add_parser('preflight', help='AIO-328: board visibility in the first frames of both cameras of a recorded run (full frame; AIO-337: checked inside the ROI saved by calibrate or given here)')
    pfp.add_argument('--run', required=True)
    pfp.add_argument('--roi', action='append', metavar='CAM=X,Y,W,H', help='AIO-337: only the tags inside this region are checked for that camera (default: the ROI saved by the last calibrate of this run); repeatable')
    for name, hp in (('realtime', 'record the phones + the arm and, while recording, track people and send the MOCK stop per frame'),
                     ('rt-rehearse', 'the same on the 1211 videos replayed as streams and a simulated arm')):
        r = sub.add_parser(name, help=hp)
        r.add_argument('--run', required=True)
        r.add_argument('--duration', type=float, help='seconds (realtime: default until Ctrl-C; rt-rehearse: default from the config)')
        r.add_argument('--warring-dir', metavar='DIR', help='write the LOCAL `warring` state file (Human,true / Human,false) + heartbeat sidecar into DIR (local directory; off without this option)')
        if name == 'rt-rehearse':
            r.add_argument('--scenario', action='store_true', help='replay the 1211 frames with a person entering / leaving on the schedule of config.rehearsal.round_trip (SYNTHETIC presence)')
        if name == 'realtime':
            r.add_argument('--warning-fixture', metavar='PATH', help='AIO-358: a LOCAL FIXTURE file (stage20-warning-fixture/1, synthetic) read as the warning release gate; without it the gate follows config.realtime.warning.enabled (no file = unknown = the stop is never released). The real warning source is unknown; nothing is read from the arm')
            r.add_argument('--historical-extrinsics', action='store_true', help='REFUSED since AIO-328: a live session never runs on the historical extrinsics')
            r.add_argument('--reuse-calibration', metavar='PATH', help='AIO-352: board_pose.json (or its run folder) of a fully passed calibration; instead of the full board initialization a short check (<= 5 s / 30 frames per camera, saved ROI) confirms it still fits the scene')
    r = sub.add_parser('rt-roundtrip', help='AIO-309: round-trip rehearsal: synthetic person enters / leaves twice, the simulated arm stops and resumes (mock), report with latencies')
    r.add_argument('--run', required=True)
    r.add_argument('--duration', type=float, help='seconds (default from config.rehearsal.round_trip)')
    f = sub.add_parser('fake-arm')
    f.add_argument('--rate', type=float, default=50.0)
    f.add_argument('--clock-offset-s', type=float, default=0.0)
    f.add_argument('--stop-file', help='AIO-309: follow this mock stop file; the arm is then driven by a run phase that stops while the stop is asserted')
    f.add_argument('--arm-log-dir', help='folder for arm_mock_events.jsonl and arm_series.jsonl (with --stop-file)')
    f.add_argument('--amplitude-rad', type=float, default=0.4)
    f.add_argument('--period-s', type=float, default=20.0)
    f.add_argument('--reach-json', help='AIO-309: {joint: offset rad}; the arm then goes q0 -> q0 + reach -> q0 per period instead of swinging joint_1')
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
        if getattr(a, 'duration', None) is not None and not a.duration > 0:
            _fail('--duration must be > 0')
        return {'check': cmd_check, 'record': cmd_record, 'rehearse': cmd_rehearse, 'detect': cmd_detect, 'evaluate': cmd_evaluate, 'calibrate': cmd_calibrate, 'preflight': cmd_preflight, 'realtime': cmd_realtime, 'rt-rehearse': cmd_rt_rehearse, 'rt-roundtrip': cmd_rt_roundtrip, 'fake-arm': cmd_fake_arm}[a.cmd](cfg, a)
    except (StageError, ri.IntegrationError, psr.StreamError, jsr.RecorderError, dz.DangerZoneError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2


def _one_ctrl_c(window_s=30.0):
    """AIO-370: a stop arrives as SIGINT more than once (the UI signals every tool process, then the arm session signals the
    CV step again). The first one ends the recording as before (KeyboardInterrupt); a repeat inside window_s is ignored so the
    closing work (joint log, session.json, realtime summary) is not cut off - without session.json no video is saved.
    After window_s a further SIGINT interrupts again; SIGTERM is untouched. Command-line process only."""
    first = []

    def handler(signum, frame):
        now = time.monotonic()
        if first and now - first[0] < window_s:
            return
        first[:] = [now]
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handler)


if __name__ == '__main__':
    _one_ctrl_c()
    sys.exit(main())
