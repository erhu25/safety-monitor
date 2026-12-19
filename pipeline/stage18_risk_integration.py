"""Stage 18 slice 3 (AIO-284): offline integration of TM20S danger zone (AIO-283) + atomic stop-signal writer/reader (AIO-281).

Offline only, standard library only. No arm, no ROS, no /set_event, no model run, no download, no push.
Two strictly separated parts:
  * synthetic: explicit base_link / m / s head+hip fixtures -> DangerZone.query_point -> risk in [0,1] -> existing Writer + mock Reader.
  * real_guard: saved real detections (AIO-279) -> head/hip pixel audit only. No T_base_phone exists, so every real head/hip is
    base_status=not_evaluated, risk=null, xyz_base=null. The mock Writer is driven with frame_status=unknown and persons=[].
Risk (NOT a collision probability, NOT a safety guarantee):  risk = f_overlap * f_distance * f_speed, each factor in [0,1].
Exit codes: 0 all checks passed; 1 a check failed; 2 config / input / output-boundary error.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage18_danger_zone as dz  # noqa: E402
import stage18_stop_signal as sg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'stage18-risk-integration/1'
CONFIG_SCHEMA = 'stage18-risk-integration-config/1'
CLAIM = ('SYNTHETIC offline integration: risk is a tunable score, not a collision probability or safety guarantee; calib=provisional, '
         'physical_stop=mock, not safety rated, 5 cm unverified; real persons are not_evaluated (no T_base_phone); latency is local wall-clock only.')
SYNC_NOTE = 'Synthetic sampling times are the trajectory axis only; no alignment evidence to any source video clock exists.'


class IntegrationError(Exception):
    """Config / input / boundary error (exit code 2)."""


# ---------------------------------------------------------------- config
def _chk(cond, msg):
    if not cond:
        raise IntegrationError(f'config: {msg}')


def _fin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load_config(path):
    try:
        cfg = json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=sg._no_const)
    except (OSError, ValueError) as e:
        raise IntegrationError(f'cannot read config {path}: {e}')
    _chk(isinstance(cfg, dict) and cfg.get('schema') == CONFIG_SCHEMA, 'wrong config schema')
    validate_risk_params(cfg.get('risk'))
    z = cfg.get('zone') or {}
    _chk(isinstance(cfg.get('output_root'), str), 'output_root required')
    _chk(isinstance(z.get('buffers_m'), list) and len(z['buffers_m']) >= 2 and all(_fin(b) and b > 0 for b in z['buffers_m']), 'zone.buffers_m needs >= 2 positive numbers')
    _chk(_fin(z.get('sample_dt_s')) and z['sample_dt_s'] > 0 and _fin(z.get('time_match_tol_s')) and z['time_match_tol_s'] > 0, 'zone dt / tolerance')
    s = cfg.get('synthetic') or {}
    _chk(s.get('frame') == 'base_link' and s.get('unit') == 'm', 'synthetic fixture must declare frame=base_link unit=m')
    _chk(isinstance(s.get('frame_times_s'), list) and s['frame_times_s'] and all(_fin(t) for t in s['frame_times_s']), 'frame_times_s')
    _chk(all(b > a for a, b in zip(s['frame_times_s'], s['frame_times_s'][1:])), 'frame_times_s must be strictly increasing')
    for pt in sg.POINTS:
        w = (s.get('waypoints') or {}).get(pt)
        _chk(isinstance(w, list) and len(w) >= 2 and all(len(r) == 4 and all(_fin(c) for c in r) for r in w), f'waypoints.{pt}')
        _chk(all(b[0] > a[0] for a, b in zip(w, w[1:])), f'waypoints.{pt} times must increase')
    rg = cfg.get('real_guard') or {}
    _chk(_fin(rg.get('min_keypoint_confidence')) and 0 <= rg['min_keypoint_confidence'] <= 1, 'real_guard.min_keypoint_confidence')
    _chk(isinstance(cfg.get('latency', {}).get('samples'), int) and cfg['latency']['samples'] >= 1, 'latency.samples')
    return cfg


def validate_risk_params(p):
    _chk(isinstance(p, dict), 'risk block required')
    for k in ('overlap_inside', 'overlap_outside', 'speed_floor', 'stop_threshold', 'min_confidence'):
        _chk(_fin(p.get(k)) and 0 <= p[k] <= 1, f'risk.{k} must be within [0, 1]')
    _chk(p['speed_floor'] > 0, 'risk.speed_floor must be > 0 so a stationary person is never scored as safe by speed alone')
    _chk(p['overlap_outside'] <= p['overlap_inside'], 'risk.overlap_outside must be <= overlap_inside')
    for k in ('distance_ref_m', 'speed_ref_mps'):
        _chk(_fin(p.get(k)) and p[k] > 0, f'risk.{k} must be > 0')
    return p


def sha256_file(path):
    return dz.sha256_file(path)


def rel(path):
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    return p


# ---------------------------------------------------------------- risk model
def clamp01(x):
    return min(1.0, max(0.0, x))


def risk_components(distance_m, inside, speed_mps, p):
    """risk = f_overlap * f_distance * f_speed.
    f_overlap  = overlap_inside if the point is within the buffer of a link OBB (distance <= buffer, inclusive) else overlap_outside.
    f_distance = clamp01(1 - distance_m / distance_ref_m)   (distance to the nearest link OBB, 0 inside the OBB).
    f_speed    = speed_floor + (1 - speed_floor) * clamp01(speed / speed_ref); unknown speed -> 1.0 (conservative); speed 0 -> speed_floor > 0."""
    f_o = p['overlap_inside'] if inside else p['overlap_outside']
    f_d = clamp01(1.0 - distance_m / p['distance_ref_m'])
    if speed_mps is None:
        f_v, vreason = 1.0, 'speed_unavailable_conservative_1.0'
    else:
        f_v, vreason = p['speed_floor'] + (1.0 - p['speed_floor']) * clamp01(speed_mps / p['speed_ref_mps']), ''
    return {'f_overlap': f_o, 'f_distance': f_d, 'f_speed': f_v, 'risk': f_o * f_d * f_v, 'speed_note': vreason}


def match_sample(zone, t_s, tol):
    """Index of the danger-zone sample whose time is within tol of t_s, else None. Never clamps, never wraps."""
    if not _fin(t_s):
        return None
    best = min(range(len(zone.times)), key=lambda i: abs(zone.times[i] - t_s))
    return best if abs(zone.times[best] - t_s) <= tol else None


def evaluate_point(zone, pid, point, t_s, xyz, conf, speed, buffer_m, p, tol):
    """One head/hip risk record. Unevaluable points keep risk=null and a reason (never silently 0)."""
    rec = {'id': pid, 'point': point, 'buffer_m': buffer_m, 't_s': t_s, 'frame': 'base_link', 'unit': 'm', 'confidence': conf,
           'xyz_base_m': list(xyz) if xyz is not None else None, 'sample_index': None, 'sample_t_s': None, 'status': 'unknown', 'reasons': [],
           'distance_m': None, 'inside': None, 'nearest_link': None, 'conflict_links': [], 'conflict_segment': None, 'speed_mps': speed,
           'f_overlap': None, 'f_distance': None, 'f_speed': None, 'risk': None}
    if xyz is None or len(xyz) != 3 or not all(_fin(c) for c in xyz):
        rec['reasons'].append('invalid_position')
    if conf is None or not _fin(conf) or conf < p['min_confidence']:
        rec['reasons'].append('low_confidence')
    idx = match_sample(zone, t_s, tol)
    if idx is None:
        rec['reasons'].append('time_unmatched_to_trajectory_sample')
    if rec['reasons']:
        return rec
    q = zone.query_point(xyz, idx, buffer_m)
    comp = risk_components(q['min_distance_m'], q['inside'], speed, p)
    rec.update(sample_index=idx, sample_t_s=zone.times[idx], status='evaluated', distance_m=q['min_distance_m'], inside=q['inside'],
               nearest_link=q['nearest_link'], conflict_links=q['conflict_links'],
               conflict_segment=q['conflict_links'][0] if q['inside'] else q['nearest_link'],
               f_overlap=comp['f_overlap'], f_distance=comp['f_distance'], f_speed=comp['f_speed'], risk=comp['risk'])
    if comp['speed_note']:
        rec['reasons'].append(comp['speed_note'])
    return rec


# ---------------------------------------------------------------- synthetic fixture
def track_at(waypoints, t):
    """Piecewise-linear position; None outside the waypoint span (no extrapolation)."""
    for a, b in zip(waypoints, waypoints[1:]):
        if a[0] - 1e-9 <= t <= b[0] + 1e-9:
            u = (t - a[0]) / (b[0] - a[0])
            return [a[1 + i] + u * (b[1 + i] - a[1 + i]) for i in range(3)]
    return None


def fixture_frames(cfg):
    """Explicit per-frame synthetic observations: absent (confirmed) / occluded / visible with positions + confidences."""
    s = cfg['synthetic']
    ov = {o['t_s']: o for o in s.get('overrides', [])}
    frames = []
    for t in s['frame_times_s']:
        o = ov.get(t, {})
        vis = s['visible_from_s'] - 1e-9 <= t <= s['visible_to_s'] + 1e-9
        obs = o.get('observation', 'visible' if vis else 'absent')
        pts = {}
        if obs == 'visible':
            for pt in sg.POINTS:
                xyz = track_at(s['waypoints'][pt], t)
                pts[pt] = {'xyz': xyz, 'conf': o.get(f'{pt}_confidence', s['default_confidence'])}
        frames.append({'t_s': t, 'observation': obs, 'points': pts})
    return frames


def build_frame(zone, frames, k, buffer_m, cfg, prev_pos):
    """Risk records + Writer Frame for fixture frame k. prev_pos: dict point -> (t, xyz) of the previous visible frame."""
    p, tol = cfg['risk'], cfg['zone']['time_match_tol_s']
    fr, pid = frames[k], cfg['synthetic']['person_id']
    recs, reasons = [], []
    if fr['observation'] == 'absent':
        if match_sample(zone, fr['t_s'], tol) is None:
            return sg.Frame('unknown'), recs, ['time_unmatched_to_trajectory_sample']
        return sg.Frame('confirmed_empty'), recs, []
    if fr['observation'] == 'occluded':
        return sg.Frame('occluded'), recs, ['occluded']
    persons, any_unknown = [], False
    for pt in sg.POINTS:
        d = fr['points'][pt]
        pr = prev_pos.get(pt)
        speed = None
        if pr is not None and d['xyz'] is not None and fr['t_s'] > pr[0]:
            speed = math.dist(d['xyz'], pr[1]) / (fr['t_s'] - pr[0])
        rec = evaluate_point(zone, pid, pt, fr['t_s'], d['xyz'], d['conf'], speed, buffer_m, p, tol)
        recs.append(rec)
        if rec['status'] == 'evaluated':
            persons.append(sg.person(pid, pt, rec['conflict_segment'], rec['risk'], rec['xyz_base_m']))
        else:
            any_unknown = True
            reasons += [f'{pt}:{r}' for r in rec['reasons']]
        if d['xyz'] is not None:
            prev_pos[pt] = (fr['t_s'], d['xyz'])
    high = any(x['risk'] >= p['stop_threshold'] for x in persons)
    if persons and (high or not any_unknown):
        return sg.Frame('persons', persons), recs, reasons
    return sg.Frame('unknown'), recs, reasons


def run_synthetic(zone, cfg, stop_cfg, buffer_m, sig_dir):
    """Drive Writer + mock Reader for one buffer. Simulated clock only. Returns (timeline rows, risk records, checks)."""
    frames = fixture_frames(cfg)
    n = stop_cfg['signal']['clear_frames_n']
    tick = stop_cfg['demo']['tick_s']
    t0 = dt.datetime(2026, 12, 12, 0, 0, 0, tzinfo=dt.timezone.utc)
    writer = sg.Writer(sig_dir, stop_cfg, t0 - dt.timedelta(seconds=cfg['synthetic']['tick_s']))
    reader = sg.Reader(sig_dir, stop_cfg)
    rows, all_recs, prev_pos, thr = [], [], {}, cfg['risk']['stop_threshold']
    now = t0

    def log(phase, t, fstatus, reasons, recs, r):
        by = {x['point']: x for x in recs}
        row = {'buffer_m': buffer_m, 'phase': phase, 'sim_t_s': round(t, 3), 'frame_status': fstatus, 'reasons': ';'.join(reasons),
               'writer_stop': writer.stop, 'writer_clear_count': writer.clear_count, 'seq': writer.seq, 'reader_status': r['status'],
               'reader_reason': r['reason'], 'effective_stop': r['effective_stop']}
        for pt in sg.POINTS:
            x = by.get(pt, {})
            row.update({f'{pt}_risk': x.get('risk'), f'{pt}_distance_m': x.get('distance_m'), f'{pt}_inside': x.get('inside'),
                        f'{pt}_nearest_link': x.get('nearest_link'), f'{pt}_speed_mps': x.get('speed_mps')})
        rows.append(row)

    for k, fr in enumerate(frames):
        now = t0 + dt.timedelta(seconds=fr['t_s'])
        frame, recs, reasons = build_frame(zone, frames, k, buffer_m, cfg, prev_pos)
        all_recs += recs
        writer.submit(frame, now)
        log('person_fixture', fr['t_s'], frame.status, reasons, recs, reader.poll(now))
    # link loss (TTL), writer restart, recovery. Control phases carry no person time: frames are given directly to the Writer.
    E = sg.Frame('confirmed_empty')
    seq_before = writer.seq
    t_last = frames[-1]['t_s']
    for j in range(int(stop_cfg['demo']['link_loss_s'] / tick)):
        now += dt.timedelta(seconds=tick)
        log('link_loss', t_last + (j + 1) * tick, 'none', ['writer_silent'], [], reader.poll(now))
    lost_row = rows[-1]
    now += dt.timedelta(seconds=tick)
    writer = sg.Writer(sig_dir, stop_cfg, now)
    restart_seq_ok = writer.seq > seq_before
    r = reader.poll(now)
    log('restart', t_last + (int(stop_cfg['demo']['link_loss_s'] / tick) + 1) * tick, 'unknown', ['writer_restarted'], [], r)
    restart_row = rows[-1]
    for j in range(n):
        now += dt.timedelta(seconds=tick)
        writer.submit(E, now)
        log('recovery_control_phase', rows[-1]['sim_t_s'] + tick, 'confirmed_empty', [], [], reader.poll(now))
    P = [r for r in rows if r['phase'] == 'person_fixture']

    def at(t):
        return next(r for r in P if abs(r['sim_t_s'] - t) < 1e-6)

    def first(pred):
        return next((r['sim_t_s'] for r in P if pred(r)), None)
    first_stop_after_release = first(lambda r: r['sim_t_s'] > 0.45 and r['effective_stop'])
    risk_cross = first(lambda r: any((r[f'{pt}_risk'] or 0) >= thr for pt in sg.POINTS))
    checks = {}
    checks['initial_stop_until_n_empty'] = all(at(t)['effective_stop'] for t in frames_t(frames)[:n - 1]) and not at(frames_t(frames)[n - 1])['effective_stop']
    checks['risk_crossing_equals_first_stop_after_release'] = risk_cross is not None and risk_cross == first_stop_after_release
    stat = [r for r in P if r['head_speed_mps'] is not None and r['head_speed_mps'] < 1e-9 and r['head_risk'] is not None]
    checks['stationary_near_person_not_safe'] = bool(stat) and all(r['head_risk'] >= thr and r['effective_stop'] for r in stat)
    unk = [r for r in P if r['frame_status'] in ('unknown', 'occluded')]
    checks['unknown_frames_stop_and_reset_count'] = bool(unk) and all(r['effective_stop'] and r['writer_clear_count'] == 0 for r in unk)
    after_risk = [r for r in P if risk_cross is not None and r['sim_t_s'] > risk_cross]
    rel_t = next((r['sim_t_s'] for r in after_risk if not r['effective_stop']), None)
    run = 0
    ok_release = rel_t is not None
    if ok_release:
        for r in after_risk:
            run = run + 1 if r['frame_status'] == 'confirmed_empty' else 0
            if r['sim_t_s'] == rel_t:
                ok_release = run == n
                break
    checks['release_only_after_n_consecutive_confirmed_empty'] = ok_release
    checks['no_early_release_on_persons_or_unknown'] = all(r['effective_stop'] for r in after_risk if rel_t is None or r['sim_t_s'] < rel_t)
    oor = [r for r in P if 'time_unmatched_to_trajectory_sample' in r['reasons']]
    checks['time_out_of_range_is_unknown_never_empty'] = bool(oor) and all(r['frame_status'] == 'unknown' and r['effective_stop'] for r in oor)
    checks['ttl_silence_lost_effective_stop'] = lost_row['reader_status'] == 'lost' and lost_row['effective_stop'] is True
    checks['restart_seq_continues_and_stops'] = restart_seq_ok and restart_row['reader_status'] == 'ok' and restart_row['effective_stop'] is True
    rec_rows = [r for r in rows if r['phase'] == 'recovery_control_phase']
    checks['recovery_releases_after_n_only'] = all(r['effective_stop'] for r in rec_rows[:-1]) and rec_rows[-1]['effective_stop'] is False
    checks['reader_never_rejected'] = all(r['reader_status'] != 'rejected' for r in rows)
    return rows, all_recs, checks, {'first_risk_ge_threshold_t_s': risk_cross, 'first_effective_stop_after_initial_release_t_s': first_stop_after_release,
                                    'release_t_s': rel_t}


def frames_t(frames):
    return [f['t_s'] for f in frames]


# ---------------------------------------------------------------- real guard (pixel audit only)
def real_guard(cfg, raw, result_doc):
    rg = cfg['real_guard']
    thr = rg['min_keypoint_confidence']
    head_idx = {int(k): v for k, v in rg['head_keypoints'].items()}
    hip_idx = {int(k): v for k, v in rg['hip_keypoints'].items()}
    recs, frames, sums = [], [], {}
    reasons_base = ['missing_T_base_phone', 'no_base_link_extrinsic', 'real_person_not_evaluated_by_policy']
    for cam, samples in raw['samples'].items():
        s = sums[cam] = {'samples': 0, 'samples_without_detection': 0, 'detections': 0, 'head_measured': 0, 'head_missing': 0,
                         'hip_measured': 0, 'hip_missing': 0, 'not_evaluated': 0}
        for smp in samples:
            s['samples'] += 1
            frames.append({'camera': cam, 'source_time_s': smp['t'], 'sample': smp['sample'], 'frame_index': smp['frame_index'],
                           'detections': len(smp['dets']),
                           'frame_status': 'unknown', 'reason': 'detections_present_not_evaluated' if smp['dets'] else 'no_detection_is_not_confirmed_empty'})
            if not smp['dets']:
                s['samples_without_detection'] += 1
            for d in smp['dets']:
                kp = d['raw']['keypoints']
                if len(kp) != 17:
                    raise IntegrationError(f'{cam} sample {smp["sample"]}: expected 17 keypoints, got {len(kp)}')
                used = [(i, n) for i, n in head_idx.items() if kp[i]['confidence'] >= thr]
                if used:
                    hp = [sum(kp[i]['x'] for i, _ in used) / len(used), sum(kp[i]['y'] for i, _ in used) / len(used)]
                    hc = sum(kp[i]['confidence'] for i, _ in used) / len(used)
                    head = {'status': 'measured_pixel', 'pixel': hp, 'confidence': hc, 'used_keypoints': [n for _, n in used], 'reasons': []}
                else:
                    head = {'status': 'missing', 'pixel': None, 'confidence': None, 'used_keypoints': [], 'reasons': ['all_face_keypoints_below_confidence']}
                sides = {n: {'pixel': [kp[i]['x'], kp[i]['y']], 'confidence': kp[i]['confidence']} for i, n in hip_idx.items()}
                low = [n for n, v in sides.items() if v['confidence'] < thr]
                if not low:
                    pts = [v['pixel'] for v in sides.values()]
                    hip = {'status': 'measured_pixel', 'pixel': [sum(c[0] for c in pts) / 2, sum(c[1] for c in pts) / 2],
                           'confidence': min(v['confidence'] for v in sides.values()), 'sides': sides, 'reasons': []}
                else:
                    hip = {'status': 'missing', 'pixel': None, 'confidence': None, 'sides': sides, 'reasons': [f'hip_side_below_confidence:{n}' for n in low]}
                w, h = smp['image_size']
                for nm, o in (('head', head), ('hip', hip)):
                    if o['pixel'] and (o['pixel'][0] <= 0 or o['pixel'][0] >= w or o['pixel'][1] <= 0 or o['pixel'][1] >= h):
                        o['reasons'].append('on_image_border_possibly_clipped')
                s['detections'] += 1
                s['not_evaluated'] += 1
                s['head_measured' if head['status'] == 'measured_pixel' else 'head_missing'] += 1
                s['hip_measured' if hip['status'] == 'measured_pixel' else 'hip_missing'] += 1
                recs.append({'camera': cam, 'source_time_s': smp['t'], 'sample': smp['sample'], 'frame_index': smp['frame_index'],
                             'tid': d['tid'], 'bbox_confidence': d['raw']['confidence'], 'head': head, 'hip': hip, 'base_status': 'not_evaluated',
                             'risk': None, 'xyz_base': None, 'reasons': list(reasons_base)})
    total = {k: sum(s[k] for s in sums.values()) for k in next(iter(sums.values()))}
    return {'definitions': {
        'keypoint_order': 'COCO-17 as returned by PersonDetector (ws_perception detector requires exactly 17 keypoints)',
        'head_proxy': f'mean pixel of face keypoints {head_idx} whose confidence >= {thr}; confidence = mean of the used keypoints; none above threshold -> missing',
        'hip_point': f'midpoint of left and right hip pixels {hip_idx}, only when BOTH confidences >= {thr} (confidence = min of the two); otherwise missing (no single-side substitute)',
        'min_keypoint_confidence': thr, 'not_used': 'ankle keypoints, board projection and AIO-279 ground positions are never used as head/hip base coordinates',
        'phone_positions_frame': 'T_board_phone (AprilTag board frame) as saved in the source; not converted, T_base_phone is not guessed'},
        'source': {'raw_schema': raw.get('schema'), 'raw_claim': raw.get('claim'), 'result_schema': result_doc.get('schema'), 'result_ticket': result_doc.get('ticket'),
                   'result_head': result_doc.get('head'), 'time_field': 't = media_position of the source video (not aligned with the synthetic clock)'},
        'summary': {'per_camera': sums, 'total': total, 'note': 'every real head/hip base risk is not_evaluated; no detection is NOT a confirmed empty scene'},
        'records': recs, 'frames': frames}


def run_real_mock(guard, stop_cfg, sig_dir, n_per_cam, tick):
    """Independent mock example: unknown frames with persons=[] for the first n real samples per camera (detections or not)."""
    t0 = dt.datetime(2026, 12, 12, 0, 0, 0, tzinfo=dt.timezone.utc)
    writer = sg.Writer(sig_dir, stop_cfg, t0)
    reader = sg.Reader(sig_dir, stop_cfg)
    rows, now = [], t0
    seqs = set()
    for cam in sorted({f['camera'] for f in guard['frames']}):
        for f in [x for x in guard['frames'] if x['camera'] == cam][:n_per_cam]:
            now += dt.timedelta(seconds=tick)
            writer.submit(sg.Frame('unknown'), now)
            r = reader.poll(now)
            seqs.add(r['seq'])
            sig = json.loads((Path(sig_dir) / sg.STATE_NAME).read_text())
            rows.append({'camera': cam, 'source_time_s': f['source_time_s'], 'detections': f['detections'], 'sim_t_s': round((now - t0).total_seconds(), 3),
                         'frame_status': 'unknown', 'persons_in_signal': len(sig['persons']), 'writer_stop': writer.stop,
                         'clear_count': writer.clear_count, 'reader_status': r['status'], 'effective_stop': r['effective_stop']})
    ok = bool(rows) and all(r['effective_stop'] and r['persons_in_signal'] == 0 and r['clear_count'] == 0 and r['reader_status'] == 'ok' for r in rows)
    return rows, {'real_guard_never_released_never_empty_no_persons': ok, 'frames_driven': len(rows)}


# ---------------------------------------------------------------- latency
def measure_latency(zone, cfg, stop_cfg, sig_dir):
    """Wall-clock: local risk compute (head+hip) -> Writer.submit -> first accepted Reader.poll. Same method as AIO-281 (perf_counter, reader thread)."""
    import threading
    n, poll = cfg['latency']['samples'], stop_cfg['reader']['poll_interval_s']
    p, tol = cfg['risk'], cfg['zone']['time_match_tol_s']
    near = {'head': [0.189, -0.277, 0.949], 'hip': [0.166, -0.493, 0.666]}
    writer = sg.Writer(sig_dir, stop_cfg, dt.datetime.now(dt.timezone.utc))
    reader = sg.Reader(sig_dir, stop_cfg)
    wrote, seen, comp_ms = {}, {}, []
    stop_flag = threading.Event()

    def loop():
        while not stop_flag.is_set():
            r = reader.poll(dt.datetime.now(dt.timezone.utc))
            if r['new'] and r['seq'] not in seen:
                seen[r['seq']] = time.perf_counter()
            time.sleep(poll)
    th = threading.Thread(target=loop, daemon=True)
    th.start()
    time.sleep(poll * 4)
    for i in range(n):
        now = dt.datetime.now(dt.timezone.utc)
        t = time.perf_counter()
        persons = []
        for pt in sg.POINTS:
            rec = evaluate_point(zone, 'S1', pt, 1.0, near[pt], 0.9, 1.0, cfg['zone']['buffers_m'][-1], p, tol)
            persons.append(sg.person('S1', pt, rec['conflict_segment'], rec['risk'], rec['xyz_base_m']))
        comp_ms.append((time.perf_counter() - t) * 1000)
        frame = sg.Frame('persons', persons) if i % 2 == 0 else sg.Frame('occluded')   # alternate => every write is a state change
        sig = writer.submit(frame, now)
        if sig is not None:
            wrote[sig['seq']] = t
        time.sleep(stop_cfg['demo']['latency_write_interval_s'])
    time.sleep(poll * 6)
    stop_flag.set()
    th.join(timeout=2)
    rows = [{'seq': s, 'latency_ms': round((seen[s] - wrote[s]) * 1000, 4)} for s in sorted(wrote) if s in seen]
    lat = [r['latency_ms'] for r in rows]
    if not lat:
        raise IntegrationError('latency: no samples observed')
    stats = {'n_written': len(wrote), 'n': len(lat), 'missed_by_poll': len(wrote) - len(lat), 'p50_ms': round(sg.percentile(lat, 0.5), 4),
             'p95_ms': round(sg.percentile(lat, 0.95), 4), 'max_ms': round(max(lat), 4), 'poll_interval_ms': poll * 1000,
             'write_interval_ms': stop_cfg['demo']['latency_write_interval_s'] * 1000,
             'risk_compute_ms_mean': round(sum(comp_ms) / len(comp_ms), 4), 'risk_compute_ms_max': round(max(comp_ms), 4),
             'path': 'risk compute (head+hip, DangerZone.query_point) -> Writer.submit (fsync + atomic rename) -> Reader first accepted read; same host, one process',
             'note': 'local wall-clock only, no Owner latency threshold, no real-machine or hard real-time claim; simulated time and wall-clock are separate'}
    return rows, stats


# ---------------------------------------------------------------- plot (stdlib SVG)
def render_svg(rows_by_buf, thr, buffers):
    W, H = 1200, 820
    x0, x1 = 90, W - 40
    tmax = max(r['sim_t_s'] for rows in rows_by_buf.values() for r in rows if r['phase'] == 'person_fixture') + 0.1
    pan = [(90, 330), (430, 520), (560, 760)]
    colors = {buffers[0]: '#1f77b4', buffers[-1]: '#d95f02'}
    X = lambda t: x0 + (t / tmax) * (x1 - x0)   # noqa: E731
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="DejaVu Sans, Arial, sans-serif" font-size="13">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           '<text x="20" y="26" font-size="18" font-weight="bold">Stage 18 integration: risk and stop, buffer 0.10 m vs 0.20 m (synthetic, frame base_link, m / s)</text>',
           '<text x="20" y="46" fill="#a00">SYNTHETIC simulated time (trajectory axis, not video clock); risk is a tunable score, not a probability; physical_stop=mock, calib=provisional, not safety rated</text>']
    ya, yb = 110, 340

    def Y(v):
        return yb - v * (yb - ya)
    out.append(f'<rect x="{x0}" y="{ya}" width="{x1 - x0}" height="{yb - ya}" fill="none" stroke="#bbb"/>')
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="#eee"/><text x="{x0 - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.2f}</text>')
    out.append(f'<line x1="{x0}" y1="{Y(thr):.1f}" x2="{x1}" y2="{Y(thr):.1f}" stroke="#d62728" stroke-width="1.5" stroke-dasharray="6 3"/>'
               f'<text x="{x1 - 4}" y="{Y(thr) - 5:.1f}" text-anchor="end" fill="#d62728">stop threshold {thr:.2f}</text>')
    out.append(f'<text transform="translate(26,{(ya + yb) / 2:.0f}) rotate(-90)" text-anchor="middle">risk [0..1] (unitless score)</text>')
    for b, rows in rows_by_buf.items():
        P = [r for r in rows if r['phase'] == 'person_fixture']
        for pt, dash in (('head', ''), ('hip', ' stroke-dasharray="2 3"')):
            seg, segs = [], []
            for r in P:
                if r[f'{pt}_risk'] is None or r['sim_t_s'] > 3.05:
                    if seg:
                        segs.append(seg)
                    seg = []
                else:
                    seg.append((r['sim_t_s'], r[f'{pt}_risk']))
            if seg:
                segs.append(seg)
            for s in segs:
                out.append(f'<polyline points="{" ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in s)}" fill="none" stroke="{colors[b]}" stroke-width="2"{dash}/>')
                for t, v in s:
                    out.append(f'<circle cx="{X(t):.1f}" cy="{Y(v):.1f}" r="2.5" fill="{colors[b]}"/>')
    for i, (b, c) in enumerate(colors.items()):
        out.append(f'<rect x="{x0 + 10 + i * 420}" y="{ya - 22}" width="22" height="3" fill="{c}"/><text x="{x0 + 38 + i * 420}" y="{ya - 16}">buffer {b:.2f} m ({b * 100:.0f} cm); solid = head, dotted = hip</text>')
    ya2, yb2 = 390, 480
    out.append(f'<text x="{x0}" y="{ya2 - 8}" font-weight="bold">effective_stop seen by the mock reader (1 = stop, 0 = run); one row per buffer</text>')
    for j, (b, rows) in enumerate(rows_by_buf.items()):
        yy = ya2 + 20 + j * 38
        out.append(f'<text x="{x0 - 8}" y="{yy + 16}" text-anchor="end">{b:.2f} m</text><rect x="{x0}" y="{yy}" width="{x1 - x0}" height="26" fill="none" stroke="#bbb"/>')
        P = [r for r in rows if r['phase'] == 'person_fixture']
        for r in P:
            xa, xb = X(r['sim_t_s']), X(r['sim_t_s'] + 0.1)
            col = '#d62728' if r['effective_stop'] else '#2ca02c'
            out.append(f'<rect x="{xa:.1f}" y="{yy + 1}" width="{xb - xa:.1f}" height="24" fill="{col}" fill-opacity="0.55"/>')
    ya3 = 510
    out.append(f'<text x="{x0}" y="{ya3}" font-weight="bold">frame_status per tick (e = confirmed_empty, p = persons, u = unknown, o = occluded); time axis: simulated seconds</text>')
    first = next(iter(rows_by_buf.values()))
    for r in [r for r in first if r['phase'] == 'person_fixture']:
        out.append(f'<text x="{X(r["sim_t_s"] + 0.05):.1f}" y="{ya3 + 20}" text-anchor="middle">{r["frame_status"][0]}</text>')
    for tt in [i * 0.5 for i in range(int(tmax / 0.5) + 1)]:
        out.append(f'<line x1="{X(tt):.1f}" y1="{ya3 + 30}" x2="{X(tt):.1f}" y2="{ya3 + 36}" stroke="#555"/><text x="{X(tt):.1f}" y="{ya3 + 50}" text-anchor="middle">{tt:.1f}</text>')
    out.append(f'<text x="{(x0 + x1) / 2:.0f}" y="{ya3 + 70}" text-anchor="middle">simulated time t [s] (t = 3.5 s is the deliberate out-of-range frame; 3.1-3.4 s has no frame)</text>')
    out.append('<text x="20" y="640" fill="#555">Red = effective_stop true, green = false. Risk lines break where a point is unknown (occluded / low confidence / time unmatched): unknown is never drawn as 0.</text>')
    out.append('<text x="20" y="662" fill="#555">Real persons are not on this chart: they are not_evaluated in the separate real_guard audit (no T_base_phone).</text>')
    out.append('</svg>')
    return '\n'.join(out)


# ---------------------------------------------------------------- outputs
def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def relstr(p):
    try:
        return str(Path(p).relative_to(ROOT))
    except ValueError:
        return str(p)


def git(*a):
    try:
        return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f'git error: {e}'


def load_inputs(cfg):
    ins = cfg['inputs']
    for k in ('urdf', 'goal', 'real_raw_detections', 'real_result'):
        p = rel(ins[k])
        if not p.is_file():
            raise IntegrationError(f'input missing: {p}')
        if f'{k}_sha256' in ins and sha256_file(p) != ins[f'{k}_sha256']:
            raise IntegrationError(f'input SHA mismatch for {k}: expected {ins[k + "_sha256"]}')
    try:
        raw = json.loads(rel(ins['real_raw_detections']).read_text(encoding='utf-8'))
        res = json.loads(rel(ins['real_result']).read_text(encoding='utf-8'))
    except ValueError as e:
        raise IntegrationError(f'real input not JSON: {e}')
    return raw, res


def build_zone(cfg):
    ins = cfg['inputs']
    try:
        model = dz.parse_urdf(rel(ins['urdf']))
        geoms = dz.load_collision_geometry(model)
        traj = dz.read_trajectory(rel(ins['goal']))
        times = dz.sample_times(traj['points'][0]['t_s'], traj['points'][-1]['t_s'], cfg['zone']['sample_dt_s'])
        return dz.DangerZone(model, geoms, traj, times)
    except dz.DangerZoneError as e:
        raise IntegrationError(f'danger zone: {e}')


def run_demo(cfg, out_arg):
    raw, res = load_inputs(cfg)
    stop_cfg = sg.load_config(rel(cfg['inputs']['stop_signal_config']))
    stop_cfg['signal']['risk_stop_threshold'] = cfg['risk']['stop_threshold']
    sg.validate_config(stop_cfg)
    out = sg.new_output_dir(out_arg, cfg)
    run = out.name
    stop_root = sg.output_root(stop_cfg)
    sig_run = sg.new_output_dir(stop_root / run, stop_cfg)
    zone = build_zone(cfg)
    buffers = sorted(cfg['zone']['buffers_m'])
    rows_by_buf, recs_all, checks, marks = {}, [], {}, {}
    for b in buffers:
        rows, recs, ck, mk = run_synthetic(zone, cfg, stop_cfg, b, sig_run / f'synthetic_buffer_{int(round(b * 100)):03d}cm')
        rows_by_buf[b] = rows
        recs_all += recs
        checks.update({f'synthetic_{int(round(b * 100))}cm.{k}': v for k, v in ck.items()})
        marks[f'{b:.2f}'] = mk
    m1, m2 = marks[f'{buffers[0]:.2f}'], marks[f'{buffers[-1]:.2f}']
    checks['buffer_compare.outer_stops_no_later_than_inner'] = (m2['first_effective_stop_after_initial_release_t_s'] is not None and
                                                                 (m1['first_effective_stop_after_initial_release_t_s'] is None or
                                                                  m2['first_effective_stop_after_initial_release_t_s'] <= m1['first_effective_stop_after_initial_release_t_s']))
    checks['buffer_compare.outer_risk_ge_inner_every_point'] = all(
        (a['risk'] or 0) <= (b['risk'] or 0) + 1e-12
        for a, b in zip([r for r in recs_all if r['buffer_m'] == buffers[0]], [r for r in recs_all if r['buffer_m'] == buffers[-1]]))
    guard = real_guard(cfg, raw, res)
    gs = guard['summary']['total']
    checks['real_guard.all_not_evaluated'] = all(r['base_status'] == 'not_evaluated' and r['risk'] is None and r['xyz_base'] is None for r in guard['records']) and \
        gs['not_evaluated'] == gs['detections'] == len(guard['records']) and gs['detections'] > 0
    rg_rows, rg_checks = run_real_mock(guard, stop_cfg, sig_run / 'real_guard_mock', cfg['real_guard']['mock_frames_per_camera'], cfg['real_guard']['mock_tick_s'])
    checks['real_guard.' + next(iter(rg_checks))] = rg_checks['real_guard_never_released_never_empty_no_persons']
    lat_rows, lat = measure_latency(zone, cfg, stop_cfg, sig_run / 'latency_signal')
    checks['latency.200_samples_observed'] = lat['n'] >= cfg['latency']['samples'] * 0.95 and lat['n_written'] == cfg['latency']['samples']
    # outputs
    all_rows = [r for b in buffers for r in rows_by_buf[b]]
    write_csv(out / 'timeline_risk_stop.csv', all_rows)
    write_csv(out / 'risk_records.csv', [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in recs_all])
    write_csv(out / 'real_guard_mock_timeline.csv', rg_rows)
    write_csv(out / 'latency_wallclock.csv', lat_rows)
    (out / 'comparison_10_20cm.svg').write_text(render_svg(rows_by_buf, cfg['risk']['stop_threshold'], buffers), encoding='utf-8')
    ok = all(checks.values())
    result = {'schema': SCHEMA, 'ticket': 'AIO-284', 'claim': CLAIM, 'calib': 'provisional', 'physical_stop': 'mock', 'safety_grade': 'not_safety_rated',
              'five_cm_status': 'unverified', 'passed_all_checks': ok, 'checks': checks, 'sync_note': SYNC_NOTE,
              'signal_schema_note': 'The Writer signal keeps its strict AIO-281 schema (synthetic=true is fixed there): signals are SIMULATED, real person state lives only in real_guard.',
              'risk_model': dict(cfg['risk'], definition=risk_components.__doc__, not_claimed='not a collision probability, not a safety guarantee'),
              'zone': {'buffers_m': buffers, 'sample_count': len(zone.times), 'first_t_s': zone.times[0], 'last_t_s': zone.times[-1],
                       'time_match_tol_s': cfg['zone']['time_match_tol_s'], 'sampled_instants_only': True},
              'synthetic': {'frame': 'base_link', 'unit': 'm / s', 'fixture': cfg['synthetic'], 'buffer_events': marks,
                            'timeline_rows': len(all_rows), 'risk_records': len(recs_all)},
              'real_guard': {k: guard[k] for k in ('definitions', 'source', 'summary')} | {'mock_example': rg_checks, 'mock_rows': len(rg_rows)},
              'latency_wallclock': lat,
              'stop_signal_dir': relstr(sig_run), 'python': sys.version.split()[0]}
    (out / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    (out / 'real_guard_audit.json').write_text(json.dumps(guard, indent=1, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    (out / 'report.md').write_text(report_md(result, rows_by_buf, buffers), encoding='utf-8')
    write_manifest(cfg, out, sig_run, run)
    return result


def report_md(r, rows_by_buf, buffers):
    m = r['synthetic']['buffer_events']
    L = ['# Stage 18 風險整合報告 (AIO-284)', '',
         '- 範圍：離線；synthetic（base_link／m／s 頭髖 fixture）與 real_guard（真偵測 head／hip 像素稽核）分開。calib=provisional、physical_stop=mock、非安全級、5 cm 未驗證。',
         '- 風險分數＝重疊×距離×速度 的可調分數，不是碰撞機率或安全保證。Writer 訊號固定 synthetic=true：訊號為模擬；真人狀態只在 real_guard（皆 not_evaluated，缺 T_base_phone）。',
         f'- {r["sync_note"]}', '', '## 風險定義與預設', '```', r['risk_model']['definition'].strip(), '```',
         '預設：' + ', '.join(f'{k}={v}' for k, v in r['risk_model'].items() if k not in ('definition', 'not_claimed')), '',
         '## 10／20 cm 事件', '| buffer m | 首次 risk≥閾值 t (s) | 初次解除後首次 effective_stop t (s) | 最後解除 t (s) |', '|---|---|---|---|']
    for k, v in m.items():
        L.append(f'| {k} | {v["first_risk_ge_threshold_t_s"]} | {v["first_effective_stop_after_initial_release_t_s"]} | {v["release_t_s"]} |')
    gs = r['real_guard']['summary']['total']
    L += ['', '## real_guard（AIO-279 既存偵測，未重跑模型）', f'- 總取樣 {gs["samples"]}，無偵測取樣 {gs["samples_without_detection"]}（無偵測≠確認無人），偵測人數 {gs["detections"]}。',
          f'- head 有效 {gs["head_measured"]}／缺 {gs["head_missing"]}；hip 有效 {gs["hip_measured"]}／缺 {gs["hip_missing"]}；base 風險 not_evaluated {gs["not_evaluated"]}（risk=null、xyz_base=null）。',
          '- head 代理：臉部 5 點（鼻、雙眼、雙耳）信心≥閾值者的像素均值；hip：左右髖兩點信心皆≥閾值才取中點，否則缺。不使用踝點或 board 投影。', '',
          '## 延遲（本機 wall-clock，非即時門檻）']
    lt = r['latency_wallclock']
    L += [f'- 寫入 {lt["n_written"]}、讀到 {lt["n"]}、漏讀 {lt["missed_by_poll"]}；p50 {lt["p50_ms"]} ms、p95 {lt["p95_ms"]} ms、max {lt["max_ms"]} ms；poll {lt["poll_interval_ms"]} ms；風險計算平均 {lt["risk_compute_ms_mean"]} ms。', '',
          '## 檢查', *[f'- {"PASS" if v else "FAIL"} {k}' for k, v in r['checks'].items()], '']
    return '\n'.join(L)


def write_manifest(cfg, out, sig_run, run):
    files = {}
    for base, label in ((out, 'output'), (sig_run, 'signal')):
        for p in sorted(base.rglob('*')):
            if p.is_file() and p.name != 'manifest.json':
                files[relstr(p)] = sha256_file(p)
    ins = cfg['inputs']
    man = {'schema': 'stage18-risk-integration-manifest/1', 'run': run, 'effective_cwd': str(Path.cwd()), 'git_head': git('rev-parse', 'HEAD'),
           'git_status_short': git('status', '--short').splitlines(),
           'inputs_sha256': {k: sha256_file(rel(ins[k])) for k in ('urdf', 'goal', 'stop_signal_config', 'real_raw_detections', 'real_result')},
           'code_sha256': {f'pipeline/{n}.py': sha256_file(ROOT / 'pipeline' / f'{n}.py') for n in ('stage18_risk_integration', 'stage18_danger_zone', 'stage18_stop_signal')},
           'config_sha256': sha256_file(ROOT / 'configs' / 'stage18_risk_integration.json'),
           'signal_dir_link': relstr(sig_run), 'outputs_sha256': files, 'manifest_note': 'manifest does not hash itself'}
    (out / 'manifest.json').write_text(json.dumps(man, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--demo', action='store_true', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--output-dir', required=True)
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
        result = run_demo(cfg, a.output_dir)
    except (IntegrationError, sg.SignalError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2
    print(json.dumps({'passed_all_checks': result['passed_all_checks'], 'checks': result['checks'], 'buffer_events': result['synthetic']['buffer_events'],
                      'real_guard_total': result['real_guard']['summary']['total'], 'latency_wallclock': result['latency_wallclock']}, indent=1))
    return 0 if result['passed_all_checks'] else 1


if __name__ == '__main__':
    sys.exit(main())
