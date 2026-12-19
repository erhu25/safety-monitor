"""Stage 18 slice 1 (AIO-281): offline atomic stop-signal JSON writer, mock arm-side reader, debounce and latency evidence.

Offline only: no real arm, no ROS, no /set_event, no remote destination. All inputs are explicitly SYNTHETIC base_link test data;
nothing here says a real person was localised. physical_stop is always "mock"; the signal is NOT safety rated; calib is provisional.
Conservative design (tunable offline, not a real-machine stop policy): stop takes effect immediately; release needs N consecutive
frames confirmed empty; low-risk persons / occluded / unknown / invalid frames never count as empty; a lost link (TTL) means effective_stop=true.
Exit codes: 0 demo passed all checks; 1 a demo check failed; 2 config / output-boundary error.
"""
import argparse
import csv
import datetime as dt
import json
import logging
import math
import os
from pathlib import Path
import re
import statistics
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger('stage18_stop_signal')

SCHEMA = 'stage18-stop-signal/1'
CONFIG_SCHEMA = 'stage18-stop-signal-config/1'
STATE_NAME = 'latest.json'
TMP_NAME = '.latest.json.tmp'
HISTORY_DIR = 'history'
FRAME_STATUSES = ('confirmed_empty', 'persons', 'occluded', 'unknown', 'invalid')
UNKNOWN_STATUSES = ('occluded', 'unknown', 'invalid')
POINTS = ('head', 'hip')
REQUIRED_KEYS = {'schema', 'seq', 'time_utc', 'stop', 'persons', 'calib', 'physical_stop', 'safety_grade', 'synthetic',
                 'frame_status', 'clear_count', 'clear_required', 'heartbeat'}
CLAIM = ('SYNTHETIC offline mock: not a real person localisation, not safety rated, physical_stop=mock, calib=provisional; '
         'latency numbers are local wall-clock only, no real-machine latency or hard real-time claim.')


class SignalError(Exception):
    """Invalid signal / config / output boundary. .code is a stable machine reason."""

    def __init__(self, code, msg=''):
        super().__init__(f'{code}: {msg}' if msg else code)
        self.code = code


# ---------------------------------------------------------------- config / boundary
def _num(d, k, lo=None, hi=None, positive=False):
    v = d.get(k)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise SignalError('config', f'{k} must be a finite number')
    if (positive and v <= 0) or (lo is not None and v < lo) or (hi is not None and v > hi):
        raise SignalError('config', f'{k} out of range')
    return float(v)


def load_config(path):
    try:
        cfg = json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=_no_const)
    except (OSError, ValueError) as e:
        raise SignalError('config', f'cannot read {path}: {e}')
    if not isinstance(cfg, dict) or cfg.get('schema') != CONFIG_SCHEMA:
        raise SignalError('config', 'wrong config schema')
    return validate_config(cfg)


def validate_config(cfg):
    s, r, d = cfg.get('signal'), cfg.get('reader'), cfg.get('demo')
    if not all(isinstance(x, dict) for x in (s, r, d)) or not isinstance(cfg.get('output_root'), str):
        raise SignalError('config', 'signal/reader/demo/output_root required')
    _num(s, 'ttl_s', positive=True)
    _num(s, 'future_tolerance_s', lo=0)
    _num(s, 'heartbeat_s', positive=True)
    _num(s, 'risk_stop_threshold', lo=0, hi=1)
    _num(s, 'max_file_bytes', positive=True)
    n = s.get('clear_frames_n')
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise SignalError('config', 'clear_frames_n must be an int >= 1')
    for k in ('stop_on_unknown', 'effective_stop_on_timeout'):
        if not isinstance(s.get(k), bool):
            raise SignalError('config', f'{k} must be bool')
    if s['heartbeat_s'] >= s['ttl_s']:
        raise SignalError('config', 'heartbeat_s must be < ttl_s or a healthy writer looks lost')
    _num(r, 'poll_interval_s', positive=True)
    for k in ('tick_s', 'link_loss_s', 'latency_write_interval_s'):
        _num(d, k, positive=True)
    if d['link_loss_s'] <= s['ttl_s']:
        raise SignalError('config', 'demo link_loss_s must exceed ttl_s')
    ls = d.get('latency_samples')
    if isinstance(ls, bool) or not isinstance(ls, int) or ls < 1:
        raise SignalError('config', 'latency_samples must be int >= 1')
    return cfg


def _no_const(name):
    raise ValueError(f'non-finite constant {name}')


def output_root(cfg):
    p = Path(cfg['output_root'])
    return (p if p.is_absolute() else ROOT / p).resolve()


def _check_inside(path, root, allow_root=False):
    """Resolve path and require it inside root, no ':'/URL-like remote form, no symlink component below root."""
    raw = str(path)
    if re.match(r'^[^/]*:', raw) or raw.startswith('//'):
        raise SignalError('boundary', f'remote-looking path rejected: {raw}')
    p = Path(path)
    p = p if p.is_absolute() else Path.cwd() / p
    p = Path(os.path.normpath(p))
    try:
        rel = p.relative_to(root)
    except ValueError:
        raise SignalError('boundary', f'{p} is outside {root}')
    if not rel.parts and not allow_root:
        raise SignalError('boundary', 'output must be a new sub-directory of the output root')
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise SignalError('boundary', f'symlink component rejected: {cur}')
    return p


def new_output_dir(path, cfg):
    """CLI entry: a directory that does not exist yet, strictly inside output_root. Created here."""
    root = output_root(cfg)
    p = _check_inside(path, root)
    if p.exists() or p.is_symlink():
        raise SignalError('boundary', f'output directory already exists: {p}')
    p.mkdir(parents=True)
    return p


# ---------------------------------------------------------------- schema
def parse_time(s):
    if not isinstance(s, str):
        raise SignalError('bad_time', 'time_utc must be a string')
    try:
        t = dt.datetime.fromisoformat(s)
    except ValueError:
        raise SignalError('bad_time', f'unparseable time_utc {s!r}')
    if t.tzinfo is None or t.utcoffset() != dt.timedelta(0):
        raise SignalError('bad_timezone', 'time_utc must carry an explicit UTC offset (Z or +00:00)')
    return t


def fmt_time(t):
    if t.tzinfo is None:
        raise SignalError('bad_timezone', 'naive datetime')
    return t.astimezone(dt.timezone.utc).isoformat(timespec='microseconds').replace('+00:00', 'Z')


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_person(p):
    if not isinstance(p, dict) or set(p) != {'id', 'point', 'conflict_segment', 'risk', 'xyz_base'}:
        raise SignalError('bad_schema', 'person keys must be id, point, conflict_segment, risk, xyz_base')
    pid = p['id']
    if isinstance(pid, bool) or not (isinstance(pid, int) and pid >= 0 or isinstance(pid, str) and pid):
        raise SignalError('bad_schema', 'person id must be a non-negative int or non-empty string')
    if p['point'] not in POINTS:
        raise SignalError('bad_schema', 'person point must be head|hip')
    if not isinstance(p['conflict_segment'], str) or not p['conflict_segment']:
        raise SignalError('bad_schema', 'conflict_segment must be a non-empty string')
    if not _finite(p['risk']) or not 0 <= p['risk'] <= 1:
        raise SignalError('non_finite', 'risk must be finite within [0, 1]')
    xyz = p['xyz_base']
    if not isinstance(xyz, list) or len(xyz) != 3 or not all(_finite(c) for c in xyz):
        raise SignalError('non_finite', 'xyz_base must be 3 finite numbers')


def validate_signal(sig, cfg):
    """Schema + internal consistency only (no freshness / ordering)."""
    scfg = cfg['signal']
    if not isinstance(sig, dict) or set(sig) != REQUIRED_KEYS:
        raise SignalError('bad_schema', 'unexpected or missing top-level keys')
    if sig['schema'] != SCHEMA:
        raise SignalError('bad_schema', 'wrong schema id')
    if isinstance(sig['seq'], bool) or not isinstance(sig['seq'], int) or sig['seq'] < 1:
        raise SignalError('bad_schema', 'seq must be an int >= 1')
    parse_time(sig['time_utc'])
    for k in ('stop', 'synthetic', 'heartbeat'):
        if not isinstance(sig[k], bool):
            raise SignalError('bad_schema', f'{k} must be bool')
    if sig['calib'] != 'provisional' or sig['physical_stop'] != 'mock' or sig['safety_grade'] != 'not_safety_rated':
        raise SignalError('bad_schema', 'calib/physical_stop/safety_grade must be provisional/mock/not_safety_rated')
    if sig['frame_status'] not in FRAME_STATUSES:
        raise SignalError('bad_schema', 'unknown frame_status')
    for k in ('clear_count', 'clear_required'):
        if isinstance(sig[k], bool) or not isinstance(sig[k], int) or sig[k] < 0:
            raise SignalError('bad_schema', f'{k} must be an int >= 0')
    if not isinstance(sig['persons'], list):
        raise SignalError('bad_schema', 'persons must be a list')
    for p in sig['persons']:
        validate_person(p)
    if (sig['frame_status'] == 'persons') != bool(sig['persons']):
        raise SignalError('bad_schema', 'persons list must be non-empty exactly when frame_status=persons')
    # consistency: a signal may never turn a known risk / unknown frame into "run"
    if not sig['stop']:
        if any(p['risk'] >= scfg['risk_stop_threshold'] for p in sig['persons']):
            raise SignalError('unsafe_inconsistent', 'stop=false with a person at/above the risk threshold')
        if scfg['stop_on_unknown'] and sig['frame_status'] in UNKNOWN_STATUSES:
            raise SignalError('unsafe_inconsistent', 'stop=false on an occluded/unknown/invalid frame')
    return sig


def loads_signal(data, cfg):
    if len(data) > cfg['signal']['max_file_bytes']:
        raise SignalError('too_large', f'{len(data)} bytes')
    try:
        sig = json.loads(data.decode('utf-8'), parse_constant=_no_const)
    except (ValueError, UnicodeDecodeError) as e:
        raise SignalError('invalid_json', str(e))
    return validate_signal(sig, cfg)


# ---------------------------------------------------------------- writer
class Frame:
    """One perception frame. status in FRAME_STATUSES; persons only for status=persons."""

    def __init__(self, status, persons=()):
        self.status = status
        self.persons = list(persons)


def _fsync_write(path, data, mode):
    with open(path, mode) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


class Writer:
    """Debounced stop-state machine + atomic JSON publisher. All files stay inside signal_dir (inside output_root)."""

    def __init__(self, signal_dir, cfg, now):
        self.cfg = cfg
        self.root = output_root(cfg)
        self.dir = _check_inside(signal_dir, self.root)
        (self.dir / HISTORY_DIR).mkdir(parents=True, exist_ok=True)
        self.seq = self._recover_seq()
        self.stop = True            # conservative start: nothing confirmed empty yet
        self.clear_count = 0
        self.status = 'unknown'
        self.persons = []
        self.last_key = None
        self.last_emit = None
        self.last_time = None
        self._emit(now, heartbeat=False)

    def _recover_seq(self):
        """seq never goes backwards across restarts: continue from the highest seq seen in latest.json or history."""
        best = 0
        latest = self.dir / STATE_NAME
        if latest.exists():
            best = loads_signal(latest.read_bytes(), self.cfg)['seq']   # corrupt state -> raises, never silently resets
        for h in (self.dir / HISTORY_DIR).glob('*.json'):
            m = re.fullmatch(r'(\d{8})\.json', h.name)
            if not m:
                raise SignalError('boundary', f'unexpected file in history: {h.name}')
            best = max(best, int(m.group(1)))
        return best

    def submit(self, frame, now):
        """Apply one frame; publish on semantic change or heartbeat due. Returns the signal written or None."""
        if self.last_time is not None and now < self.last_time:
            raise SignalError('clock_backwards', 'writer time must not go backwards')
        scfg = self.cfg['signal']
        status, persons = frame.status, list(frame.persons)
        try:
            if status not in FRAME_STATUSES:
                raise SignalError('bad_schema', 'unknown frame status')
            for p in persons:
                validate_person(p)
            if (status == 'persons') != bool(persons):
                raise SignalError('bad_schema', 'persons/status mismatch')
        except SignalError:
            status, persons = 'invalid', []      # invalid input is never published as data and never counts as empty
        if status == 'persons' and any(p['risk'] >= scfg['risk_stop_threshold'] for p in persons):
            self.stop, self.clear_count = True, 0
        elif status == 'confirmed_empty':
            self.clear_count += 1
            if self.clear_count >= scfg['clear_frames_n']:
                self.stop = False
        else:                                    # low-risk person / occluded / unknown / invalid: never counts as empty
            self.clear_count = 0
            if status in UNKNOWN_STATUSES and scfg['stop_on_unknown']:
                self.stop = True
        self.status, self.persons = status, persons
        key = json.dumps([self.stop, self.status, self.persons], sort_keys=True)
        if key != self.last_key:
            return self._emit(now, heartbeat=False)
        if (now - self.last_emit).total_seconds() >= scfg['heartbeat_s']:
            return self._emit(now, heartbeat=True)
        self.last_time = now
        return None

    def _emit(self, now, heartbeat):
        scfg = self.cfg['signal']
        self.seq += 1
        sig = {'schema': SCHEMA, 'seq': self.seq, 'time_utc': fmt_time(now), 'stop': self.stop, 'persons': self.persons,
               'calib': 'provisional', 'physical_stop': 'mock', 'safety_grade': 'not_safety_rated', 'synthetic': True,
               'frame_status': self.status, 'clear_count': self.clear_count, 'clear_required': scfg['clear_frames_n'],
               'heartbeat': heartbeat}
        validate_signal(sig, self.cfg)
        data = (json.dumps(sig, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')
        if not heartbeat:                        # immutable history: exclusive create, never overwritten
            _fsync_write(self.dir / HISTORY_DIR / f'{self.seq:08d}.json', data, 'xb')
        tmp = self.dir / TMP_NAME
        _fsync_write(tmp, data, 'wb')
        os.replace(tmp, self.dir / STATE_NAME)   # same directory => atomic rename
        self.last_key = json.dumps([self.stop, self.status, self.persons], sort_keys=True)
        self.last_emit = self.last_time = now
        return sig


# ---------------------------------------------------------------- reader
class Reader:
    """Mock arm-side reader. effective_stop is True unless a fresh, valid, in-order signal says stop=false."""

    def __init__(self, signal_dir, cfg):
        self.cfg = cfg
        self.path = Path(signal_dir) / STATE_NAME
        self.last_seq = 0
        self.last_bytes = None
        self.last_sig = None
        self.last_time = None

    def _result(self, status, effective, reason='', sig=None, new=False):
        return {'status': status, 'effective_stop': effective, 'reason': reason, 'seq': (sig or {}).get('seq'),
                'new': new}

    def _fail_stop(self):
        return True if self.cfg['signal']['effective_stop_on_timeout'] else bool(self.last_sig and self.last_sig['stop'])

    def poll(self, now):
        scfg = self.cfg['signal']
        try:
            with open(self.path, 'rb') as f:
                data = f.read(scfg['max_file_bytes'] + 1)
        except FileNotFoundError:
            return self._result('lost', self._fail_stop(), 'missing_file')
        except OSError as e:
            return self._result('rejected', True, f'read_error:{e.errno}')
        if data == self.last_bytes and self.last_sig is not None:
            return self._judge(self.last_sig, self.last_time, now, new=False)
        try:
            sig = loads_signal(data, self.cfg)
            t = parse_time(sig['time_utc'])
            if sig['seq'] <= self.last_seq:
                raise SignalError('seq_not_increasing', f"seq {sig['seq']} <= last accepted {self.last_seq}")
            age = (now - t).total_seconds()
            if age < -scfg['future_tolerance_s']:
                raise SignalError('future_time', f'signal is {-age:.3f}s ahead of reader clock')
        except SignalError as e:
            return self._result('rejected', True, e.code)
        if age > scfg['ttl_s']:
            return self._result('lost', self._fail_stop(), 'ttl_expired', sig)
        self.last_seq, self.last_bytes, self.last_sig, self.last_time = sig['seq'], data, sig, t
        return self._judge(sig, t, now, new=True)

    def _judge(self, sig, t, now, new):
        scfg = self.cfg['signal']
        age = (now - t).total_seconds()
        if age > scfg['ttl_s']:
            return self._result('lost', self._fail_stop(), 'ttl_expired', sig)
        return self._result('ok', bool(sig['stop']), '', sig, new)


# ---------------------------------------------------------------- demo
def percentile(values, p):
    s = sorted(values)
    return s[max(0, math.ceil(p * len(s)) - 1)]


def person(pid, point, seg, risk, xyz):
    return {'id': pid, 'point': point, 'conflict_segment': seg, 'risk': risk, 'xyz_base': list(xyz)}


HIGH = person(1, 'head', 'link3', 0.9, (0.45, 0.10, 1.55))      # SYNTHETIC base_link point
LOW = person(2, 'hip', 'link2', 0.1, (1.80, -0.60, 0.95))       # SYNTHETIC base_link point


def run_scenario(sig_dir, cfg):
    """Simulated-time scenario (deterministic). Returns (timeline rows, named check results)."""
    d, n = cfg['demo'], cfg['signal']['clear_frames_n']
    t0 = dt.datetime(2026, 12, 12, 0, 0, 0, tzinfo=dt.timezone.utc)
    tick = dt.timedelta(seconds=d['tick_s'])
    now = t0
    rows = []
    marks = {}
    writer = Writer(sig_dir, cfg, now)
    reader = Reader(sig_dir, cfg)

    def step(label, frame, silent=False):
        nonlocal now, writer
        now += tick
        if not silent:
            writer.submit(frame, now)
        r = reader.poll(now)
        rows.append({'sim_t_s': round((now - t0).total_seconds(), 3), 'phase': label, 'frame_status': frame.status if frame else 'none',
                     'writer_stop': writer.stop, 'writer_clear_count': writer.clear_count, 'seq': writer.seq,
                     'reader_status': r['status'], 'reader_reason': r['reason'], 'effective_stop': r['effective_stop']})
        return r

    E = Frame('confirmed_empty')
    r0 = reader.poll(now)
    marks['initial_stop'] = r0['effective_stop'] is True
    res = [step('initial_clear', E) for _ in range(n - 1)]
    marks['no_release_before_n_initial'] = all(r['effective_stop'] for r in res)
    r = step('initial_clear', E)
    marks['release_at_nth_initial'] = r['effective_stop'] is False
    r = step('risk', Frame('persons', [HIGH]))
    marks['risk_stops_immediately'] = r['effective_stop'] is True
    res = [step('partial_clear', E) for _ in range(n - 1)]
    marks['fewer_than_n_empty_keeps_stop'] = all(r['effective_stop'] for r in res)
    r = step('occluded', Frame('occluded'))
    marks['occlusion_resets_count'] = writer.clear_count == 0 and r['effective_stop'] is True
    res = [step('partial_clear_after_occlusion', E) for _ in range(n - 1)]
    marks['count_restarts_after_occlusion'] = all(r['effective_stop'] for r in res)
    step('low_risk_person', Frame('persons', [LOW]))
    marks['low_risk_person_resets_count'] = writer.clear_count == 0 and rows[-1]['effective_stop'] is True
    res = [step('final_clear', E) for _ in range(n - 1)]
    marks['no_release_before_n_final'] = all(r['effective_stop'] for r in res)
    r = step('final_clear', E)
    marks['release_at_nth_final'] = r['effective_stop'] is False
    for _ in range(int(0.6 / d['tick_s'])):   # healthy idle: heartbeats only
        r = step('idle_heartbeat', E)
    marks['heartbeat_keeps_released_not_lost'] = r['status'] == 'ok' and r['effective_stop'] is False
    seq_before_loss = writer.seq
    loss = [step('link_loss', None, silent=True) for _ in range(int(d['link_loss_s'] / d['tick_s']))]
    marks['link_loss_is_lost_and_stop'] = rows[-1]['reader_status'] == 'lost' and loss[-1]['effective_stop'] is True
    now += tick
    writer = Writer(sig_dir, cfg, now)        # writer restart: seq must continue, state starts conservative (stop)
    marks['restart_seq_continues'] = writer.seq > seq_before_loss
    r = reader.poll(now)
    rows.append({'sim_t_s': round((now - t0).total_seconds(), 3), 'phase': 'restart', 'frame_status': 'unknown',
                 'writer_stop': writer.stop, 'writer_clear_count': 0, 'seq': writer.seq, 'reader_status': r['status'],
                 'reader_reason': r['reason'], 'effective_stop': r['effective_stop']})
    marks['recovery_accepts_new_seq_stays_stop'] = r['status'] == 'ok' and r['effective_stop'] is True
    for _ in range(n):
        r = step('recovery_clear', E)
    marks['recovery_release_after_n'] = r['effective_stop'] is False
    hist = sorted((Path(sig_dir) / HISTORY_DIR).glob('*.json'))
    hseqs = [int(h.stem) for h in hist]
    marks['history_only_semantic_changes'] = 0 < len(hseqs) < writer.seq and hseqs == sorted(set(hseqs))
    return rows, marks, writer.seq, len(hseqs)


def measure_latency(sig_dir, cfg):
    """Real wall-clock write-to-first-accepted-read latency, local machine only (perf_counter, one process, reader thread)."""
    d, poll = cfg['demo'], cfg['reader']['poll_interval_s']
    n = d['latency_samples']
    writer = Writer(sig_dir, cfg, dt.datetime.now(dt.timezone.utc))
    reader = Reader(sig_dir, cfg)
    wrote, seen = {}, {}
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
        frame = Frame('persons', [HIGH]) if i % 2 == 0 else Frame('occluded')   # alternate => every write is a state change
        t = time.perf_counter()
        sig = writer.submit(frame, now)
        if sig is not None:
            wrote[sig['seq']] = t
        time.sleep(d['latency_write_interval_s'])
    time.sleep(poll * 6)
    stop_flag.set()
    th.join(timeout=2)
    rows = [{'seq': s, 'latency_ms': round((seen[s] - wrote[s]) * 1000, 4)} for s in sorted(wrote) if s in seen]
    lat = [r['latency_ms'] for r in rows]
    if not lat:
        raise SignalError('latency', 'no samples observed')
    stats = {'n_written': len(wrote), 'n': len(lat), 'missed_by_poll': len(wrote) - len(lat),
             'p50_ms': round(percentile(lat, 0.5), 4), 'p95_ms': round(percentile(lat, 0.95), 4), 'max_ms': round(max(lat), 4),
             'mean_ms': round(statistics.fmean(lat), 4), 'poll_interval_ms': poll * 1000,
             'write_interval_ms': d['latency_write_interval_s'] * 1000}
    return rows, stats


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run_demo(cfg, out_dir):
    out = new_output_dir(out_dir, cfg)
    sig_dir = out / 'signal'
    rows, marks, last_seq, n_hist = run_scenario(sig_dir, cfg)
    lat_rows, stats = measure_latency(out / 'latency_signal', cfg)
    write_csv(out / 'timeline_sim.csv', rows)
    write_csv(out / 'latency_wallclock.csv', lat_rows)
    ok = all(marks.values())
    result = {'schema': 'stage18-stop-signal-result/1', 'ticket': 'AIO-281', 'claim': CLAIM, 'passed_all_checks': ok,
              'checks': marks, 'signal_config': cfg['signal'], 'reader_config': cfg['reader'],
              'sim_time': {'note': 'simulated clock, deterministic; tick_s=%s' % cfg['demo']['tick_s'], 'last_seq': last_seq,
                           'history_files': n_hist, 'ticks': len(rows)},
              'latency_wallclock': dict(stats, note='real local wall-clock, same process, polling reader thread; '
                                        'expected ~ poll_interval/2 mean, bounded by poll interval + scheduler jitter; not real-machine latency'),
              'python': sys.version.split()[0]}
    (out / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--demo', action='store_true', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--output-dir', required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    try:
        cfg = load_config(args.config)
        result = run_demo(cfg, args.output_dir)
    except SignalError as e:
        LOG.error('error: %s', e)
        return 2
    LOG.info(json.dumps({'passed_all_checks': result['passed_all_checks'], 'latency_wallclock': result['latency_wallclock'],
                         'checks': result['checks']}, indent=2))
    return 0 if result['passed_all_checks'] else 1


if __name__ == '__main__':
    sys.exit(main())
