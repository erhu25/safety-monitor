"""AIO-367: LOCAL `warring` writer + reference reader (Owner decision 2026-12-15, supplement 04:40). Local files only: nothing is sent to the arm computer, no topic / action / service.

ONE atomic snapshot file `DIR/current.txt` (temp file in the same directory, fsync, os.replace), two lines, LF-terminated:
  Human,true|false
  v=1 session=<8 hex> seq=<n> wall_utc=<ISO8601Z> frame_n=<n> frame_tau=<s|-> input_age_s=<s|-> clear=<k>
seq grows with EVERY write (transition or heartbeat); frame_n counts distinct processed frames, frame_tau/input_age_s = newest sensor frame that went into the decision (session seconds)
and its age at write time, so "writer alive" (seq) and "sensor fresh" (frame_n, input_age_s) are separate facts. A one-line legacy parser reads line 1 only and gets NO replay
protection. events/timestamp<UTC YYYYMMDDHHMMSS>_<session>_<seq:06d> = copy of the snapshot on a transition only (never a real-time criterion).
true is written at start, on danger, unknown, stale input, source loss, write trouble, close. false only after the person has left and `clear_frames` (3) consecutive,
distinct, fresh clear frames. Heartbeat / repeated frames never count. The writer reads no file of its own output back. No thread: a hung loop or dead process stops the
heartbeat. Human,false only means "passed the CV clear gate", never an automatic resume command. All numbers are LOCAL ASSUMPTIONS, not measured sync delays. Synthetic / mock only.
"""
import json
import math
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

CLAIM = 'LOCAL warring writer (AIO-367): synthetic / mock evidence only; Owner sync, TMflow reading, sync delay and real pause/resume latency are NOT verified.'
SNAPSHOT_NAME, EVENT_DIR = 'current.txt', 'events'
STATES = ('Human,true', 'Human,false')
HEARTBEAT_S = 0.2            # local assumption; effective rate = max(this, the monitor's own loop period, unmeasured)
READ_TIMEOUT_S = 1.0         # = the arm-side reader's planned timeout; reader's own monotonic clock
READ_PERIOD_S = 0.1          # = the planned 10 Hz read
MAX_SYNC_DELAY_S = 0.5       # contract to be MEASURED by the Owner: heartbeat 0.2 + read 0.1 + sync 0.5 = 0.8 s < 1.0 s timeout; beyond = true
MAX_INPUT_AGE_S = 1.0        # newest sensor frame older than this at write time => true
CLEAR_FRAMES = 3
MAX_EVENTS = 200
KEYS = ('v', 'session', 'seq', 'wall_utc', 'frame_n', 'frame_tau', 'input_age_s', 'clear')


def _f(x):
    return '-' if x is None else f'{x:.3f}'


class WarringWriter:
    def __init__(self, out_dir, heartbeat_s=HEARTBEAT_S, clear_frames=CLEAR_FRAMES, max_input_age_s=MAX_INPUT_AGE_S, max_events=MAX_EVENTS,
                 clock=time.monotonic, wall=time.time, write_fn=None):
        if not (isinstance(heartbeat_s, (int, float)) and math.isfinite(heartbeat_s) and heartbeat_s > 0):
            raise ValueError('heartbeat_s must be a finite number > 0')
        if not (isinstance(clear_frames, int) and not isinstance(clear_frames, bool) and clear_frames >= 1):
            raise ValueError('clear_frames must be an integer >= 1')
        self.dir, self.hb, self.need, self.max_age, self.max_events = Path(out_dir), float(heartbeat_s), clear_frames, max_input_age_s, max_events
        self.clock, self.wall = clock, wall
        self._write_fn = write_fn or self._atomic_write       # test hook for write failures
        self.session, self.seq = uuid.uuid4().hex[:8], 0
        self.human, self.clear_run, self.last_tau, self.frame_n, self.input_age = True, 0, None, 0, None
        self.last_write_t, self.write_errors, self.last_error, self.closed = None, 0, None, False
        self.log = []
        try:
            (self.dir / EVENT_DIR).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self._fail(e)
        self._emit('writer_start', event=True)

    def _atomic_write(self, path, text):
        tmp = path.with_name(f'.{path.name}.tmp.{self.session}')       # same directory -> rename stays atomic
        try:
            with open(tmp, 'w', encoding='ascii', newline='') as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _fail(self, e):
        self.write_errors += 1
        self.last_error = f'{type(e).__name__}: {e}'
        self.clear_run = 0           # after any write trouble the 3 clear frames start again

    def snapshot(self, utc):
        return (f'{"Human,true" if self.human else "Human,false"}\n'
                f'v=1 session={self.session} seq={self.seq} wall_utc={utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")} frame_n={self.frame_n} '
                f'frame_tau={_f(self.last_tau)} input_age_s={_f(self.input_age)} clear={self.clear_run}\n')

    def _emit(self, reason, event=False):
        """ONE atomic write of the whole snapshot (seq+1); optionally the event copy. True when current.txt was written."""
        self.seq += 1
        utc = datetime.fromtimestamp(self.wall(), timezone.utc)
        text = self.snapshot(utc)
        try:
            self._write_fn(self.dir / SNAPSHOT_NAME, text)
            if event:
                self._write_fn(self.dir / EVENT_DIR / f'timestamp{utc.strftime("%Y%m%d%H%M%S")}_{self.session}_{self.seq:06d}', text)
                self._prune()
        except OSError as e:
            self._fail(e)
            return False
        self.last_write_t = self.clock()
        return True

    def _prune(self):
        try:
            ev = sorted((p for p in (self.dir / EVENT_DIR).iterdir() if p.name.startswith('timestamp') and '_' in p.name), key=lambda p: (p.stat().st_mtime, p.name))
            for p in ev[:max(0, len(ev) - self.max_events)]:
                p.unlink()
        except OSError:
            pass

    def update(self, clear, tau=None, from_frame=False, reason='', now=None):
        """clear: the monitor says this decision is `clear` (fresh sources, nobody inside, release gate ok). tau: frame time (monitor session seconds).
        from_frame: a new processed frame (False = tick / heartbeat). now: the monitor's session seconds (input-age guard). Returns the row logged."""
        if self.closed:
            return None
        ref = tau if (from_frame and tau is not None) else self.last_tau
        self.input_age = None if (now is None or ref is None) else max(0.0, now - ref)
        aged = bool(clear and self.input_age is not None and self.input_age > self.max_age)
        if not clear or aged:
            self.clear_run = 0
            why = reason or ('input_stale' if aged else 'not_clear')
        else:
            why = 'clear_frame'
            if from_frame and tau is not None:
                if self.last_tau is None or tau > self.last_tau:
                    self.clear_run += 1
                elif tau < self.last_tau:
                    self.clear_run, why = 0, 'time_went_backwards'
                else:
                    why = 'repeated_frame_not_counted'
        if from_frame and tau is not None and (self.last_tau is None or tau > self.last_tau):
            self.last_tau = tau
            self.frame_n += 1
        want_human = not (self.clear_run >= self.need and why == 'clear_frame')
        changed = want_human != self.human
        self.human = want_human
        if changed or self.last_write_t is None or self.clock() - self.last_write_t >= self.hb:
            if not self._emit(why if changed else 'heartbeat', event=changed):
                self.human = True
        row = {'tau': tau, 'from_frame': from_frame, 'input_clear': bool(clear), 'clear_run': self.clear_run, 'human': self.human, 'reason': why, 'seq': self.seq,
               'file': 'Human,true' if self.human else 'Human,false', 'frame_n': self.frame_n, 'input_age_s': self.input_age, 'write_errors': self.write_errors}
        self.log.append(row)
        return row

    def close(self, reason='writer_closed'):
        """Clean end: true once more. After this no heartbeat exists."""
        if self.closed:
            return
        self.human, self.clear_run = True, 0
        self._emit(reason, event=True)
        self.closed = True


def parse_snapshot(raw):
    """-> (human: bool, fields: dict) or raises ValueError. Strict: exactly 2 LF-terminated ASCII lines, line 1 exact, line 2 = the 8 key=value fields in order."""
    if not isinstance(raw, bytes) or len(raw) > 4096:
        raise ValueError('size')
    t = raw.decode('ascii')
    if not t.endswith('\n') or t.count('\n') != 2:
        raise ValueError('lines')
    l1, l2 = t[:-1].split('\n')
    if l1 not in STATES:
        raise ValueError('state')
    kv = [x.split('=', 1) for x in l2.split(' ')]
    if [k[0] for k in kv] != list(KEYS) or any(len(k) != 2 or not k[1] for k in kv):
        raise ValueError('fields')
    d = {k: v for k, v in kv}
    if d['v'] != '1':
        raise ValueError('version')

    def num(name, kind=float, dash=False):
        if dash and d[name] == '-':
            return None
        x = kind(d[name])
        if not math.isfinite(x) or x < 0:
            raise ValueError(name)
        return x
    d['seq'], d['frame_n'], d['clear'] = num('seq', int), num('frame_n', int), num('clear', int)
    d['frame_tau'], d['input_age_s'] = num('frame_tau', dash=True), num('input_age_s', dash=True)
    if d['seq'] < 1:
        raise ValueError('seq')
    return l1 == 'Human,true', d


class WarringReader:
    """Reference reader (what the arm-side reader must do; Python so the rules are testable). read(now_mono) -> {'human': bool, 'reason': str}. human is True on anything unclear.
    Intended use: called every READ_PERIOD_S (10 Hz), timeout_s 1.0 on the reader's own monotonic clock. No wall clock, no mtime, no file name is used."""

    def __init__(self, directory, timeout_s=READ_TIMEOUT_S, max_input_age_s=MAX_INPUT_AGE_S, clear_frames=CLEAR_FRAMES):
        self.dir, self.timeout, self.max_age, self.need = Path(directory), timeout_s, max_input_age_s, clear_frames
        self.session = self.seq = self.frame_n = self.last_change = self.last_frame_change = None
        self.advances = 0

    def read(self, now):
        try:
            with open(self.dir / SNAPSHOT_NAME, 'rb') as f:
                raw = f.read(4097)
            human, d = parse_snapshot(raw)
        except (OSError, ValueError, UnicodeDecodeError):
            return {'human': True, 'reason': 'missing_or_invalid'}     # invalid or missing metadata never allows a resume
        if d['session'] != self.session:       # first read, writer restart, or an old / other-session file: freshness is proven again
            self.session, self.seq, self.frame_n, self.last_change, self.last_frame_change, self.advances = d['session'], d['seq'], d['frame_n'], now, now, 0
        elif d['seq'] > self.seq:
            if d['frame_n'] < self.frame_n:
                return {'human': True, 'reason': 'frame_n_went_backwards'}
            if d['frame_n'] > self.frame_n:
                self.last_frame_change = now
            self.seq, self.frame_n, self.last_change, self.advances = d['seq'], d['frame_n'], now, self.advances + 1
        elif d['seq'] < self.seq:
            return {'human': True, 'reason': 'seq_went_backwards'}
        if now - self.last_change > self.timeout:
            return {'human': True, 'reason': 'heartbeat_timeout'}        # duplicates (same seq) never refresh the timer
        if human:
            return {'human': True, 'reason': 'fresh'}
        if self.advances < 1:
            return {'human': True, 'reason': 'first_read_unconfirmed'}
        if d['input_age_s'] is None or d['input_age_s'] > self.max_age:
            return {'human': True, 'reason': 'input_stale'}              # heartbeat alive, sensor input old
        if d['clear'] < self.need or d['frame_n'] < self.need:
            return {'human': True, 'reason': 'clear_count_mismatch'}
        if now - self.last_frame_change > self.timeout:
            return {'human': True, 'reason': 'no_new_frame'}            # seq moves but frame_n does not
        return {'human': False, 'reason': 'fresh'}
