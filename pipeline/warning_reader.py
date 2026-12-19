"""AIO-358 (stage 2-C): FIXTURE warning reader for the mock release gate. Read-only, local file only.

The real warning (file / topic / schema / writer / meaning of clear) is UNKNOWN: nothing in this repo or on the arm computer was inspected. This module therefore
defines a minimal FIXTURE schema and reads ONE explicitly named local file. It never opens a ROS topic, a socket or an arm path and invents no production path.
Every record must say it is a fixture and synthetic, otherwise it is refused: a real file is never mistaken for it.

Record (one JSON object, rewritten by the test / rehearsal feeder as it likes):
  {"schema": "stage20-warning-fixture/1", "fixture": true, "synthetic": true,
   "state": "person_present" | "clear", "person": <bool>, "clear": <bool>,
   "source_time_s": <finite number>, "time_base": "session_s"}
  state / person / clear must agree (clear <=> person false <=> clear true). source_time_s is the writer's time in the SAME session seconds the frames use (time_base).

Result of read(now): {'status': 'clear' | 'person' | 'unknown', 'reason', 'source_time_s', 'age_s'}. Only a fresh, parsable, non-regressing record that says
the person is gone is 'clear'. No source / unreadable / not marked fixture / bad schema / stale / from the future / time going backwards = 'unknown'. There is no default clear.
"""
import json
import math
import os
from pathlib import Path

SCHEMA = 'stage20-warning-fixture/1'
TIME_BASE = 'session_s'
MAX_BYTES = 4096
FUTURE_TOLERANCE_S = 0.05
CLAIM = 'FIXTURE / SYNTHETIC warning (AIO-358): the real warning source is unknown; this is not data from the arm computer; mock only.'


def check_params(p):
    if not isinstance(p, dict) or p.get('enabled') is not True and p.get('enabled') is not False:
        raise ValueError('config.realtime.warning.enabled must be true or false')
    a = p.get('max_age_s')
    if not isinstance(a, (int, float)) or isinstance(a, bool) or not math.isfinite(a) or a <= 0:
        raise ValueError('config.realtime.warning.max_age_s must be a finite number > 0')
    return {'enabled': p['enabled'], 'max_age_s': float(a)}


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def parse(text):
    """-> (record, None) or (None, reason). Strict."""
    try:
        d = json.loads(text)
    except (ValueError, RecursionError):
        return None, 'warning_unparseable'
    if not isinstance(d, dict):
        return None, 'warning_unparseable'
    if d.get('fixture') is not True or d.get('synthetic') is not True:
        return None, 'warning_not_marked_fixture'
    if d.get('schema') != SCHEMA:
        return None, 'warning_bad_schema'
    if d.get('time_base') != TIME_BASE:
        return None, 'warning_bad_time_base'
    if not _num(d.get('source_time_s')):
        return None, 'warning_bad_source_time'
    st, person, clear = d.get('state'), d.get('person'), d.get('clear')
    if st not in ('person_present', 'clear') or not isinstance(person, bool) or not isinstance(clear, bool):
        return None, 'warning_bad_state'
    if not (person == (st == 'person_present') and clear == (st == 'clear') and person != clear):
        return None, 'warning_inconsistent_state'
    return d, None


class FixtureWarningReader:
    """path None = no source (always unknown). One reader per run: it remembers the newest source time to detect time going backwards."""

    def __init__(self, path, max_age_s):
        self.path = None if path is None else Path(path)
        self.max_age_s = float(max_age_s)
        self.newest = None          # newest accepted source time
        self.regressed = False

    def _raw(self):
        if self.path is None:
            return None, 'warning_no_source'
        try:
            if not self.path.is_file():
                return None, 'warning_missing'
            if self.path.stat().st_size > MAX_BYTES:
                return None, 'warning_unparseable'
            return self.path.read_text(encoding='utf-8'), None
        except (OSError, UnicodeDecodeError):
            return None, 'warning_unreadable'

    def read(self, now):
        text, why = self._raw()
        if why:
            return self._u(why)
        rec, why = parse(text)
        if why:
            return self._u(why)
        t = float(rec['source_time_s'])
        if self.newest is not None and t < self.newest:
            self.regressed = True
            return self._u('warning_time_regressed', t, now)
        if self.newest is None or t > self.newest:
            self.newest, self.regressed = t, False
        elif self.regressed:                  # the same old time again after a regression: still not a newer record
            return self._u('warning_time_regressed', t, now)
        age = now - t
        if age < -FUTURE_TOLERANCE_S:
            return self._u('warning_from_the_future', t, now)
        if age > self.max_age_s:
            return self._u('warning_stale', t, now)
        return {'status': 'clear' if rec['state'] == 'clear' else 'person', 'reason': None if rec['state'] == 'clear' else 'warning_person_present',
                'source_time_s': t, 'age_s': age, 'basis': 'fixture'}

    @staticmethod
    def _u(reason, t=None, now=None):
        return {'status': 'unknown', 'reason': reason, 'source_time_s': t, 'age_s': None if t is None or now is None else now - t, 'basis': 'fixture'}


def write_fixture(path, state, source_time_s, **override):
    """Test / rehearsal helper: writes a record atomically (tmp + rename). `override` replaces / adds keys (used to build bad records)."""
    doc = {'schema': SCHEMA, 'fixture': True, 'synthetic': True, 'state': state, 'person': state == 'person_present', 'clear': state == 'clear',
           'source_time_s': source_time_s, 'time_base': TIME_BASE}
    doc.update(override)
    p = Path(path)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(doc), encoding='utf-8')
    os.replace(tmp, p)
    return doc


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
# AIO-365: reader for the Owner's REPORTED warring file format (Owner text of 2026-12-15, never verified by an agent; nothing was read from the arm computer).
#   /home/jacob/cvfinalproject_ws/warring/timestamp<YYYYMMDDHHMM>, one line `Human,true` or `Human,false`, NO time field inside.
# Unknown: who writes it, how often, what `false` means, which clock names the file. The file name (10:52) and the Owner's mtime (22:52 +08:00) contradict each other.
# Therefore: the event time is the file mtime (an OFFLINE ASSUMPTION), the name is only a cross-check, `true` = person present (assumed), and `false` is NOT clear
# unless the caller switches on false_means_clear, an explicit MOCK assumption. Everything else is unknown. No default clear.
import re

OWNER_BASIS = 'owner_text_synthetic'
OWNER_LINE = re.compile(r'\AHuman,(true|false)\r?\n?\Z')
OWNER_NAME = re.compile(r'\Atimestamp(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})\Z')
OWNER_NAME_TZ_S = 8 * 3600          # Owner states +08:00; assumption
OWNER_NAME_TOLERANCE_S = 120.0      # the name has minute resolution


def owner_name_epoch_s(name):
    """Epoch seconds the file NAME claims (naive local time read as +08:00), or None when the name is not timestamp<12 digits>."""
    import calendar
    m = OWNER_NAME.match(name)
    if not m:
        return None
    y, mo, d, h, mi = (int(x) for x in m.groups())
    try:
        return calendar.timegm((y, mo, d, h, mi, 0)) - OWNER_NAME_TZ_S
    except (ValueError, OverflowError):
        return None


class OwnerFileWarningReader:
    """One explicitly named local file in the Owner's format. read(now): now is session seconds; session_epoch_s is the wall epoch that session second 0 stands for
    (offline assumption, the only way to compare an mtime with the frame clock). false_means_clear=False (default): `Human,false` is unknown. True: MOCK ASSUMPTION."""

    def __init__(self, path, max_age_s, session_epoch_s, false_means_clear=False):
        self.path = None if path is None else Path(path)
        self.max_age_s, self.session_epoch_s = float(max_age_s), float(session_epoch_s)
        self.false_means_clear = bool(false_means_clear)
        self.newest = None
        self.regressed = False

    @staticmethod
    def _u(reason, t=None, now=None):
        return {'status': 'unknown', 'reason': reason, 'source_time_s': t, 'age_s': None if t is None or now is None else now - t, 'basis': OWNER_BASIS}

    def read(self, now):
        if self.path is None:
            return self._u('warning_no_source')
        try:
            if not self.path.is_file():
                return self._u('warning_missing')
            st = self.path.stat()
            if st.st_size > MAX_BYTES:
                return self._u('warning_unparseable')
            text = self.path.read_text(encoding='utf-8')
        except (OSError, UnicodeDecodeError):
            return self._u('warning_unreadable')
        m = OWNER_LINE.match(text)
        if not m:
            return self._u('warning_unparseable')
        mtime = st.st_mtime_ns / 1e9
        t = mtime - self.session_epoch_s                 # mtime in session seconds
        name_t = owner_name_epoch_s(self.path.name)
        if name_t is not None and abs(mtime - name_t) > OWNER_NAME_TOLERANCE_S:
            return self._u('warning_name_mtime_mismatch', t, now)
        if self.newest is not None and t < self.newest:
            self.regressed = True
            return self._u('warning_time_regressed', t, now)
        if self.newest is None or t > self.newest:
            self.newest, self.regressed = t, False
        elif self.regressed:
            return self._u('warning_time_regressed', t, now)
        age = now - t
        if age < -FUTURE_TOLERANCE_S:
            return self._u('warning_from_the_future', t, now)
        if age > self.max_age_s:
            return self._u('warning_stale', t, now)
        if m.group(1) == 'true':
            return {'status': 'person', 'reason': 'warning_person_present', 'source_time_s': t, 'age_s': age, 'basis': OWNER_BASIS}
        if not self.false_means_clear:
            return {'status': 'unknown', 'reason': 'warning_false_unconfirmed', 'source_time_s': t, 'age_s': age, 'basis': OWNER_BASIS}
        return {'status': 'clear', 'reason': None, 'source_time_s': t, 'age_s': age, 'basis': OWNER_BASIS + '+MOCK_false_means_clear'}
