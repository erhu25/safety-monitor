"""Stage 20 (AIO-308): continuous per-frame tracking and a MOCK stop signal while the recording is still running.

Pure logic, no camera, no model, no ROS, no ssh: the caller (tools/stage20_live.py `realtime` / `rt-rehearse`) feeds detections of new frames
(`RealtimeMonitor.ingest`) and calls `advance(now)`; the module runs the SAME per-frame core as the file / live evaluation
(stage20_sync_3d.FrameTracker: association, 3-D observation, global person id from AIO-307, Kalman filter, danger-zone score) and keeps one
decision state: clear / danger / unknown.

Rules (all of them are decisions of this stage, none is measured on a real site):
  danger   a person (global id) has a scored head / hip point inside the stop buffer, also with the conservative sigma shift; or a person that was
           last seen inside is not observed any more (held for lost_inside_hold_s, then dropped and logged).
  unknown  a configured camera is stale (no frame for source_stale_s) or disconnected; the arm pose is missing or stale; a detected person has no
           reliable 3-D position; a person has no scored point; the geometry step failed. UNKNOWN IS NEVER SAFE.
  clear    fresh sources, arm pose available, nobody inside, nobody lost inside, everybody detected localised and scored.
Stop (mock only): asserted on danger, and on unknown when stop_on_unknown (after the first usable frame). Released only after release_clear_frames
consecutive processed frames that are all `clear`; any person still in the zone, still held, or any unknown keeps it asserted.
The mock stop only appends rows to stop_events.jsonl: nothing is sent to the arm. physical_stop=mock, not safety rated.

Distance (AIO-334): every frame decision also carries `min_distance_m`, the CONTACT distance: the smallest distance of any scored body point (head / hip
keypoint estimate: a point, the body width is not modelled) to the solid link boxes of the arm at the CURRENT pose, as defined by
stage18_danger_zone.distance_to_obb (0 = on / inside the box; the stop buffers 0.10 / 0.20 m are NOT part of it). With the swept-zone arm of
stage22_closed_loop the score's `distance_m` is the minimum over the future 5 s samples, which is NOT contact, so `distance_current_m` is used; an
arm source without it (ArmTimeline) gives its window distance (`distance_basis` says which). No scored point = None = unknown, never 'far'.
The stop rules do not use it.

Bounded memory: per-camera backlog deque (max_backlog_frames, oldest dropped and counted). Timestamps must increase per camera and per processed frame;
violations are dropped and counted. Every processed frame writes its per-stage wall times to timings.jsonl (measured values; no latency limit is enforced).
"""
import collections
import json
import math
from pathlib import Path
import time

import numpy as np

import stage20_floor_single as FS
import stage20_predictive as PRED
import stage20_sync_3d as S
import stage20_warning as WARN

SCHEMA = 'stage20-realtime/1'
CAMERAS = S.CAMERAS
CLAIM = ('即時處理（錄製中逐幀）、暫定：停止只寫 mock 事件，不送手臂；T_base_phone 未經 5 cm 實測；影格時間是 ROG 接收時刻，擷取延遲與端到端延遲未量測；'
         '單機深度來自「上身直立」尺度假設；單機地板判定（AIO-370，啟用時）用估計的地板平面與假設的身體範圍，只判「夠遠」；不是安全級。')
CONFIG_KEYS = {'source_stale_s': 'a camera / the arm without a new sample for this long is stale', 'max_backlog_frames': 'per-camera frames waiting for pairing (oldest dropped)',
               'pair_tolerance_s': 'receive times of the two cameras this close are one moment', 'pair_wait_s': 'a frame waits this long for the other camera before it is processed alone', 'stop_buffer_m': 'danger = inside this buffer of the arm',
               'release_clear_frames': 'consecutive clear frames before a stop is released', 'lost_inside_hold_s': 'a person last seen inside stays a danger this long after it disappears',
               'stop_on_unknown': 'assert the mock stop on unknown too (true = fail-safe)',
               'max_frame_transfer_s': 'OPTIONAL (AIO-342, absent = check off): a frame whose bytes took longer than this to arrive (done - first byte, s) makes its source unusable = unknown until a frame within it arrives; a missing transfer time is unknown too'}


def check_config(rt, buffers):
    if not isinstance(rt, dict):
        raise S.StageError('config.realtime required')
    if rt.get('warning') is not None:
        try:
            WARN.check_params(rt['warning'])
        except (ValueError, TypeError, AttributeError) as e:
            raise S.StageError(str(e))
    if rt.get('single_view_floor') is not None:
        try:
            FS.check_params(rt['single_view_floor'])
        except (ValueError, TypeError, AttributeError) as e:
            raise S.StageError(str(e))
    cf = rt.get('confirm')
    if cf is not None:
        num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)      # noqa: E731
        whole = lambda v: isinstance(v, int) and not isinstance(v, bool)      # noqa: E731
        if not isinstance(cf, dict) or not isinstance(cf.get('enabled', True), bool) or not num(cf.get('buffer_m')) or not whole(cf.get('frames')) or not whole(cf.get('window_frames')):
            raise S.StageError('config.realtime.confirm needs enabled (true/false), buffer_m (number), frames and window_frames (integers)')
        if not isinstance(cf.get('sigma_shift', False), bool):
            raise S.StageError('config.realtime.confirm.sigma_shift must be true or false when present')
        if not (cf['buffer_m'] >= rt.get('stop_buffer_m', 0) and 1 <= cf['frames'] <= cf['window_frames'] <= 50):
            raise S.StageError('config.realtime.confirm: buffer_m must be >= stop_buffer_m and 1 <= frames <= window_frames <= 50')
        if not (num(cf.get('hold_s', 0.0)) and 0 <= cf.get('hold_s', 0.0) <= 10):
            raise S.StageError('config.realtime.confirm.hold_s must be a number of seconds in 0..10 when present')
    sv = rt.get('single_view_lenient')
    if sv is not None and (not isinstance(sv, dict) or not isinstance(sv.get('enabled'), bool)):
        raise S.StageError('config.realtime.single_view_lenient needs enabled (true/false)')
    if rt.get('predictive') is not None:
        try:
            PRED.check_params(rt['predictive'])
        except (ValueError, TypeError, AttributeError) as e:
            raise S.StageError(str(e))
    for k in ('source_stale_s', 'pair_wait_s', 'pair_tolerance_s', 'lost_inside_hold_s'):
        if not isinstance(rt.get(k), (int, float)) or isinstance(rt.get(k), bool) or not math.isfinite(rt[k]) or rt[k] <= 0:
            raise S.StageError(f'config.realtime.{k} must be a finite number > 0')
    for k in ('max_backlog_frames', 'release_clear_frames'):
        if not isinstance(rt.get(k), int) or isinstance(rt.get(k), bool) or rt[k] < 1:
            raise S.StageError(f'config.realtime.{k} must be an integer >= 1')
    if 'max_frame_transfer_s' in rt and (not isinstance(rt['max_frame_transfer_s'], (int, float)) or isinstance(rt['max_frame_transfer_s'], bool)
                                         or not math.isfinite(rt['max_frame_transfer_s']) or rt['max_frame_transfer_s'] <= 0):
        raise S.StageError('config.realtime.max_frame_transfer_s must be a finite number > 0 when present')
    if not isinstance(rt.get('stop_on_unknown'), bool):
        raise S.StageError('config.realtime.stop_on_unknown must be true or false')
    if rt.get('stop_buffer_m') not in buffers:
        raise S.StageError(f'config.realtime.stop_buffer_m must be one of the stage 18 buffers {buffers}')


def contact_distance(score):
    """(metres, basis) of one point's score for the CONTACT check, or (None, None). Never the swept future minimum when the current one exists."""
    d = score.get('distance_current_m')
    if d is not None:
        return (float(d), 'current_pose') if math.isfinite(d) and d >= 0 else (None, None)
    d = score.get('distance_m')
    return (float(d), 'arm_window') if isinstance(d, (int, float)) and math.isfinite(d) and d >= 0 else (None, None)


HARD_DANGER = ('inside', 'lost_while_inside_held')      # AIO-370 confirm rule: these engage at once; every other danger reason needs repeated frames


class MockStop:
    """The only 'stop' of this stage: rows in stop_events.jsonl. Nothing leaves the machine."""

    def __init__(self, path=None, clock=time.monotonic):
        self.path, self.clock, self.events, self.engaged = path, clock, [], False

    def _emit(self, kind, **kw):
        ev = {'event': kind, 'clock_s': self.clock(), 'wall_ns': time.time_ns(), 'physical_stop': 'mock', **kw}
        self.events.append(ev)
        if self.path is not None:
            with open(self.path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(ev, ensure_ascii=False) + '\n')
        return ev

    def assert_stop(self, **kw):
        if not self.engaged:
            self.engaged = True
            return self._emit('stop_asserted', **kw)

    def release(self, **kw):
        if self.engaged:
            self.engaged = False
            return self._emit('stop_released', **kw)


class RealtimeMonitor:
    """cams: {camera: CameraModel}; base: the stage 20 base config (filter / observation / association / detection / identity); c18: stage 18 config;
    score_fn(xyz, speed, tau) -> (score, reason) like stage20_live.live_score; rt: config.realtime; cameras: the cameras that must deliver."""

    def __init__(self, cams, base, c18, score_fn, rt, cameras=CAMERAS, out_dir=None, clock=time.monotonic, planes=None, arm_fresh_fn=None, stop=None, predictor=None, warning=None, warring=None, floor_single=None):
        check_config(rt, [float(b) for b in c18['zone']['buffers_m']])
        self.rt, self.clock, self.cameras = dict(rt), clock, tuple(cameras)
        self.base, self.rg, self.mid_conf = base, c18['real_guard'], base['association']['min_keypoint_confidence']
        self.timers = collections.defaultdict(float)
        self.score_fn = score_fn
        self.tracker = S.FrameTracker(cams, base, self._timed_score, planes, keep=False)
        self.ids = {c: S.LocalIdAssigner(c, base['detection']['pairing']) for c in CAMERAS}
        self.queue = {c: collections.deque() for c in self.cameras}
        self.arm_fresh_fn = arm_fresh_fn
        # AIO-357: predictor(tau, now) -> estimated arm envelope (stage20_predictive.arm_envelope). rt['predictive'] present and enabled = the decision consumes it.
        pc = rt.get('predictive')
        self.pred_params = PRED.check_params(pc) if pc and pc.get('enabled', True) else None
        self.predictor = predictor
        # AIO-358: warning release gate. warning = object with read(now) -> {'status': clear|person|unknown, ...} (stage20_warning.FixtureWarningReader).
        # rt['warning'] enabled = the mock stop is released only while the warning says clear (fresh); no reader then = unknown = never released. Absent / disabled = old behaviour.
        wc = rt.get('warning')
        self.warning_on = bool(wc and wc.get('enabled'))
        self.warning = warning
        self.last_warning = None
        self.warring = warring      # AIO-367: stage20_warring_writer.WarringWriter or None (local file output only)
        self.frame_pred_danger = {}        # person -> predicted-overlap record of the newest processed frame
        # AIO-370 (Owner 2026-12-16): rt['confirm'] enabled = only a point inside stop_buffer_m (the forced-stop distance), a source fault and a person lost while
        # inside engage the stop at once; every other person-derived trigger (inside confirm.buffer_m, predicted overlap, seen but not located / not scored /
        # no prediction) must show in `frames` of the newest `window_frames` processed frames first. It never delays a release and changes nothing once engaged.
        cf = rt.get('confirm')
        self.confirm = dict(cf) if cf and cf.get('enabled', True) else None
        self.soft_hist = collections.deque(maxlen=self.confirm['window_frames'] if self.confirm else 1)
        # AIO-370 (Owner 2026-12-16T14:12Z): confirm.hold_s = buffer time. A person-derived trigger (also a point inside stop_buffer_m) engages the stop only
        # after the non-clear episode has lasted hold_s; an episode ends after 2 clear frames in a row. Source faults still engage at once. 0 / absent = no hold.
        self.hold_since, self.hold_gap = None, 0
        # AIO-370 (same decision): single_view_lenient enabled = a person only ONE phone locates counts only when its ESTIMATED position is inside stop_buffer_m:
        # no buffer zone, no conservative shift, no predictive check; a detection one phone sees without any position is recorded and does not count.
        self.sv_lenient = bool((rt.get('single_view_lenient') or {}).get('enabled'))
        self.frame_single, self.frame_ignored = set(), 0
        # AIO-370: stage20_floor_single.FloorSingleView or None. A person ONE phone sees without a reliable 3-D position stays `unknown` unless this judges it FAR
        # (ankles on the floor plane, conservative distance to the arm above the candidate threshold). None = AIO-308 behaviour. It never makes anyone a danger
        # and never touches a person that has a global id (two-phone path, torso prior, predictive rule: unchanged).
        self.floor_single = floor_single
        self.frame_floor = []              # floor-single records of the newest processed frame
        self.out = Path(out_dir) if out_dir else None
        if self.out is not None:
            self.out.mkdir(parents=True, exist_ok=False)
        self.stop = stop or MockStop(self.out / 'stop_events.jsonl' if self.out else None, clock)
        self.stop_key = str(float(rt['stop_buffer_m']))
        self.last_t = {c: None for c in self.cameras}      # newest accepted sample time per camera (also the stale clock)
        self.disconnected = {c: False for c in self.cameras}
        self.slow = {c: None for c in self.cameras}       # AIO-342: None ok | 'slow' | 'missing' (newest accepted frame of the camera)
        self.persons = {}                                  # global id -> {'state', 'last_tau', 'last_inside_tau'}
        self.last_tau, self.clear_run, self.started, self._logged, self.frame_reasons = None, 0, False, None, set()
        self.status, self.reasons = 'starting', ['no_frame_yet']
        self.source_end_s = None
        self.counts = collections.Counter()
        self.stats = {'ingest_to_decision_wall_s': [], 'ids_ms': [], 'track_ms': [], 'score_ms': [], 'decide_ms': [], 'detect_ms': [], 'total_ms': [], 'read_ms': [], 'queue_ms': []}
        self.first_stop = None

    # ---------------------------------------------------------------- helpers
    def _timed_score(self, xyz, speed, tau):
        t0 = time.perf_counter()
        try:
            return self.score_fn(xyz, speed, tau)
        finally:
            self.timers['score'] += time.perf_counter() - t0

    def _log(self, name, doc):
        if self.out is not None:
            with open(self.out / name, 'a', encoding='utf-8') as f:
                f.write(json.dumps(doc, ensure_ascii=False) + '\n')

    # ---------------------------------------------------------------- input
    def mark_disconnected(self, cam, now):
        """The source reported a disconnect: the camera cannot be called safe until a new sample arrives."""
        if cam in self.disconnected:
            self.disconnected[cam] = True
            self.counts[f'disconnect_{cam}'] += 1

    def ingest(self, cam, sample):
        """sample = {'t': receive time (session s), 'dets': [{'bbox_xyxy', 'keypoints': [17 x {x, y, confidence} | None]}], 'detect_ms': optional}.
        Returns True when accepted into the backlog."""
        t = sample.get('t')
        if cam not in self.queue or not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t):
            self.counts['rejected_bad_input'] += 1
            return False
        if self.last_t[cam] is not None and t <= self.last_t[cam]:
            self.counts[f'rejected_non_monotonic_{cam}'] += 1
            return False
        t0 = time.perf_counter()
        s = {'t': t, 'tau': t, 'camera': cam, 'dets': sample['dets'], 'detect_ms': sample.get('detect_ms'), 'read_ms': sample.get('read_ms'), 'queue_ms': sample.get('queue_ms'),
         'ingest_clock_s': self.clock()}
        try:
            self.ids[cam].assign(s)
            for d in s['dets']:
                if len(d['keypoints']) != 17:
                    raise ValueError('expected 17 keypoints')
                d['hh'] = S.head_hip(d['keypoints'], self.rg)
                d['mid'] = S.midpoints(d['keypoints'], self.mid_conf)
        except (ValueError, KeyError, TypeError):
            self.counts['rejected_bad_input'] += 1
            return False
        s['ids_ms'] = (time.perf_counter() - t0) * 1e3
        self.last_t[cam] = t
        self.disconnected[cam] = False
        lim = self.rt.get('max_frame_transfer_s')
        if lim is not None:
            x = sample.get('transfer_s')
            ok = isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0
            self.slow[cam] = 'missing' if not ok else ('slow' if x > lim else None)
            if self.slow[cam]:
                self.counts[f'frame_{self.slow[cam]}_{cam}'] += 1
        q = self.queue[cam]
        if len(q) >= self.rt['max_backlog_frames']:
            q.popleft()
            self.counts[f'dropped_backlog_{cam}'] += 1
        q.append(s)
        self.counts[f'ingested_{cam}'] += 1
        return True

    # ---------------------------------------------------------------- pairing
    def _next_frame(self, now, flush=False):
        heads = {c: q[0] for c, q in self.queue.items() if q}
        if not heads:
            return None
        c0 = min(heads, key=lambda c: heads[c]['t'])
        h = heads[c0]
        tol = self.rt['pair_tolerance_s']
        others = [c for c in self.queue if c != c0]
        for c in others:
            if self.queue[c] and abs(self.queue[c][0]['t'] - h['t']) <= tol:
                self.queue[c0].popleft()
                o = self.queue[c].popleft()
                fr = {'left': None, 'right': None}
                fr[c0], fr[c] = h, o
                return {'tau': max(h['t'], o['t']), **fr, 'paired': True}
        waiting = [c for c in others if not self.queue[c] and not self._stale(c, now) and not self.disconnected[c]]
        later = [c for c in others if self.queue[c] and self.queue[c][0]['t'] > h['t'] + tol]
        if not flush and waiting and not later and now < h['t'] + self.rt['pair_wait_s']:
            return None
        self.queue[c0].popleft()
        return {'tau': h['t'], 'left': h if c0 == 'left' else None, 'right': h if c0 == 'right' else None, 'paired': False}

    def _stale(self, cam, now):
        t = self.last_t[cam]
        return t is None or now - t > self.rt['source_stale_s']

    # ---------------------------------------------------------------- decision
    def _frame_state(self, rows, tau):
        """Per processed frame: person states and frame-level unknown reasons from the tracker rows."""
        reasons, seen = set(), {}
        sk = self.stop_key
        self.frame_floor, judged = [], set()
        self.frame_single, self.frame_ignored = set(), 0
        if self.sv_lenient:      # persons every row of this frame locates from one phone only
            nv = {}
            for r in rows:
                if r['person'] is not None:
                    nv[r['person']] = max(nv.get(r['person'], 0), len(r.get('members') or {}))
            self.frame_single = {p for p, n in nv.items() if n <= 1}
        for r in rows:
            pid = r['person']
            if pid is None:
                if id(r['group']) in judged:      # one judgement per detection group (the rows are per body point)
                    continue
                judged.add(id(r['group']))
                if not self._floor_far(r, tau):
                    if self.sv_lenient and len(r.get('members') or {}) == 1:      # one phone, no position: cannot be called near; recorded, not counted
                        self.frame_ignored += 1
                        self.counts['single_view_unlocated_not_counted'] += 1
                    else:
                        reasons.add('person_without_reliable_3d_position')
                continue
            st = seen.setdefault(pid, {'inside': False, 'outside': False, 'points': {}, 'dist': None, 'dist_basis': None, 'dist_link': None})
            if r.get('score') is None:
                if r.get('score_reason') == 'arm_pose_unavailable':
                    reasons.add('arm_pose_unavailable')
                st['points'][r['point']] = 'unscored:' + str(r.get('score_reason') or r['est']['status'])
                continue
            inside = bool(r['score']['buffers'][sk]['inside'])
            dist, basis = contact_distance(r['score'])
            if dist is not None and (st.get('dist') is None or dist < st['dist']):
                st['dist'], st['dist_basis'], st['dist_link'] = dist, basis, r['score'].get('nearest_link')      # the link box that distance is measured to
            cs = r.get('score_conservative')
            lenient = pid in self.frame_single
            if lenient:
                cs = None
            if self.confirm is not None and not self.confirm.get('sigma_shift', False):
                cs = None      # confirm.sigma_shift false: both distances are judged on the ESTIMATED position only (the uncertainty shift is not added)
            if cs is not None and cs['buffers'][sk]['inside']:
                if self.confirm is None:
                    inside = True
                elif not inside:      # confirm rule: inside ONLY with the conservative sigma shift (the estimate itself is outside) is not a forced stop; it needs repeated frames
                    st['near'] = True
            if self.confirm is not None and not inside and not lenient:      # the buffer zone: nearer than confirm.buffer_m (current pose, also with the conservative shift)
                dc = contact_distance(cs)[0] if cs is not None else None
                if min([d for d in (dist, dc) if d is not None], default=math.inf) <= self.confirm['buffer_m'] + 1e-9:
                    st['near'] = True
            st['inside' if inside else 'outside'] = True
            st['points'][r['point']] = 'inside' if inside else 'outside'
        for pid, st in seen.items():
            if st['inside']:
                st['state'] = 'inside'
            elif st['outside']:
                st['state'] = 'outside'
            else:
                st['state'] = 'unknown'
                reasons.add('person_not_scored')
        return seen, reasons

    def _floor_far(self, row, tau):
        """AIO-370: True only when the single-phone floor rule judges this unlocated detection FAR from the arm. Everything else (rule off, seen by both
        phones, no ankles, no plane, no arm pose, not far enough, any error) is False = the caller keeps `unknown`."""
        if self.floor_single is None:
            return False
        members = row.get('members') or {}
        if len(members) != 1:
            rec = {'camera': None, 'tau': tau, 'method': 'single_view_floor', 'state': 'refused', 'reason': 'not_a_single_camera_detection'}
        else:
            cam, det = next(iter(members.items()))
            try:
                rec = self.floor_single.judge(cam, det, self._timed_score, tau)
            except Exception as e:      # noqa: BLE001  a failure of the extra rule must never become "far"
                rec = {'camera': cam, 'tau': tau, 'method': 'single_view_floor', 'state': 'refused', 'reason': f'error:{type(e).__name__}'}
                self.counts['floor_single_error'] += 1
        rec['local_pids'] = row.get('local_pids')
        self.frame_floor.append(rec)
        self.counts[f"floor_single_{rec['state']}"] += 1
        self._log('floor_single.jsonl', rec)
        return rec['state'] == 'far'

    def _predictive(self, motion, rows, tau, now):
        """AIO-357: estimated arm range vs estimated person range for the newest frame. Returns (danger {pid: check}, unknown reasons, log record | None).
        The CURRENT-pose decision is untouched (a danger there stays a danger); this only adds `predicted_overlap` danger and `*_prediction_unavailable` unknown."""
        if self.pred_params is None:
            return {}, set(), None
        env = self.predictor(tau, now) if self.predictor is not None else {'available': False, 'reason': 'arm_no_source', 'basis': 'estimated'}
        pids = {r['person'] for r in rows if r.get('person') is not None and r.get('score') is not None} - self.frame_single
        per, danger, unknown = [], {}, set()
        by_key = {(m['global_id'], m['point']): m for m in motion}
        for pid in sorted(pids):
            checks = []
            for pt in ('head', 'hip'):
                rec = by_key.get((pid, pt))
                if rec is None or not rec.get('valid'):
                    continue      # this point has no valid observation in this frame: the existing scoring rules already speak for it
                c = PRED.person_check(env, rec, float(self.rt['stop_buffer_m']), tau, use_sigma=self.confirm is None or bool(self.confirm.get('sigma_shift', False)))
                checks.append({'point': pt, **c})
            if not checks:
                continue
            states = {c['state'] for c in checks}
            for c in checks:
                if c['state'] == 'unknown':
                    unknown.add(c['reason'])
            if 'danger' in states:
                danger[pid] = min((c for c in checks if c['state'] == 'danger'), key=lambda c: c['min_clearance_m'])
            per.append({'person': pid, 'state': 'danger' if 'danger' in states else ('unknown' if 'unknown' in states else 'clear'), 'points': checks})
        doc = {'event': 'predictive', 'tau': tau, 'now_s': now, 'basis': 'estimated', 'params': {k: self.pred_params[k] for k in ('horizon_s', 'max_step_s', 'diff_max_dt_s')},
               'arm': PRED.public(env), 'persons': per, 'unknown_reasons': sorted(unknown), 'danger_persons': sorted(danger)}
        if not env.get('available') and pids:
            unknown.add('arm_prediction_unavailable:' + str(env.get('reason')))
        return danger, unknown, doc

    def _decide(self, now, tau, frame_seen=None, frame_reasons=None, from_frame=False, pred=None):
        if from_frame:
            self.frame_reasons = set(frame_reasons or ())
            self.frame_pred_danger = dict((pred or ({}, set()))[0])
            self.frame_reasons |= set((pred or ({}, set()))[1])
        """Merge the frame result with the persistent person registry and the source state; update the stop. Returns the decision record."""
        t0 = time.perf_counter()
        rt = self.rt
        danger, unknown = [], set(self.frame_reasons)      # the newest frame's reasons stay until a newer frame replaces them
        for pid, c in self.frame_pred_danger.items():      # AIO-357: estimated future overlap of the newest frame (current-pose danger is judged below, unchanged)
            danger.append({'person': pid, 'why': 'predicted_overlap'})
        if frame_seen is not None:
            for pid, st in frame_seen.items():
                p = self.persons.setdefault(pid, {'state': None, 'last_tau': None, 'last_inside_tau': None})
                p['state'], p['last_tau'] = st['state'], tau
                p['near'] = bool(st.get('near'))
                if st['state'] == 'inside':
                    p['last_inside_tau'] = tau
        for pid, p in list(self.persons.items()):
            seen_now = p['last_tau'] == self.last_tau        # seen in the newest processed frame
            if p['state'] == 'inside' and not seen_now:
                if now - p['last_tau'] <= rt['lost_inside_hold_s']:
                    danger.append({'person': pid, 'why': 'lost_while_inside_held'})
                else:
                    self.counts['lost_inside_hold_expired'] += 1
                    self._log('decisions.jsonl', {'event': 'lost_inside_hold_expired', 'person': pid, 'last_seen_tau': p['last_tau'], 'tau': tau, 'hold_s': rt['lost_inside_hold_s']})
                    del self.persons[pid]
            elif p['state'] == 'inside':
                danger.append({'person': pid, 'why': 'inside'})
            elif p.get('near') and seen_now:
                danger.append({'person': pid, 'why': 'inside_buffer_zone'})
            elif p['state'] == 'unknown' and seen_now:
                unknown.add('person_not_scored')
            elif not seen_now and now - (p['last_tau'] if p['last_tau'] is not None else now) > self.tracker.identity.params['retention_s']:
                del self.persons[pid]
        for c in self.cameras:
            if self.last_t[c] is None:
                unknown.add(f'source_never_delivered:{c}')
            elif self.disconnected[c]:
                unknown.add(f'source_disconnected:{c}')
            elif self._stale(c, now):
                unknown.add(f'source_stale:{c}')
            elif self.slow[c] == 'slow':
                unknown.add(f'source_slow_transfer:{c}')
            elif self.slow[c] == 'missing':
                unknown.add(f'source_transfer_time_missing:{c}')
        if self.arm_fresh_fn is not None and not self.arm_fresh_fn(now):
            unknown.add('arm_pose_unavailable')
        if danger:
            status, reasons = 'danger', sorted({d['why'] for d in danger}) + sorted(unknown)
        elif unknown:
            status, reasons = 'unknown', sorted(unknown)
        else:
            status, reasons = 'clear', []
        wr = None
        if self.warning_on:      # a warning never lowers a danger / unknown: it can only keep the stop engaged (counted clear frames restart)
            wr = self.warning.read(now) if self.warning is not None else {'status': 'unknown', 'reason': 'warning_no_source', 'source_time_s': None, 'age_s': None, 'basis': 'fixture'}
            self.last_warning = wr
        gate_ok = wr is None or wr['status'] == 'clear'
        if from_frame:
            self.started = True
            self.clear_run = self.clear_run + 1 if (status == 'clear' and gate_ok) else 0
        elif status != 'clear' or not gate_ok:
            self.clear_run = 0
        self.status, self.reasons = status, reasons
        ev = None
        fail_safe = status == 'danger' or (status == 'unknown' and rt['stop_on_unknown'] and self.started)
        pending, cinfo = False, None
        if self.confirm is not None:
            hard = sorted({d['why'] for d in danger if d['why'] in HARD_DANGER} | {u for u in unknown if u.startswith('source_') or u == 'arm_pose_unavailable'})
            if from_frame:
                self.soft_hist.append(status != 'clear' and not hard)
            engaged = self.stop.engaged or (self.warring is not None and self.warring.human)
            fault = [h for h in hard if h not in HARD_DANGER]
            hold = float(self.confirm.get('hold_s', 0.0) or 0.0)
            if from_frame and not fault:
                if status != 'clear':
                    self.hold_since, self.hold_gap = (tau if self.hold_since is None else self.hold_since), 0
                else:
                    self.hold_gap += 1
                    if self.hold_gap >= 2:
                        self.hold_since = None
            held_s = None if self.hold_since is None else max(0.0, now - self.hold_since)
            waiting = hold > 0 and (held_s is None or held_s < hold)
            pending = bool(status != 'clear' and not fault and not engaged and ((not hard and sum(self.soft_hist) < self.confirm['frames']) or waiting))
            cinfo = {'pending': pending, 'hard': hard, 'soft_frames': int(sum(self.soft_hist)), 'need': self.confirm['frames'], 'window': self.confirm['window_frames'],
                     'hold_s': hold, 'held_s': held_s}
            if pending:
                fail_safe = False
                self.counts['confirm_pending_decision'] += 1
        dists = [(st['dist'], pid, st['dist_basis'], st.get('dist_link')) for pid, st in (frame_seen or {}).items() if st.get('dist') is not None]
        nd = min(dists, key=lambda x: x[0], default=None)
        info = {'min_distance_m': None if nd is None else nd[0], 'min_distance_person': None if nd is None else nd[1], 'distance_basis': None if nd is None else nd[2], 'min_distance_link': None if nd is None else nd[3],
                'status': status, 'reasons': reasons, 'tau': tau, 'now_s': now, 'persons_in_danger': [d['person'] for d in danger],
                'persons_tracked': {k: v['state'] for k, v in self.persons.items()}, 'frames_ingested': sum(self.counts[f'ingested_{c}'] for c in self.cameras),
                'source_ended': self.source_end_s is not None}
        if fail_safe:
            ev = self.stop.assert_stop(tau=tau, now_s=now, status=status, reasons=reasons, persons_in_danger=info['persons_in_danger'],
                                       frames_ingested=info['frames_ingested'], source_ended=info['source_ended'])
            if ev is not None and self.first_stop is None:
                self.first_stop = ev
        elif self.stop.engaged and status == 'clear' and gate_ok and self.clear_run >= rt['release_clear_frames']:
            ev = self.stop.release(tau=tau, now_s=now, clear_frames=self.clear_run)
        info['stop_engaged'] = self.stop.engaged
        info['warning'] = wr
        info['release_held_by_warning'] = bool(self.stop.engaged and status == 'clear' and not gate_ok)
        info['clear_run'] = self.clear_run
        info['stop_event'] = None if ev is None else ev['event']
        info['confirm'] = cinfo
        if self.sv_lenient:
            info['single_view'] = {'located_single_only': sorted(self.frame_single), 'unlocated_not_counted': self.frame_ignored}
        info['warring'] = None if self.warring is None else self.warring.update((status == 'clear' or pending) and gate_ok, tau=tau, from_frame=from_frame, reason=(reasons[0] if reasons else ('warning_gate' if not gate_ok else '')), now=now)
        self.timers['decide'] += time.perf_counter() - t0
        return info

    # ---------------------------------------------------------------- driver
    def advance(self, now, flush=False):
        """Process every frame that is ready, then re-evaluate source freshness at `now`. Returns the decision records made."""
        out = []
        while True:
            fr = self._next_frame(now, flush)
            if fr is None:
                break
            wall0 = time.perf_counter()
            self.timers.clear()
            if self.last_tau is not None and fr['tau'] <= self.last_tau:
                self.counts['dropped_non_monotonic_frame'] += 1
                continue
            t_track = time.perf_counter()
            try:
                rows = self.tracker.step(fr)
                for m in self.tracker.last_motion:      # AIO-356: output only, the decision below does not read it
                    self._log('person_motion.jsonl', m)
                seen, reasons = self._frame_state(rows, fr['tau'])
                pred = self._predictive(self.tracker.last_motion, rows, fr['tau'], now)
                if pred[2] is not None:
                    self._log('predictive.jsonl', pred[2])
            except S.StageError as e:
                self.frame_floor = []
                rows, seen, reasons, pred = [], {}, {'geometry_error'}, None
                self.counts['geometry_error'] += 1
                self._log('decisions.jsonl', {'event': 'geometry_error', 'tau': fr['tau'], 'error': str(e)})
            except ValueError as e:      # identity / tracker refused the timestamp
                self.frame_floor = []
                rows, seen, reasons, pred = [], {}, {'tracker_rejected_frame'}, None
                self.counts['tracker_rejected_frame'] += 1
                self._log('decisions.jsonl', {'event': 'tracker_rejected_frame', 'tau': fr['tau'], 'error': str(e)})
            track_s = time.perf_counter() - t_track
            self.last_tau = fr['tau']
            info = self._decide(now, fr['tau'], seen, reasons, from_frame=True, pred=pred)
            info['predictive'] = None if pred is None or pred[2] is None else {'danger_persons': pred[2]['danger_persons'], 'unknown_reasons': pred[2]['unknown_reasons'], 'arm_available': pred[2]['arm']['available'], 'basis': 'estimated'}
            info['cameras_in_frame'] = [c for c in CAMERAS if fr[c] is not None]
            if self.floor_single is not None:      # AIO-370: what the single-phone floor rule said about the unlocated detections of this frame (far = not counted as unknown)
                info['floor_single'] = [{k: f.get(k) for k in ('camera', 'state', 'reason', 'conservative_m', 'axis_distance_m', 'spread_m', 'clear_distance_m')} for f in self.frame_floor]
            members = [fr[c] for c in CAMERAS if fr[c] is not None]
            tim = {'tau': fr['tau'], 'cameras': info['cameras_in_frame'],
                   'detect_ms': max([m['detect_ms'] for m in members if m.get('detect_ms') is not None], default=None),
                   'read_ms': max([m['read_ms'] for m in members if m.get('read_ms') is not None], default=None),
                   'queue_ms': max([m['queue_ms'] for m in members if m.get('queue_ms') is not None], default=None),
                   'ids_ms': sum(m.get('ids_ms', 0.0) for m in members), 'track_ms': (track_s - self.timers.get('score', 0.0)) * 1e3, 'score_ms': self.timers.get('score', 0.0) * 1e3,
                   'decide_ms': self.timers.get('decide', 0.0) * 1e3, 'process_ms': (time.perf_counter() - wall0) * 1e3,
                   'wait_in_backlog_s': max(0.0, now - fr['tau']), 'clock_s': self.clock()}
            self._log('timings.jsonl', tim)
            for k, v in (('detect_ms', tim['detect_ms']), ('read_ms', tim['read_ms']), ('queue_ms', tim['queue_ms']), ('track_ms', tim['track_ms']), ('score_ms', tim['score_ms']), ('decide_ms', tim['decide_ms']),
                         ('total_ms', tim['process_ms']), ('ingest_to_decision_wall_s', tim['wait_in_backlog_s'])):
                if v is not None:
                    self.stats[k].append(v)
            self._log('decisions.jsonl', {'event': 'frame', **info})
            self.counts['frames_processed'] += 1
            out.append(info)
        if not out:      # nothing new to process: only source freshness / arm freshness can have changed
            info = self._decide(now, self.last_tau if self.last_tau is not None else now, from_frame=False)
            if info['stop_event'] or info['status'] != self._logged:
                self._log('decisions.jsonl', {'event': 'tick', **info})
            self._logged = info['status']
            out.append(info)
        return out

    def finish(self, now):
        """The source ended (recording over). Flushes the backlog and writes realtime_summary.json."""
        self.source_end_s = now
        self.advance(now, flush=True)
        if self.warring is not None:
            self.warring.close('source_ended')
        summary = self.summary()
        if self.out is not None:
            S.wjson(self.out / 'realtime_summary.json', summary)
        return summary

    def summary(self):
        def st(v):
            if not v:
                return None
            a = np.asarray(v, float)
            return {'n': int(a.size), 'median': float(np.median(a)), 'p95': float(np.percentile(a, 95)), 'max': float(a.max())}
        fs = self.first_stop
        return {'schema': SCHEMA, 'claim': CLAIM, 'physical_stop': 'mock', 'config': {k: self.rt.get(k) for k in CONFIG_KEYS},
                'config_meaning': CONFIG_KEYS, 'warning_gate': {'enabled': self.warning_on, 'last': self.last_warning, 'claim': WARN.CLAIM if self.warning_on else None}, 'counts': dict(sorted(self.counts.items())), 'final_status': self.status, 'final_reasons': self.reasons,
                'stop_engaged_at_end': self.stop.engaged, 'stop_events': len(self.stop.events),
                'first_stop': None if fs is None else {k: fs.get(k) for k in ('tau', 'now_s', 'reasons', 'frames_ingested', 'source_ended')},
                'first_stop_before_source_end': None if fs is None or self.source_end_s is None else not fs.get('source_ended'),
                'source_end_s': self.source_end_s,
                'single_view_floor': None if self.floor_single is None else self.floor_single.public(),
                'measured_stage_times': {k: st(v) for k, v in self.stats.items()},
                'measured_stage_times_note': 'measured on this run only (ms of the processing stages; ingest_to_decision_wall_s = receive time to decision, includes pair wait); not a latency claim, no limit is enforced'}
