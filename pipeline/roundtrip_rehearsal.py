"""Stage 20 (AIO-309): reciprocating MOCK arm that follows the mock stop, and the report of one round-trip rehearsal.

Pure logic (no camera, no model, no ROS, no ssh). Used by tools/live_capture.py (`fake-arm`, `rt-roundtrip`) and by the tests.

* PhaseArm: the simulated arm is driven by a RUN PHASE (seconds of motion), not by the wall clock. The phase advances only while the arm is
  not stopped; a stop freezes the pose, a release continues from the paused phase (no jump). joint_1 = q0 + amplitude * sin(2 pi phase / period).
* StopFileWatcher: the mock channel. It follows stop_events.jsonl of the SAME run copy (written by RealtimeMonitor / MockStop) and says whether
  the last event is a stop_asserted (frozen) or stop_released / nothing (moving). Nothing leaves the machine; no robot, no ROS topic is involved.
* build_report: stop / resume events, arm events, the saved joint series, the synthetic-person ground truth and the per-stage timings of one run
  folder -> counts and p50 / p95 / max with the sample count n, and an explicit list of what is NOT covered.

Ground truth (labelled `synthetic`): the person of the rehearsal is a still image pair (one frame of the 1211 videos with the person, one without)
that the replay server shows during scheduled windows. The window times (wall clock, written before the run) are the ground truth for
"person present". The zone entry is the first arm sample inside a window whose pose puts the person's known base_link hip point inside the stop
buffer (person point from the offline 1211 file evaluation; arm pose from the saved arm series). It is a reference built from other inputs than
the realtime decision, but both use the same detector images, so it is not an independent measurement of detection accuracy.
"""
import json
import math
from pathlib import Path

import numpy as np

SCHEMA = 'stage20-roundtrip/1'
NOT_COVERED = [
    'phone capture / camera-to-host latency: the frame time is the receive time on this machine, so every latency starts at host receive, not at the person entering the phone image',
    'real arm, real controller, real stop: the freeze is a simulated arm process that reads a file; physical_stop=mock',
    'network / Wi-Fi / ssh to the arm PC',
    'the 5 cm position accuracy (T_base_phone is historical and unverified), single-phone depth accuracy',
    'a moving person: the synthetic person is a still image that appears and disappears (no walking, no pose change, no occlusion)',
]


class PhaseArm:
    """phase_s: seconds of motion. step(dt, frozen) advances the phase only when not frozen."""

    def __init__(self, amplitude_rad, period_s):
        if not (isinstance(amplitude_rad, (int, float)) and math.isfinite(amplitude_rad) and amplitude_rad >= 0):
            raise ValueError('amplitude_rad must be a finite number >= 0')
        if not (isinstance(period_s, (int, float)) and math.isfinite(period_s) and period_s > 0):
            raise ValueError('period_s must be a finite number > 0')
        self.amplitude, self.period, self.phase = float(amplitude_rad), float(period_s), 0.0

    def step(self, dt, frozen):
        if dt < 0:
            raise ValueError('dt must be >= 0')
        if not frozen:
            self.phase += dt
        return self.offset()

    def offset(self):
        return self.amplitude * math.sin(2 * math.pi * self.phase / self.period)

    def weight(self):
        """0 -> 1 -> 0 over one period (smooth, starts at rest): the share of the way from the start pose to the reach pose."""
        return 0.5 * (1.0 - math.cos(2 * math.pi * self.phase / self.period))

    def round_trips(self):
        """Full back-and-forth cycles completed (one period = out and back)."""
        return int(self.phase // self.period)


class StopFileWatcher:
    """frozen() = True when the newest event in the file is stop_asserted. Reads only when the file grew."""

    def __init__(self, path):
        self.path, self.size, self.last = Path(path), -1, None

    def poll(self):
        """Returns (frozen, last_event_dict | None)."""
        try:
            n = self.path.stat().st_size
        except OSError:
            return False, None
        if n != self.size:
            self.size = n
            try:
                lines = self.path.read_bytes().split(b'\n')
            except OSError:
                return self.last is not None and self.last['event'] == 'stop_asserted', self.last
            for ln in lines:
                if not ln.strip():
                    continue
                try:
                    d = json.loads(ln)
                except ValueError:
                    continue            # a half written line: the next poll sees it complete
                if isinstance(d, dict) and d.get('event') in ('stop_asserted', 'stop_released'):
                    self.last = d
        return self.last is not None and self.last['event'] == 'stop_asserted', self.last


def stats(values):
    v = [float(x) for x in values if x is not None and math.isfinite(x)]
    if not v:
        return {'n': 0, 'p50': None, 'p95': None, 'max': None}
    a = np.asarray(v)
    return {'n': int(a.size), 'p50': float(np.percentile(a, 50)), 'p95': float(np.percentile(a, 95)), 'max': float(a.max())}


def _jl(path):
    p = Path(path)
    if not p.is_file():
        return []
    out = []
    for ln in p.read_text(encoding='utf-8').splitlines():
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass
    return out


def build_report(run_dir, overlap_fn=None, grace_s=1.0):
    """run_dir: the run folder of an rt-roundtrip. overlap_fn(joints: dict) -> True when the synthetic person's point is inside the stop buffer
    of the arm at that pose (None = zone entry ground truth not computed). Returns the report dict (also written by write_report)."""
    run = Path(run_dir)
    truth = json.loads((run / 'synthetic_truth.json').read_text(encoding='utf-8'))
    stops = _jl(run / 'realtime' / 'stop_events.jsonl')
    arm_ev = _jl(run / 'arm_mock_events.jsonl')
    series = _jl(run / 'arm_series.jsonl')
    timings = _jl(run / 'realtime' / 'timings.jsonl')
    t0 = truth['t0_wall_ns']
    windows = [(int(t0 + w[0] * 1e9), int(t0 + w[1] * 1e9)) for w in truth['windows_s']]
    asserts = [e for e in stops if e['event'] == 'stop_asserted']
    releases = [e for e in stops if e['event'] == 'stop_released']
    frozen_ev = {e['trigger_wall_ns']: e for e in arm_ev if e['event'] == 'arm_frozen'}
    resumed_ev = {e['trigger_wall_ns']: e for e in arm_ev if e['event'] == 'arm_resumed'}
    hold_s = float(truth.get('lost_inside_hold_s') or 0.0)
    cycles, used_assert = [], set()
    for i, (on, off) in enumerate(windows):
        entry = None
        if overlap_fn is not None:
            for r in series:
                if on <= r['wall_ns'] <= off and not r.get('frozen') and overlap_fn(r['joints']):
                    entry = r['wall_ns']
                    break
        end = off + int((hold_s + grace_s) * 1e9)           # a person last seen inside is held lost_inside_hold_s after it disappears
        mine = [e for e in asserts if on <= e['wall_ns'] <= end and id(e) not in used_assert]
        used_assert.update(id(e) for e in mine)
        a = mine[0] if mine else None
        early = [e for e in releases if a is not None and a['wall_ns'] < e['wall_ns'] < off]          # released while the person is still there
        final = next((e for e in releases if a is not None and e['wall_ns'] >= off), None)
        fr = frozen_ev.get(a['wall_ns']) if a else None
        rs = resumed_ev.get(final['wall_ns']) if final else None
        cycles.append({
            'cycle': i + 1, 'ground_truth': 'synthetic', 'person_on_wall_ns': on, 'person_off_wall_ns': off,
            'zone_entry_wall_ns': entry, 'stop_asserted_wall_ns': a and a['wall_ns'], 'stop_reasons': a and a.get('reasons'),
            'arm_frozen_wall_ns': fr and fr['wall_ns'], 'stop_released_wall_ns': final and final['wall_ns'], 'arm_resumed_wall_ns': rs and rs['wall_ns'],
            'stop_episodes_in_window': len(mine), 'releases_while_person_present': len(early),
            'person_on_to_stop_s': None if a is None else (a['wall_ns'] - on) / 1e9,
            'zone_entry_to_stop_s': None if a is None or entry is None else (a['wall_ns'] - entry) / 1e9,
            'stop_to_arm_frozen_s': None if a is None or fr is None else (fr['wall_ns'] - a['wall_ns']) / 1e9,
            'person_off_to_release_s': None if final is None else (final['wall_ns'] - off) / 1e9,
            'release_to_arm_resumed_s': None if final is None or rs is None else (rs['wall_ns'] - final['wall_ns']) / 1e9,
            'frozen_pose': fr and fr.get('joints'), 'resumed_pose': rs and rs.get('joints'),
            'resumed_from_frozen_pose': None if fr is None or rs is None else bool(max(abs(fr['joints'][k] - rs['joints'][k]) for k in fr['joints']) <= 1e-9),
            'phase_frozen_s': fr and fr.get('phase_s'), 'phase_resumed_s': rs and rs.get('phase_s')})
    # every stop / release of the whole run against the arm events (not only the first stop of a window)
    all_freeze = [(frozen_ev[e['wall_ns']]['wall_ns'] - e['wall_ns']) / 1e6 for e in asserts if e['wall_ns'] in frozen_ev]
    all_resume = [(resumed_ev[e['wall_ns']]['wall_ns'] - e['wall_ns']) / 1e6 for e in releases if e['wall_ns'] in resumed_ev]
    pose_jump = 0.0
    last_frozen = None
    for e in sorted(arm_ev, key=lambda x: x['wall_ns']):
        if e['event'] == 'arm_frozen':
            last_frozen = e
        elif e['event'] == 'arm_resumed' and last_frozen is not None:
            pose_jump = max(pose_jump, max(abs(last_frozen['joints'][k] - e['joints'][k]) for k in e['joints']))
    # joint series while frozen: the pose must not change
    frozen_drift, in_freeze, ref = 0.0, False, None
    for r in series:
        if r.get('frozen'):
            if not in_freeze:
                in_freeze, ref = True, r['joints']
            else:
                frozen_drift = max(frozen_drift, max(abs(r['joints'][k] - ref[k]) for k in ref))
        else:
            in_freeze = False
    names = list(series[0]['joints']) if series else []
    rng = {n: max(r['joints'][n] for r in series) - min(r['joints'][n] for r in series) for n in names}
    main = max(rng, key=rng.get) if rng else None
    j1 = [r['joints'][main] for r in series] if main else []
    reversals = sum(1 for a, b, c in zip(j1, j1[1:], j1[2:]) if (b - a) * (c - b) < 0)
    extra = [e for e in asserts if id(e) not in used_assert]
    t = lambda k: [x.get(k) for x in timings]       # noqa: E731
    wait_ms = [x['queue_ms'] for x in timings if x.get('queue_ms') is not None]
    freeze = all_freeze
    entry_to_stop = [c['zone_entry_to_stop_s'] * 1e3 for c in cycles if c['zone_entry_to_stop_s'] is not None]
    on_to_stop = [c['person_on_to_stop_s'] * 1e3 for c in cycles if c['person_on_to_stop_s'] is not None]
    rep = {
        'schema': SCHEMA, 'physical_stop': 'mock', 'ground_truth_kind': 'synthetic', 'truth': truth,
        'cycles': cycles, 'cycles_planned': len(windows), 'cycles_with_stop': sum(c['stop_asserted_wall_ns'] is not None for c in cycles),
        'cycles_with_freeze': sum(c['arm_frozen_wall_ns'] is not None for c in cycles),
        'cycles_with_resume': sum(c['arm_resumed_wall_ns'] is not None for c in cycles),
        'stops_not_matched_to_a_person_window': [{'wall_ns': e['wall_ns'], 'status': e.get('status'), 'reasons': e.get('reasons')} for e in extra],
        'arm': {'series_samples': len(series), 'main_joint': main, 'direction_reversals_main_joint': reversals, 'joint_ranges_rad': rng, 'max_joint_change_while_frozen_rad': frozen_drift, 'max_pose_jump_at_resume_rad': pose_jump, 'stops_total': len(asserts), 'releases_total': len(releases),
                'frozen_samples': sum(1 for r in series if r.get('frozen')),
                'main_joint_min': min(j1) if j1 else None, 'main_joint_max': max(j1) if j1 else None,
                'events': len(arm_ev), 'round_trips_note': 'one round trip = the main joint goes out and back; reversals/2 is the completed count'},
        'latency_ms': {
            'person_on_to_stop_signal': stats(on_to_stop),
            'zone_entry_to_stop_signal': stats(entry_to_stop),
            'stop_signal_to_mock_arm_frozen': stats(freeze), 'release_signal_to_mock_arm_resumed': stats(all_resume),
            'read_frame': stats(t('read_ms')), 'queue_before_detection': stats(wait_ms), 'detect': stats(t('detect_ms')),
            'track_3d_association': stats(t('track_ms')), 'risk_score': stats(t('score_ms')), 'control_decision': stats(t('decide_ms')),
            'process_total_after_detection': stats(t('process_ms'))},
        'latency_notes': {'person_on_to_stop_signal': 'wall clock of this machine: scheduled image switch -> stop_asserted row (includes the arm having to be in the zone: see zone_entry_to_stop_signal)',
                          'zone_entry_to_stop_signal': 'first arm sample inside the buffer with the person present -> stop_asserted',
                          'stop_signal_to_mock_arm_frozen': 'every stop_asserted row of the run -> the simulated arm logs arm_frozen (poll interval of its loop included)', 'release_signal_to_mock_arm_resumed': 'every stop_released row -> arm_resumed',
                          'read_frame': 'blob read + JPEG decode', 'queue_before_detection': 'frame receive time -> start of its detection',
                          'detect': 'pose model', 'track_3d_association': 'association + 3-D observation + global id + Kalman (without scoring)',
                          'risk_score': 'zone distance + risk', 'control_decision': 'state merge + mock stop decision'},
        'not_covered': NOT_COVERED}
    return rep


def md(rep):
    L = rep['latency_ms']
    f = lambda s: 'n=0（無樣本）' if s['n'] == 0 else f"n={s['n']}  p50 {s['p50']:.1f}  p95 {s['p95']:.1f}  max {s['max']:.1f}"      # noqa: E731
    out = ['# 往復 mock 手臂即時暫停／恢復 報告（AIO-309）', '',
           '> 排練：合成人（靜態影像出現／消失）＋模擬手臂；停止只有 mock 事件；不是現場量測、不是安全級。', '',
           f"- 計畫往復／進入次數：{rep['cycles_planned']}；有停止：{rep['cycles_with_stop']}；手臂有凍結：{rep['cycles_with_freeze']}；有恢復：{rep['cycles_with_resume']}",
           f"- 手臂主要關節 {rep['arm']['main_joint']} 範圍 {rep['arm']['main_joint_min']} … {rep['arm']['main_joint_max']} rad，換向 {rep['arm']['direction_reversals_main_joint']} 次，凍結期間最大關節變化 {rep['arm']['max_joint_change_while_frozen_rad']} rad，恢復時最大姿態跳變 {rep['arm']['max_pose_jump_at_resume_rad']} rad",
           f"- 未配對到人員視窗的停止：{len(rep['stops_not_matched_to_a_person_window'])}", '', '## 延遲（ms，這台機器的牆鐘）', '']
    for k, s in L.items():
        out.append(f'- {k}: {f(s)}')
    out += ['', '## 每次循環', '']
    for c in rep['cycles']:
        out.append(f"- #{c['cycle']}: 人出現→stop {c['person_on_to_stop_s']} s；進入區域→stop {c['zone_entry_to_stop_s']} s（None＝點狀 ground truth 在停止前沒有進入，pipeline 因保守 sigma／窗內姿態／頭點較早判定）；stop→凍結 {c['stop_to_arm_frozen_s']} s；"
                   f"窗內停止 {c['stop_episodes_in_window']} 次、人還在時被放開 {c['releases_while_person_present']} 次；人離開→release {c['person_off_to_release_s']} s（含 lost_inside_hold）；release→恢復 {c['release_to_arm_resumed_s']} s；從凍結姿態續走 {c['resumed_from_frozen_pose']}")
    out += ['', '## 未涵蓋', ''] + [f'- {x}' for x in rep['not_covered']]
    return '\n'.join(out) + '\n'


def write_report(run_dir, overlap_fn=None):
    rep = build_report(run_dir, overlap_fn)
    run = Path(run_dir)
    (run / 'round_trip_report.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    (run / 'round_trip_report.md').write_text(md(rep), encoding='utf-8')
    return rep
