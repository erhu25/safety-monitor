"""AIO-370: hold the newest arm pose while the arm driver is CONFIRMED absent, so that "the person left" can still be decided after the driver was stopped.

Why: /joint_states comes from the arm driver. When the driver is stopped because a person came in, the joint stream ends, the arm source goes stale after
source_stale_s and every decision is `unknown` = Human,true for ever: the driver would never be started again.

Evidence, not silence: the joint listener on the arm PC (tools/joint_state_recorder.py) reports ~10 times a second how many publishers /joint_states has
(`source` rows, a read-only graph query). A pose is held ONLY while such rows keep arriving and say 0 publishers. Rows that stop arriving (link, listener or
arm PC down) hold nothing: the arm goes stale = unknown, as before. A publisher that is present but silent is not held either (a hung driver is unknown).

ASSUMPTION (named in realtime_meta.json as `ASSUMPTION`): an arm whose driver is gone stays at the last pose the driver reported. Seen by the Owner
(the arm stops where it is when the driver terminal is closed); how far it still moves after the last sample is NOT measured. The held pose is that last
sample with zero joint velocity. It is not used when
  - the first "0 publishers" row is more than max_gap_s after the last joint sample (the pose was already old when the driver went away), or
  - a publisher was back for more than rejoin_grace_s without a joint sample (something drove the arm without telling its joints): no hold until a new
    joint sample arrives.
While the driver comes back (publisher present, first joint sample not here yet) the pose stays held for at most rejoin_grace_s; the first new joint sample
ends the hold and the real stream is used again. max_gap_s and rejoin_grace_s are a-priori values, not measured ones. Thresholds of the decision
(stop_buffer_m, 5 cm, source_stale_s) are untouched.

Which evidence says "absent" (2026-12-15, run aio370-rt6, measured): after the driver process was stopped (gone within 0.10 s) the graph kept counting its
publisher for 20.1 s (a process that ends without leaving the ROS graph is only dropped when its discovery lease runs out), so the first "0 publishers" row
came 20.098 s after the last joint sample, the pose was refused as too old and nothing was ever started again. The listener therefore also reports how many
driver PROCESSES exist on the arm PC (`driver_procs`, read from /proc). When a row carries it, it decides: 0 processes = absent (the publisher count of a
process that no longer exists is stale and is ignored), >= 1 = present. A row without it (older listener) is judged by the publisher count as before.
"""
import math

ASSUMPTION = 'arm_pose_held_while_driver_absent_assumed_stationary'
DEFAULTS = {'max_gap_s': 2.0, 'rejoin_grace_s': 3.0}


def check_params(p):
    """config.realtime.driver_absent_hold -> {'max_gap_s', 'rejoin_grace_s'}, or None when absent / disabled. ValueError on a bad value."""
    if p is None:
        return None
    if not isinstance(p, dict) or not isinstance(p.get('enabled', True), bool):
        raise ValueError('config.realtime.driver_absent_hold must be an object with enabled true / false')
    out = {}
    for k, default in DEFAULTS.items():
        v = p.get(k, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f'config.realtime.driver_absent_hold.{k} must be a finite number > 0')
        out[k] = float(v)
    return out if p.get('enabled', True) else None


class DriverAbsentHold:
    """Feed it the accepted joint samples (real) and the listener's publisher counts (source), both on the arm time axis (s).
    source() returns True when a held copy of the newest real pose may be appended at that time. events: [(t, name, detail)]."""

    def __init__(self, max_gap_s=DEFAULTS['max_gap_s'], rejoin_grace_s=DEFAULTS['rejoin_grace_s']):
        self.max_gap_s, self.rejoin_grace_s = max_gap_s, rejoin_grace_s
        self.last_real_t = self.last_t = self.absent_since = self.rejoin_t = None
        self.ok = self.holding = False
        self.events = []

    def _set(self, t, holding, name, detail=''):
        if name:
            self.events.append((t, name, detail))
        self.holding = holding
        return holding

    def real(self, t):
        if self.absent_since is not None:
            self.events.append((t, 'hold_ended_new_joint_sample' if self.holding else 'new_joint_sample_after_absence', f'absent_for_s={t - self.absent_since:.3f}'))
        self.last_real_t = self.last_t = t
        self.absent_since = self.rejoin_t = None
        self.ok = self.holding = False

    def source(self, t, publishers, driver_procs=None):
        if self.last_real_t is None or (self.last_t is not None and t <= self.last_t):
            return False            # no pose to hold yet / time did not advance
        self.last_t = t
        by = 'graph' if driver_procs is None else 'process'
        if (publishers if driver_procs is None else driver_procs) == 0:
            self.rejoin_t = None
            if self.absent_since is None:
                gap = t - self.last_real_t
                self.absent_since, self.ok = t, gap <= self.max_gap_s
                return self._set(t, self.ok, 'hold_started' if self.ok else 'hold_refused_pose_too_old', f'gap_s={gap:.3f} evidence={by}')
            return self._set(t, self.ok, '')
        if self.absent_since is None:
            return False            # driver there: the joint samples themselves carry the freshness
        if self.rejoin_t is None:
            self.rejoin_t = t
            if self.ok:
                self.events.append((t, 'publisher_back_waiting_for_joint_sample', f'grace_s={self.rejoin_grace_s:g} evidence={by}'))
        if self.ok and t - self.rejoin_t > self.rejoin_grace_s:
            self.ok = False         # not valid again until a real joint sample arrives
            return self._set(t, False, 'hold_ended_no_joint_sample_after_publisher_back', f'waited_s={t - self.rejoin_t:.3f}')
        return self._set(t, self.ok, '')
