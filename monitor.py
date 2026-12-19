"""Pure decisions for CV v1 samples and calibration metadata."""

from dataclasses import dataclass
from datetime import datetime
from math import isfinite
import re

TIMEOUT_S = 1.0

HEADER = re.compile(
    rb"Human,(true|false)\n"
    rb"v=1 session=([0-9a-f]{8}) seq=([0-9]+) "
    rb"wall_utc=(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z) "
    rb"frame_n=([0-9]+) frame_tau=(-|[0-9]+(?:\.[0-9]+)?) "
    rb"input_age_s=(-|[0-9]+(?:\.[0-9]+)?) clear=([0-9]+)\n"
)


@dataclass(frozen=True)
class Snapshot:
    occupied: bool
    session: bytes
    seq: int
    frame: int
    tau: float | None
    age: float | None
    clear_count: int
    raw: bytes


def parse(data: bytes | None) -> Snapshot | None:
    if data is None or len(data) > 4096:
        return None
    match = HEADER.fullmatch(data)
    if match is None:
        return None

    human, session, seq, utc, frame, tau, age, clear = match.groups()
    try:
        datetime.fromisoformat(utc.decode("ascii").replace("Z", "+00:00"))
        sequence, frame_number, clear_count = int(seq), int(frame), int(clear)
        tau_value = None if tau == b"-" else float(tau)
        age_value = None if age == b"-" else float(age)
    except ValueError:
        return None
    if sequence < 1 or any(
        value is not None and not isfinite(value) for value in (tau_value, age_value)
    ):
        return None
    return Snapshot(human == b"true", session, sequence, frame_number,
                    tau_value, age_value, clear_count, data)


def calibration_valid(error_m: float, tag_ids: list[int]) -> bool:
    return (
        type(error_m) in (int, float)
        and 0 <= error_m <= 0.05
        and all(type(tag) is int for tag in tag_ids)
        and sorted(tag_ids) == [0, 1, 2, 3]
    )


class Monitor:
    """Track writer and sensor progress using the receiver's monotonic time."""

    def __init__(self) -> None:
        self.previous: Snapshot | None = None
        self.last_read: float | None = None
        self.last_seq = 0.0
        self.last_frame = 0.0
        self.needs_progress = True

    def observe(self, data: bytes | None, now: float) -> str:
        if not isfinite(now) or (self.last_read is not None and now < self.last_read):
            self.needs_progress = True
            return "invalid_clock"
        self.last_read = now
        sample = parse(data)
        if sample is None:
            self.needs_progress = True
            return "missing_or_invalid"

        previous = self.previous
        if previous is None or previous.session != sample.session:
            self.last_seq = self.last_frame = now
            self.needs_progress = True
        else:
            if (
                sample.seq < previous.seq
                or (sample.seq == previous.seq and sample.raw != previous.raw)
                or sample.frame < previous.frame
                or (
                    sample.tau is not None and previous.tau is not None
                    and (sample.tau < previous.tau or
                         (sample.frame > previous.frame and sample.tau == previous.tau) or
                         (sample.frame == previous.frame and sample.tau != previous.tau))
                )
            ):
                self.needs_progress = True
                return "regression"
            if sample.seq > previous.seq:
                self.last_seq = now
            if sample.frame > previous.frame and sample.tau is not None:
                self.last_frame = now
                self.needs_progress = False
        self.previous = sample

        if sample.occupied:
            return "occupied"
        if now - self.last_seq > TIMEOUT_S:
            self.needs_progress = True
            return "heartbeat_timeout"
        if now - self.last_frame > TIMEOUT_S:
            self.needs_progress = True
            return "no_new_frame"
        if sample.age is None or sample.age > TIMEOUT_S or sample.tau is None:
            return "input_stale"
        if sample.clear_count < 3 or sample.frame < 3 or sample.clear_count > sample.frame:
            return "clear_count_mismatch"
        return "awaiting_progress" if self.needs_progress else "clear"
