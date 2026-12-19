"""Exercise the documented workflow with in-memory events only."""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, NamedTuple

from monitor import Monitor, calibration_valid

STAGES = (
    "sensing_and_map", "record_rgbd_tf", "scan", "refine_pose", "grasp",
    "tag_placement", "save_overlay",
)
SCENARIOS = (
    "startup", "occupancy", "invalid-data", "heartbeat-timeout",
    "controller-not-ready", "startup-exit", "disconnect",
)
EXPECTED_ABORTS = {
    "invalid-data": "missing_or_invalid",
    "heartbeat-timeout": "heartbeat_timeout",
    "controller-not-ready": "controller_not_ready",
    "startup-exit": "startup_process_exited",
    "disconnect": "controller_disconnected",
}


@dataclass(frozen=True)
class Tick:
    status: bytes | None
    now: float
    controller_fault: str | None = None


class Result(NamedTuple):
    completed: bool
    events: tuple[str, ...]


def run(ticks: Iterable[Tick], error_m: float, tag_ids: list[int]) -> Result:
    if not calibration_valid(error_m, tag_ids):
        return Result(False, ("abort: calibration_rejected",))

    monitor = Monitor()
    events: list[str] = []
    running = False
    stage = 0

    def stop() -> None:
        nonlocal running, stage
        if running:
            events.append("stop: driver")
        running = False
        stage = 0

    def abort(reason: str) -> Result:
        events.append(f"abort: {reason}")
        stop()
        return Result(False, tuple(events))

    for tick in ticks:
        if running and tick.controller_fault is not None:
            return abort(tick.controller_fault)
        reason = monitor.observe(tick.status, tick.now)
        if reason in {"occupied", "clear_count_mismatch", "awaiting_progress"}:
            if running or events:
                events.append(f"hold: {reason}")
            stop()
            continue
        if reason != "clear":
            return abort(reason)

        if not running:
            events.append("start: driver")
            running = True
            if tick.controller_fault is None:
                events.append("ready: controller")
        if tick.controller_fault is not None:
            return abort(tick.controller_fault)

        events.append(f"run: {STAGES[stage]}")
        stage += 1
        if stage == len(STAGES):
            events.append("complete: simulated workflow")
            stop()
            return Result(True, tuple(events))

    return abort("input_ended")


def sample(seq: int, *, occupied: bool = False, clear: int = 3) -> bytes:
    frame = seq + 2
    return (
        f"Human,{str(occupied).lower()}\n"
        f"v=1 session=1234abcd seq={seq} wall_utc=2026-01-01T00:00:00Z "
        f"frame_n={frame} frame_tau={frame / 5:.1f} input_age_s=0.1 clear={clear}\n"
    ).encode("ascii")


def simulation_ticks(scenario: str) -> Iterable[Tick]:
    yield Tick(sample(1), 0.0)
    start_fault = EXPECTED_ABORTS.get(scenario) if scenario in {
        "controller-not-ready", "startup-exit",
    } else None
    yield Tick(sample(2), 0.2, start_fault)
    if scenario == "invalid-data":
        yield Tick(b"Human,false\n", 0.4)
    elif scenario == "heartbeat-timeout":
        yield Tick(sample(2), 1.21)
    elif scenario == "disconnect":
        yield Tick(sample(3), 0.4, EXPECTED_ABORTS[scenario])
    elif scenario == "occupancy":
        yield Tick(sample(3, occupied=True, clear=0), 0.4)
        yield Tick(sample(4, occupied=True, clear=1), 0.6)
        yield Tick(sample(5, occupied=True, clear=2), 0.8)

    for seq in range(6, 13):
        yield Tick(sample(seq), (seq - 1) / 5)


def simulate(scenario: str, *, error_m: float = 0.05,
             tag_ids: list[int] | None = None) -> Result:
    if scenario not in SCENARIOS:
        raise ValueError("unknown simulation scenario")
    tags = [0, 1, 2, 3] if tag_ids is None else tag_ids
    return run(simulation_ticks(scenario), error_m, tags)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(*SCENARIOS, "all"), default="all")
    parser.add_argument("--config", type=Path, default=Path("config.example.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        error_m, tag_ids = config["error_m"], config["tag_ids"]
        if not isinstance(tag_ids, list):
            raise ValueError
    except (OSError, KeyError, TypeError, ValueError):
        logging.error("abort: invalid simulation config")
        return 2

    scenarios = SCENARIOS if args.scenario == "all" else (args.scenario,)
    passed = True
    for scenario in scenarios:
        result = simulate(scenario, error_m=error_m, tag_ids=tag_ids)
        logging.info("[%s]", scenario)
        for event in result.events:
            logging.info("%s", event)
        expected_abort = EXPECTED_ABORTS.get(scenario)
        matches = (
            result.completed if expected_abort is None
            else not result.completed and f"abort: {expected_abort}" in result.events
        )
        passed &= matches
        logging.info("result: %s", "expected" if matches else "unexpected")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
