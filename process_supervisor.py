"""Run one remote process group while the SSH input lease stays alive."""

import os
import select
import signal
import subprocess
import sys
import time

STOP_REQUESTED = 125


def group_exists(proc: subprocess.Popen) -> bool:
    proc.poll()
    try:
        os.killpg(proc.pid, 0)
    except ProcessLookupError:
        return False
    return True


def stop_group(proc: subprocess.Popen) -> bool:
    for sig, grace in ((signal.SIGINT, 0.8), (signal.SIGTERM, 0.4),
                       (signal.SIGKILL, 0.4)):
        if not group_exists(proc):
            return True
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return True
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            if not group_exists(proc):
                return True
            time.sleep(0.025)
    return not group_exists(proc)


def main() -> int:
    nonce, command, lease = sys.argv[1:]
    proc = None
    interrupted = False
    # A terminal hangup also closes or expires the SSH input lease.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        print(f"SAFETY_MONITOR_READY:{nonce}", flush=True)
        readable, _, _ = select.select([0], [], [], 5.0)
        if not readable:
            return 124
        if not os.read(0, 4096):
            interrupted = True
            return STOP_REQUESTED
        proc = subprocess.Popen(["bash", "-c", command], stdin=subprocess.DEVNULL,
                                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                                start_new_session=True)
        while proc.poll() is None:
            readable, _, _ = select.select([0], [], [], float(lease))
            if proc.poll() is not None:
                break
            if not readable:
                return 124
            if not os.read(0, 4096):
                exit_code = proc.poll()
                if exit_code is not None:
                    return exit_code
                interrupted = True
                return STOP_REQUESTED
        return proc.returncode
    finally:
        if proc is None or stop_group(proc):
            marker = "INTERRUPTED" if interrupted else "STOPPED"
            print(f"\nSAFETY_MONITOR_{marker}:{nonce}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
