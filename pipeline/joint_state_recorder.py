"""Read-only recorder of the robot arm joint states (AIO-289), run on the ROG Ubuntu machine.

It starts ONE source command, normally `ssh <user>@<arm pc>` running a small ROS 2 subscriber that prints /joint_states as JSON
lines, stamps every line with this machine's clock, measures the clock difference between the two machines through the same
pipe (ping / pong, NTP style) and writes one JSONL file. The file is what links the arm pose to the phone videos later.

  record       --output FILE (--ssh USER@HOST | --source-cmd 'CMD ...') [--topic /joint_states] [--duration S]
  summary      FILE          message count, rate, gaps, joint ranges, clock offset
  remote-node                print the subscriber that runs on the arm PC

Read-only: the remote part creates one subscription and counts the publishers of that topic about 10 times a second (a graph query,
AIO-370) and nothing else (no publisher, action, service or parameter call), and no file is written on the arm PC. The ssh password is typed by the operator at ssh's own prompt; this tool never reads, stores or
passes it. Exit codes: 0 joint states recorded; 2 usage / output error; 3 the source produced no joint state.
"""
import argparse
import base64
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import threading
import time

SCHEMA = 'joint-state-log/1'
DEFAULT_REMOTE_SETUP = 'f=$(ls /opt/ros/*/setup.bash 2>/dev/null | head -n 1); [ -n "$f" ] && . "$f"'
# USER@HOST, or a bare host / Host alias from ~/.ssh/config (which may carry User, Port and ProxyJump). Never starts with '-'.
TARGET_RE = re.compile(r'^(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9_][A-Za-z0-9_.:-]*$')
TOPIC_RE = re.compile(r'^/[A-Za-z0-9_/]+$')

# Runs on the arm PC under `python3 -u -c`. Needs rclpy + sensor_msgs only. Lines on stdout: hello, joint_state, pong, source, diag.
REMOTE_NODE = r'''
import json, os, sys, threading, time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

_lock = threading.Lock()
_got = []


def diag(node, topic, wait_s):
    # AIO-311: read-only. When nothing arrived after wait_s, report what this node can see so the operator knows why (no publish, no service call).
    time.sleep(wait_s)
    if _got:
        return
    d = {"type": "diag", "topic": topic, "waited_s": wait_s,
         "env": {k: os.environ.get(k) for k in ("ROS_DOMAIN_ID", "RMW_IMPLEMENTATION", "ROS_LOCALHOST_ONLY", "ROS_AUTOMATIC_DISCOVERY_RANGE", "ROS_DISTRO")}}
    try:
        d["topics"] = sorted(n + " [" + ",".join(t) + "]" for n, t in node.get_topic_names_and_types())
    except Exception as e:
        d["topics_error"] = str(e)
    try:
        d["publishers"] = [{"node": i.node_name, "type": i.topic_type, "reliability": str(i.qos_profile.reliability), "durability": str(i.qos_profile.durability)}
                           for i in node.get_publishers_info_by_topic(topic)]
    except Exception as e:
        d["publishers_error"] = str(e)
    try:       # what `ros2 topic info <topic> -v` shows, read through rclpy graph queries (no ros2 CLI process, no write)
        d["ros2_topic_info"] = "Publisher count: %d | Subscription count: %d" % (len(node.get_publishers_info_by_topic(topic)), len(node.get_subscriptions_info_by_topic(topic)))
    except Exception as e:
        d["ros2_topic_info"] = "unavailable: " + str(e)
    out(d)


def driver_procs():
    # AIO-370: read-only /proc scan. How many live processes are the arm driver (argv[0] ends in the driver name; zombies do not count).
    # None when /proc cannot be read: the consumer then falls back to the publisher count.
    import pathlib
    want = os.environ.get("WS_ARM_DRIVER_PROCESS", "tm_driver")
    try:
        pids = [p for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return None
    n = 0
    for p in pids:
        try:
            # read_bytes, not the general file call: the stage 21 audit forbids any call here that could also write a file
            argv0 = pathlib.Path("/proc/" + p + "/cmdline").read_bytes().split(b"\0", 1)[0]
            if os.path.basename(argv0).decode("utf-8", "replace") != want:
                continue
            if pathlib.Path("/proc/" + p + "/stat").read_bytes().rsplit(b")", 1)[1].split()[0] != b"Z":
                n += 1
        except (OSError, IndexError):
            continue        # the process ended while it was read
    return n


def out(d):
    with _lock:
        sys.stdout.write(json.dumps(d) + "\n")
        sys.stdout.flush()


def pings():
    for line in sys.stdin:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("type") == "ping":
            out({"type": "pong", "id": d.get("id"), "remote_wall_ns": time.time_ns()})
    os._exit(0)  # the recorder closed the pipe: stop listening


def main():
    topic = sys.argv[1] if len(sys.argv) > 1 else "/joint_states"
    rclpy.init()
    node = Node("ws_joint_state_listener")

    def cb(m):
        _got.append(1)
        out({"type": "joint_state", "remote_wall_ns": time.time_ns(), "stamp_ns": m.header.stamp.sec * 10**9 + m.header.stamp.nanosec,
             "name": list(m.name), "position": list(m.position), "velocity": list(m.velocity)})

    def source():
        # AIO-370: read-only graph query + process count. Rows that stop = this listener or the link is gone. The graph keeps the publisher of a
        # driver that was stopped for about 20 s (measured, aio370-rt6), so driver_procs (0 = no driver process) is the evidence that it is gone.
        try:
            d = {"type": "source", "remote_wall_ns": time.time_ns(), "publishers": node.count_publishers(topic)}
            n = driver_procs()
            if n is not None:
                d["driver_procs"] = n
            out(d)
        except Exception:
            pass

    node.create_subscription(JointState, topic, cb, qos_profile_sensor_data)
    try:
        node.create_timer(0.1, source)
    except Exception as e:      # the joint stream must not depend on this report
        out({"type": "text", "text": "source report unavailable: " + str(e)})
    threading.Thread(target=pings, daemon=True).start()
    out({"type": "hello", "topic": topic, "remote_wall_ns": time.time_ns()})
    if len(sys.argv) > 2:
        threading.Thread(target=diag, args=(node, topic, float(sys.argv[2])), daemon=True).start()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


main()
'''


class RecorderError(Exception):
    pass


def remote_shell_command(topic, remote_setup=DEFAULT_REMOTE_SETUP, ros_domain_id=None, diag_after_s=None):
    """The one shell line executed on the arm PC: source ROS 2, then run REMOTE_NODE from memory (nothing is copied there)."""
    if not TOPIC_RE.match(topic):
        raise RecorderError(f'topic must look like /joint_states: {topic!r}')
    payload = base64.b64encode(REMOTE_NODE.encode()).decode()
    steps = [remote_setup]
    if ros_domain_id is not None:
        steps.append(f'export ROS_DOMAIN_ID={int(ros_domain_id)}')
    code = f'import base64;exec(base64.b64decode("{payload}"))'
    steps.append(f'exec python3 -u -c {shlex.quote(code)} {shlex.quote(topic)}' + (f' {float(diag_after_s):g}' if diag_after_s else ''))
    return '; '.join(steps)


def build_ssh_command(target, topic, remote_setup=DEFAULT_REMOTE_SETUP, ros_domain_id=None, ssh_options=(), diag_after_s=None):
    if not TARGET_RE.match(target):
        raise RecorderError(f'--ssh must be USER@HOST or a Host name from ~/.ssh/config: {target!r}')
    return ['ssh', '-T', *ssh_options, target, 'bash -c ' + shlex.quote(remote_shell_command(topic, remote_setup, ros_domain_id, diag_after_s))]


def record(cmd, output, duration_s=None, ping_interval_s=1.0, meta=None, env=None, on_row=None):
    """Run cmd, write its JSON lines with local receive times to output. Returns (exit_code, counts).
    on_row(row, local_wall_ns, local_mono_ns), when given, is called for every joint_state line right after it was written (AIO-312: online consumer)."""
    out_path = Path(output)
    if out_path.exists():
        raise RecorderError(f'{out_path} exists, nothing overwritten')
    if not out_path.parent.is_dir():
        raise RecorderError(f'output directory missing: {out_path.parent}')
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
    except OSError as e:
        raise RecorderError(f'cannot start the source command: {e}')
    counts = {'joint_state': 0, 'clock': 0, 'text': 0}
    sent, lock, state = {}, threading.Lock(), {'first_mono': None, 'reason': None, 'stop': False}

    def pinger():
        n = 0
        while not state['stop']:
            time.sleep(min(ping_interval_s, 0.05) if state['first_mono'] is None else ping_interval_s)
            if state['first_mono'] is None or state['stop']:
                continue
            if duration_s is not None and time.monotonic() - state['first_mono'] >= duration_s:
                state['reason'] = 'duration'
                proc.terminate()
                return
            n += 1
            with lock:
                sent[n] = (time.time_ns(), time.monotonic_ns())
            try:
                proc.stdin.write(json.dumps({'type': 'ping', 'id': n}) + '\n')
                proc.stdin.flush()
            except (OSError, ValueError):
                return

    with open(out_path, 'x', encoding='utf-8') as f:
        flushed = [time.monotonic()]

        def put(d):
            f.write(json.dumps(d, allow_nan=False) + '\n')
            if counts['joint_state'] <= 1 or time.monotonic() - flushed[0] >= 0.5:   # on disk within 0.5 s: a watcher sees the first joint state at once
                f.flush()
                flushed[0] = time.monotonic()

        put({'type': 'header', 'schema': SCHEMA, 'started_local_wall_ns': time.time_ns(), **(meta or {}),
             'times': 'local_wall_ns = this machine at receipt; remote_wall_ns = source machine in the callback; stamp_ns = message header; '
                      'clock rows: remote_minus_local_ns measured by ping/pong, uncertainty rtt_ns / 2'})
        threading.Thread(target=pinger, daemon=True).start()
        try:
            for line in proc.stdout:
                now_wall, now_mono = time.time_ns(), time.monotonic_ns()
                if state['first_mono'] is None:
                    state['first_mono'] = time.monotonic()
                try:
                    d = json.loads(line)
                    kind = d.get('type') if isinstance(d, dict) else None
                except ValueError:
                    d, kind = None, None
                if kind == 'joint_state':
                    counts['joint_state'] += 1
                    row = {'type': 'joint_state', 'local_wall_ns': now_wall, **{k: d.get(k) for k in ('remote_wall_ns', 'stamp_ns', 'name', 'position', 'velocity')}}
                    try:
                        put(row)
                    except ValueError:      # a NaN / inf from the arm must not stop the recorder: it is stored as null, flagged, and the consumer sees the original
                        for k in ('position', 'velocity'):
                            row[k] = [v if isinstance(v, (int, float)) and v == v and abs(v) != float('inf') else None for v in (row[k] or [])]
                        row['non_finite_in_source'] = True
                        put(row)
                    if on_row is not None:
                        on_row(d, now_wall, now_mono)
                elif kind == 'pong':
                    with lock:
                        t0 = sent.pop(d.get('id'), None)
                    if t0 is not None and isinstance(d.get('remote_wall_ns'), int):
                        rtt = now_mono - t0[1]
                        counts['clock'] += 1
                        put({'type': 'clock', 'local_wall_ns': now_wall, 'rtt_ns': rtt, 'remote_minus_local_ns': d['remote_wall_ns'] - (t0[0] + rtt // 2)})
                elif kind == 'source':      # AIO-370: publisher count of the topic as seen on the arm PC
                    n = d.get('publishers')
                    if isinstance(n, int) and not isinstance(n, bool) and n >= 0:
                        m = d.get('driver_procs')
                        put({'type': 'source', 'local_wall_ns': now_wall, 'remote_wall_ns': d.get('remote_wall_ns'), 'publishers': n,
                             **({'driver_procs': m} if isinstance(m, int) and not isinstance(m, bool) and m >= 0 else {})})
                        f.flush()           # a follower must see "driver absent" at once, not after the 0.5 s flush interval
                elif kind == 'diag':
                    put({'type': 'diag', 'local_wall_ns': now_wall, **{k: v for k, v in d.items() if k != 'type'}})
                elif kind == 'hello':
                    put({'type': 'hello', 'local_wall_ns': now_wall, **{k: d.get(k) for k in ('topic', 'remote_wall_ns')}})
                else:
                    counts['text'] += 1
                    if counts['text'] <= 50:
                        put({'type': 'text', 'local_wall_ns': now_wall, 'text': line.rstrip('\n')[:300]})
        except KeyboardInterrupt:
            state['reason'] = 'interrupted'
        finally:
            state['stop'] = True
            if proc.poll() is None:
                proc.terminate()
            try:
                rc = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
            for s in (proc.stdin, proc.stdout):
                try:
                    s.close()
                except OSError:
                    pass
            put({'type': 'end', 'local_wall_ns': time.time_ns(), 'reason': state['reason'] or 'source_exit', 'source_exit_code': rc, 'counts': counts})
    return (0 if counts['joint_state'] else 3), counts


def summarize(path):
    js, clocks, header, end = [], [], None, None
    with open(path, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            t = d.get('type')
            if t == 'joint_state':
                js.append(d)
            elif t == 'clock':
                clocks.append(d)
            elif t == 'header':
                header = d
            elif t == 'end':
                end = d
    if header is None or header.get('schema') != SCHEMA:
        raise RecorderError(f'{path} is not a {SCHEMA} file')
    doc = {'schema': SCHEMA + '/summary', 'joint_states': len(js), 'complete': end is not None, 'end_reason': end and end.get('reason')}
    if js:
        t = [d['local_wall_ns'] for d in js]
        gaps = [(b - a) / 1e9 for a, b in zip(t, t[1:])]
        dur = (t[-1] - t[0]) / 1e9
        names = js[0]['name']
        cols = {n: [d['position'][i] for d in js if d['name'] == names and len(d['position']) == len(names)] for i, n in enumerate(names)}
        doc.update({'first_local_wall_ns': t[0], 'last_local_wall_ns': t[-1], 'duration_s': dur, 'rate_hz': (len(js) - 1) / dur if dur > 0 else None,
                    'max_gap_s': max(gaps, default=0.0), 'joint_names': names,
                    'position_range_rad': {n: [min(v), max(v)] for n, v in cols.items() if v},
                    'max_joint_travel_rad': max((max(v) - min(v) for v in cols.values() if v), default=0.0)})
    if clocks:
        best = min(clocks, key=lambda c: c['rtt_ns'])
        offs = [c['remote_minus_local_ns'] / 1e9 for c in clocks]
        doc['clock'] = {'samples': len(clocks), 'remote_minus_local_s': best['remote_minus_local_ns'] / 1e9, 'uncertainty_s': best['rtt_ns'] / 2e9,
                        'rtt_min_s': best['rtt_ns'] / 1e9, 'offset_spread_s': [min(offs), max(offs)],
                        'meaning': 'source clock minus this machine clock, taken from the ping with the shortest round trip'}
    else:
        doc['clock'] = None
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('record')
    r.add_argument('--output', required=True, help='new JSONL file (never overwritten)')
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument('--ssh', metavar='USER@HOST', help='arm PC, USER@HOST or a Host name from ~/.ssh/config; ssh asks for the password itself')
    g.add_argument('--source-cmd', help='any command that prints the same JSON lines (tests, other transports)')
    r.add_argument('--topic', default='/joint_states')
    r.add_argument('--remote-setup', default=DEFAULT_REMOTE_SETUP, help='shell line run on the arm PC before the subscriber (default: source the first /opt/ros/*/setup.bash)')
    r.add_argument('--ros-domain-id', type=int)
    r.add_argument('--diag-after-s', type=float, help='AIO-311: if no joint_state arrived after this many seconds the arm PC reports its ROS environment and topics (read-only)')
    r.add_argument('--ssh-option', action='append', default=[], help='extra ssh argument, repeatable (for example -p or 2222)')
    r.add_argument('--duration', type=float, help='seconds after the first line (default: until Ctrl-C)')
    r.add_argument('--ping-interval', type=float, default=1.0)
    s = sub.add_parser('summary')
    s.add_argument('file')
    sub.add_parser('remote-node')
    a = ap.parse_args(argv)
    try:
        if a.cmd == 'remote-node':
            print(REMOTE_NODE.strip())
            return 0
        if a.cmd == 'summary':
            print(json.dumps(summarize(a.file), indent=1))
            return 0
        if a.duration is not None and not a.duration > 0 or not a.ping_interval > 0:
            raise RecorderError('--duration and --ping-interval must be > 0')
        if a.ssh:
            cmd = build_ssh_command(a.ssh, a.topic, a.remote_setup, a.ros_domain_id, a.ssh_option, a.diag_after_s)
            meta = {'source': 'ssh', 'target': a.ssh, 'topic': a.topic}
        else:
            cmd = shlex.split(a.source_cmd)
            if not cmd:
                raise RecorderError('--source-cmd is empty')
            meta = {'source': 'command', 'topic': a.topic}
        code, counts = record(cmd, a.output, a.duration, a.ping_interval, meta)
        print(json.dumps({'file': a.output, 'counts': counts, **({'summary': summarize(a.output)} if counts['joint_state'] else {})}, indent=1))
        if code:
            print('ERROR: the source produced no joint state (see the text rows in the file and the messages above)', file=sys.stderr)
        return code
    except RecorderError as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
