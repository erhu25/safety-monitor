"""Recorder of live phone MJPEG streams (AIO-289), run on the ROG Ubuntu machine. Standard library only.

Every frame of an HTTP MJPEG stream (IP Webcam: http://<phone>:8080/video) is stored byte for byte, with the time THIS machine
received it. The joint state log (tools/joint_state_recorder.py) carries the same clock, so frames and arm poses line up without
any sound or light cue.

  record   --camera NAME=URL [--camera NAME=URL] --blob-dir DIR --index-dir DIR [--max-fps 15] [--duration S]
  summary  INDEX.jsonl [...]        frame count, rate, gaps, image size

Files per camera: <blob-dir>/<NAME>.mjpeg (the JPEG frames, concatenated; plays in ffplay) and <index-dir>/<NAME>.frames.jsonl
(one row per frame: byte offset, size, receive times). Nothing is decoded or re-encoded here. Nothing is overwritten.
t_wall_ns is the receive time of the first bytes of a frame. It is NOT the capture time: capture -> encode -> Wi-Fi adds a delay
this tool cannot see. Exit codes: 0 frames recorded from every camera; 2 usage / output error; 3 a camera delivered no frame.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

SCHEMA = 'phone-stream-index/1'
NAME_RE = re.compile(r'^[a-z][a-z0-9_]*$')
SOI, EOI = b'\xff\xd8', b'\xff\xd9'


class StreamError(Exception):
    pass


def check_url(url):
    """http(s) only, no credentials in the URL. Returns the URL without query / fragment for logs."""
    u = urllib.parse.urlsplit(url or '')
    if u.scheme not in ('http', 'https') or not u.hostname:
        raise StreamError(f'stream URL must be http(s)://host[:port]/path: {url!r}')
    if u.username or u.password:
        raise StreamError('stream URL must not contain a user name or password')
    return urllib.parse.urlunsplit((u.scheme, u.netloc, u.path, '', ''))


class PartReader:
    """Splits a multipart/x-mixed-replace byte stream into parts. read1 is any callable returning the next bytes (b'' at EOF)."""

    def __init__(self, read1, boundary, clock=time.time_ns, mono=time.monotonic_ns, max_part=32 << 20):
        self._read1, self._clock, self._mono, self._max = read1, clock, mono, max_part
        self._marker = b'--' + boundary
        self._buf = bytearray()
        self._stamps = []   # (bytes received so far, wall ns, mono ns) of every chunk still partly in the buffer
        self._taken = self._seen = 0

    def _fill(self):
        chunk = self._read1(65536)
        if not chunk:
            raise EOFError('stream closed by the source')
        self._buf += chunk
        self._seen += len(chunk)
        self._stamps.append((self._seen, self._clock(), self._mono()))
        if len(self._buf) > self._max:
            raise StreamError('no part boundary found in 32 MB, not an MJPEG stream')

    def _time_of(self, pos):
        """Receive time of the chunk that carried absolute stream byte number pos."""
        while len(self._stamps) > 1 and self._stamps[0][0] <= pos:
            self._stamps.pop(0)
        return self._stamps[0][1:]

    def _take(self, n):
        out = bytes(self._buf[:n])
        del self._buf[:n]
        self._taken += n
        return out

    def _until(self, marker, start=0):
        while True:
            i = self._buf.find(marker, start)
            if i >= 0:
                return i
            start = max(0, len(self._buf) - len(marker) + 1)
            self._fill()

    def next_part(self):
        """Returns (headers dict with lower-case names, body bytes, wall ns, mono ns); the times are those of the part's first bytes."""
        self._take(self._until(self._marker))
        wall, mono = self._time_of(self._taken)
        self._take(self._until(b'\n') + 1)                       # rest of the boundary line
        headers = {}
        while True:
            line = self._take(self._until(b'\n') + 1).strip()
            if not line:
                break
            k, _, v = line.partition(b':')
            headers[k.strip().lower().decode('latin-1')] = v.strip().decode('latin-1')
        if headers.get('content-length', '').isdigit():
            n = int(headers['content-length'])
            if n > self._max:
                raise StreamError(f'part of {n} bytes is larger than the 32 MB limit')
            while len(self._buf) < n:
                self._fill()
            body = self._take(n)
        else:                                                    # no length: the body ends where the next boundary starts
            body = self._take(self._until(self._marker)).rstrip(b'\r\n')
        return headers, body, wall, mono


def jpeg_size(data):
    """(width, height) from the JPEG frame header, or None."""
    i, n = 2, len(data)
    while i + 9 < n and data[i] == 0xFF:
        m = data[i + 1]
        if m in (0xC0, 0xC1, 0xC2):
            return int.from_bytes(data[i + 7:i + 9], 'big'), int.from_bytes(data[i + 5:i + 7], 'big')
        if m == 0xFF:
            i += 1
            continue
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        i += 2 + int.from_bytes(data[i + 2:i + 4], 'big')
    return None


def open_stream(url, timeout_s):
    """Returns (response, boundary bytes). Raises StreamError when the source is not a multipart stream."""
    try:
        resp = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'stream-recorder'}), timeout=timeout_s)
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise StreamError(f'cannot open the stream: {getattr(e, "reason", e)}')
    ctype = resp.headers.get('Content-Type', '')
    m = re.search(r'boundary="?([^";,\s]+)"?', ctype, re.I)
    if 'multipart' not in ctype.lower() or not m:
        resp.close()
        raise StreamError(f'not an MJPEG stream (Content-Type: {ctype or "missing"}); for IP Webcam the address ends in /video')
    return resp, m.group(1).lstrip('-').encode('latin-1')


FLUSH_INTERVAL_S = 1.0     # blob / index are flushed this often; the realtime workflow (AIO-308) sets 0 so a follower sees every frame at once


class FpsLimiter:
    """max_fps limiter shared by the recorder and the live preflight grab (AIO-345). Accumulated-time (GCRA) rule: every kept frame advances a due time by
    1/max_fps and a frame is kept when it is at most `burst` frames early, so arrival jitter and short batches of a source whose TOTAL rate is <= max_fps
    are kept whole, while a source that stays above max_fps is cut to max_fps (+ a one-off burst + 1). Late frames earn no credit."""

    def __init__(self, max_fps, burst=2):
        self.step_ns = 0 if not max_fps else int(1e9 / max_fps)
        self.slack_ns = burst * self.step_ns
        self.due_ns = None

    def keep(self, mono_ns):
        if not self.step_ns:
            return True
        if self.due_ns is not None and mono_ns < self.due_ns - self.slack_ns:
            return False
        self.due_ns = mono_ns + self.step_ns if self.due_ns is None else max(self.due_ns, mono_ns) + self.step_ns
        return True


class CameraRecorder(threading.Thread):
    """One camera: reads the stream, keeps at most max_fps frames per second, writes blob + index. Reconnects until stop()."""

    def __init__(self, name, url, blob_path, index_path, max_fps=15.0, timeout_s=5.0, retry_s=1.0, opener=open_stream):
        super().__init__(daemon=True, name=f'stream-{name}')
        if not NAME_RE.match(name):
            raise StreamError(f'camera name must be lower-case letters / digits / _: {name!r}')
        self.camera, self.url, self.shown_url = name, url, check_url(url)
        self.blob_path, self.index_path = Path(blob_path), Path(index_path)
        for p in (self.blob_path, self.index_path):
            if p.exists():
                raise StreamError(f'{p} exists, nothing overwritten')
            if not p.parent.is_dir():
                raise StreamError(f'directory missing: {p.parent}')
        if max_fps is not None and not max_fps > 0:
            raise StreamError('max fps must be > 0')
        self.max_fps, self.timeout_s, self.retry_s, self._opener = max_fps, timeout_s, retry_s, opener
        self._stop_evt = threading.Event()
        self.counts = {'frames': 0, 'received': 0, 'skipped_over_max_fps': 0, 'bad_parts': 0, 'connects': 0, 'disconnects': 0}
        self.first_wall_ns = self.last_wall_ns = None
        self.image_size, self.last_error = None, None

    def stop(self):
        """Takes effect at the next frame, or after timeout_s when the stream has stalled."""
        self._stop_evt.set()

    def run(self):
        limiter = FpsLimiter(self.max_fps)   # shared limiter, see FpsLimiter
        offset, flushed = 0, time.monotonic()
        with open(self.blob_path, 'xb') as blob, open(self.index_path, 'x', encoding='utf-8') as index:
            def put(d):
                index.write(json.dumps(d, allow_nan=False) + '\n')

            put({'type': 'header', 'schema': SCHEMA, 'camera': self.camera, 'url': self.shown_url, 'blob': self.blob_path.name, 'max_fps': self.max_fps,
                 'started_wall_ns': time.time_ns(),
                 'times': 't_wall_ns / t_mono_ns = this machine when the first bytes of the frame arrived; done_wall_ns = when the frame was complete; '
                          'none of them is the capture time on the phone'})
            resp = None
            while not self._stop_evt.is_set():
                try:
                    resp = None
                    resp, boundary = self._opener(self.url, self.timeout_s)
                    self.counts['connects'] += 1
                    put({'type': 'event', 'event': 'connected', 'wall_ns': time.time_ns()})
                    reader = PartReader(resp.read1, boundary)
                    while not self._stop_evt.is_set():
                        headers, body, wall, mono = reader.next_part()
                        done = time.time_ns()
                        self.counts['received'] += 1
                        if not (body.startswith(SOI) and body.rstrip(b'\r\n').endswith(EOI)):
                            self.counts['bad_parts'] += 1
                            continue
                        if not limiter.keep(mono):
                            self.counts['skipped_over_max_fps'] += 1
                            continue
                        blob.write(body)
                        row = {'type': 'frame', 'seq': self.counts['frames'], 'offset': offset, 'size': len(body), 't_wall_ns': wall, 't_mono_ns': mono, 'done_wall_ns': done}
                        if 'x-timestamp' in headers:
                            row['source_timestamp'] = headers['x-timestamp'][:40]
                        put(row)
                        offset += len(body)
                        self.counts['frames'] += 1
                        self.last_wall_ns = wall
                        if self.first_wall_ns is None:
                            self.first_wall_ns, self.image_size = wall, jpeg_size(body)
                        if time.monotonic() - flushed >= FLUSH_INTERVAL_S:
                            blob.flush()
                            index.flush()
                            flushed = time.monotonic()
                except (EOFError, OSError, ValueError, StreamError) as e:
                    if not self._stop_evt.is_set():
                        self.last_error = str(e)[:200]
                        self.counts['disconnects'] += 1
                        put({'type': 'event', 'event': 'disconnected', 'wall_ns': time.time_ns(), 'detail': self.last_error})
                        index.flush()
                        self._stop_evt.wait(self.retry_s)
                finally:
                    if resp is not None:
                        try:
                            resp.close()
                        except OSError:
                            pass
            put({'type': 'end', 'wall_ns': time.time_ns(), 'counts': self.counts, 'image_size': self.image_size})


def read_index(path):
    """Returns (header, frame rows, event rows, end row or None)."""
    header, frames, events, end = None, [], [], None
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            t = d.get('type')
            if t == 'frame':
                frames.append(d)
            elif t == 'event':
                events.append(d)
            elif t == 'header':
                header = d
            elif t == 'end':
                end = d
    if header is None or header.get('schema') != SCHEMA:
        raise StreamError(f'{path} is not a {SCHEMA} file')
    return header, frames, events, end


def summarize(path):
    header, frames, events, end = read_index(path)
    doc = {'schema': SCHEMA + '/summary', 'camera': header['camera'], 'frames': len(frames), 'complete': end is not None,
           'image_size': (end or {}).get('image_size'), 'disconnects': sum(e['event'] == 'disconnected' for e in events),
           'skipped_over_max_fps': ((end or {}).get('counts') or {}).get('skipped_over_max_fps')}
    if len(frames) > 1:
        t = [f['t_wall_ns'] for f in frames]
        gaps = sorted((b - a) / 1e9 for a, b in zip(t, t[1:]))
        dur = (t[-1] - t[0]) / 1e9
        doc.update({'first_wall_ns': t[0], 'last_wall_ns': t[-1], 'duration_s': dur, 'fps': (len(t) - 1) / dur if dur > 0 else None,
                    'gap_median_s': gaps[len(gaps) // 2], 'gap_p99_s': gaps[min(len(gaps) - 1, int(0.99 * len(gaps)))], 'gap_max_s': gaps[-1],
                    'bytes': sum(f['size'] for f in frames),
                    'frame_complete_after_first_bytes_median_s': sorted((f['done_wall_ns'] - f['t_wall_ns']) / 1e9 for f in frames)[len(frames) // 2]})
    return doc


def read_frame_bytes(blob_path, row):
    with open(blob_path, 'rb') as f:
        f.seek(row['offset'])
        data = f.read(row['size'])
    if len(data) != row['size'] or not data.startswith(SOI):
        raise StreamError(f'{blob_path}: frame {row.get("seq")} is not where the index says')
    return data


def record(cameras, blob_dir, index_dir, max_fps=15.0, duration_s=None, status=None, timeout_s=5.0, stop_event=None):
    """cameras: dict name -> URL. Blocks until duration_s, stop_event or Ctrl-C. Returns dict name -> summary."""
    recs = [CameraRecorder(n, u, Path(blob_dir) / f'{n}.mjpeg', Path(index_dir) / f'{n}.frames.jsonl', max_fps, timeout_s) for n, u in cameras.items()]
    for r in recs:
        r.start()
    t0 = shown = time.monotonic()
    try:
        while (duration_s is None or time.monotonic() - t0 < duration_s) and not (stop_event is not None and stop_event.is_set()):
            time.sleep(0.1)
            if status is not None and time.monotonic() - shown >= 5.0:
                shown = time.monotonic()
                status({r.camera: {'frames': r.counts['frames'], 'disconnects': r.counts['disconnects'], 'last_error': r.last_error} for r in recs})
    except KeyboardInterrupt:
        pass
    finally:
        for r in recs:
            r.stop()
        for r in recs:
            r.join(timeout=timeout_s + 5)
    return {r.camera: summarize(r.index_path) for r in recs}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('record')
    r.add_argument('--camera', action='append', required=True, metavar='NAME=URL', help='repeatable; for IP Webcam the URL ends in /video')
    r.add_argument('--blob-dir', required=True, help='existing directory for the large NAME.mjpeg files')
    r.add_argument('--index-dir', required=True, help='existing directory for NAME.frames.jsonl')
    r.add_argument('--max-fps', type=float, default=15.0)
    r.add_argument('--duration', type=float, help='seconds (default: until Ctrl-C)')
    s = sub.add_parser('summary')
    s.add_argument('index', nargs='+')
    a = ap.parse_args(argv)
    try:
        if a.cmd == 'summary':
            print(json.dumps([summarize(p) for p in a.index], indent=1))
            return 0
        cams = {}
        for item in a.camera:
            name, sep, url = item.partition('=')
            if not sep or name in cams:
                raise StreamError(f'--camera must be NAME=URL with unique names: {item!r}')
            cams[name] = url
        if a.duration is not None and not a.duration > 0:
            raise StreamError('--duration must be > 0')
        out = record(cams, a.blob_dir, a.index_dir, a.max_fps, a.duration,
                     status=lambda st: print(' | '.join(f"{n}: {v['frames']} frames" + (f" (last error: {v['last_error']})" if v['last_error'] else '') for n, v in st.items()), file=sys.stderr))
        print(json.dumps(out, indent=1))
        return 0 if all(v['frames'] for v in out.values()) else 3
    except (StreamError, OSError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
