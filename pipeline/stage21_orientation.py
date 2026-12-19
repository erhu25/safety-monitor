#!/usr/bin/env python3
"""Stage 21 A (AIO-311): per-source picture rotation for the phone streams, and the evidence tool for it.

Definition: rotation_deg = clockwise degrees applied to a RAW decoded stream frame to make it upright (0 / 90 / 180 / 270). The recorded
<camera>.mjpeg blobs are never changed. Every consumer that turns a recorded JPEG into pixels (detection, calibration, overlays, the realtime
follower) calls decode(), so detection boxes, board corners, ROI boxes, K and T_base_phone all live in the SAME upright pixel space. The
default is 0 (no change). Points: map_point (raw -> upright) and unmap_point (upright -> raw) are exact inverses.

`inspect` (CLI): reads a limited sample of a live stream URL or a recorded .mjpeg, and writes for each frame: size, EXIF orientation, the raw picture
and the picture rotated by every setting, plus inspect.json. Read-only against the phone (one HTTP GET of the stream, closed after N frames).
"""
import argparse
import json
import struct
import sys
import urllib.request
from pathlib import Path

ROTATIONS = (0, 90, 180, 270)


class OrientationError(ValueError):
    pass


def check(deg):
    if isinstance(deg, bool) or not isinstance(deg, int) or deg not in ROTATIONS:
        raise OrientationError(f'rotation_deg must be one of {ROTATIONS} (clockwise degrees to make the picture upright), got {deg!r}')
    return deg


def rotated_size(size, deg):
    w, h = size
    return [h, w] if check(deg) in (90, 270) else [w, h]


def map_point(x, y, raw_size, deg):
    """Raw stream pixel (continuous, origin at the top-left corner of the picture) -> pixel of the upright picture."""
    w, h = raw_size
    deg = check(deg)
    return {0: (x, y), 90: (h - y, x), 180: (w - x, h - y), 270: (y, w - x)}[deg]


def unmap_point(x, y, raw_size, deg):
    """Pixel of the upright picture -> raw stream pixel. raw_size is the size of the RAW frame."""
    w, h = raw_size
    deg = check(deg)
    return {0: (x, y), 90: (y, h - x), 180: (w - x, h - y), 270: (w - y, x)}[deg]


def map_box(box, raw_size, deg):
    """(x0, y0, x1, y1) raw -> upright, corners re-ordered so that x0 <= x1 and y0 <= y1."""
    a, b = map_point(box[0], box[1], raw_size, deg), map_point(box[2], box[3], raw_size, deg)
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))


def rotate_image(img, deg):
    import cv2
    deg = check(deg)
    if deg == 0:
        return img
    return cv2.rotate(img, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[deg])


def exif_orientation(data):
    """EXIF orientation tag (1..8) of a JPEG, None when the JPEG has no Exif block / no orientation tag."""
    i = 2
    while i + 4 <= len(data) and data[i] == 0xFF:
        m = data[i + 1]
        if m == 0xDA:
            return None
        n = struct.unpack('>H', data[i + 2:i + 4])[0]
        if m == 0xE1 and data[i + 4:i + 10] == b'Exif\0\0':
            t = data[i + 10:i + 2 + n]
            if len(t) < 8:
                return None
            e = '<' if t[:2] == b'II' else '>'
            off = struct.unpack(e + 'I', t[4:8])[0]
            if off + 2 > len(t):
                return None
            for k in range(struct.unpack(e + 'H', t[off:off + 2])[0]):
                en = t[off + 2 + 12 * k:off + 14 + 12 * k]
                if len(en) == 12 and struct.unpack(e + 'H', en[:2])[0] == 0x112:
                    return struct.unpack(e + 'H', en[8:10])[0]
            return None
        i += 2 + n
    return None


def jpeg_size(data):
    i = 2
    while i + 9 <= len(data):
        if data[i] != 0xFF:
            return None
        m = data[i + 1]
        if m in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack('>HH', data[i + 5:i + 9])
            return [w, h]
        i += 2 + struct.unpack('>H', data[i + 2:i + 4])[0]
    return None


def decode(data, deg=0):
    """Decoded BGR frame, upright. Returns None for an undecodable JPEG (callers handle it as before).
    deg != 0 together with an EXIF orientation tag other than 1 is refused: OpenCV already applies EXIF, so the picture would be rotated twice."""
    import cv2
    import numpy as np
    check(deg)
    if deg:
        o = exif_orientation(data)
        if o not in (None, 1):
            raise OrientationError(f'the JPEG carries EXIF orientation {o} and OpenCV applies it itself; rotation_deg={deg} on top would rotate twice. Set rotation_deg to 0 for this source')
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else rotate_image(img, deg)


def camera_rotations(cfg, cameras=None):
    """{camera: rotation_deg} from config phones.cameras.<c>.rotation_deg (absent = 0)."""
    cams = (cfg.get('phones') or {}).get('cameras') or {}
    return {c: check(v.get('rotation_deg', 0)) for c, v in cams.items() if cameras is None or c in cameras}


# ---------------------------------------------------------------- evidence tool
def _frames_from_url(url, n, timeout_s=8.0):
    resp = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'stage21-inspect'}), timeout=timeout_s)
    buf, out = b'', []
    try:
        while len(out) < n:
            chunk = resp.read1(65536)
            if not chunk:
                break
            buf += chunk
            while len(out) < n:
                a = buf.find(b'\xff\xd8')
                e = buf.find(b'\xff\xd9', a + 2) if a >= 0 else -1
                if a < 0 or e < 0:
                    break
                out.append(buf[a:e + 2])
                buf = buf[e + 2:]
    finally:
        resp.close()
    return out


def _frames_from_blob(path, n):
    d = Path(path).read_bytes() if Path(path).stat().st_size < 64e6 else open(path, 'rb').read(64_000_000)
    out, pos = [], 0
    while len(out) < n:
        a = d.find(b'\xff\xd8', pos)
        e = d.find(b'\xff\xd9', a + 2) if a >= 0 else -1
        if a < 0 or e < 0:
            break
        out.append(d[a:e + 2])
        pos = e + 2
    return out


def cmd_inspect(a):
    import cv2
    import numpy as np
    frames = _frames_from_url(a.url, a.frames) if a.url else _frames_from_blob(a.blob, a.frames)
    if not frames:
        print('no JPEG frame read', file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, f in enumerate(frames):
        img = cv2.imdecode(np.frombuffer(f, np.uint8), cv2.IMREAD_COLOR)
        rows.append({'frame': i, 'bytes': len(f), 'jpeg_header_size_wh': jpeg_size(f), 'exif_orientation': exif_orientation(f),
                     'decoded_shape_hw': list(img.shape[:2]) if img is not None else None})
        if i == 0:
            for deg in ROTATIONS:
                cv2.imwrite(str(out / f'{a.label}_rot{deg:03d}.jpg'), rotate_image(img, deg), [cv2.IMWRITE_JPEG_QUALITY, 85])
    doc = {'label': a.label, 'source': a.url.split('@')[-1] if a.url else a.blob, 'frames': rows,
           'rotation_definition': 'rot<deg> = clockwise degrees applied to the raw decoded frame', 'files': sorted(p.name for p in out.glob(f'{a.label}_rot*.jpg'))}
    (out / f'{a.label}_inspect.json').write_text(json.dumps(doc, indent=1), encoding='utf-8')
    print(json.dumps(doc))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('inspect', help='size / EXIF / four rotations of a limited sample of one source')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--url')
    g.add_argument('--blob')
    p.add_argument('--frames', type=int, default=3)
    p.add_argument('--label', required=True)
    p.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    return cmd_inspect(a)


if __name__ == '__main__':
    sys.exit(main())
