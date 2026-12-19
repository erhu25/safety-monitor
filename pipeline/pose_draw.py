"""AIO-370 operator pictures: draw what the pose detector returned for one frame (display only, nothing here feeds a decision).
Red box = the detection; green dots / lines = pose keypoints at or above min_conf; yellow cross = the head keypoints (nose, eyes, ears),
cyan cross = hip midpoint: the pixels the 3-D position is solved from. The box itself is never used for a position."""
import cv2

SKELETON = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
HEAD, HIPS = (0, 1, 2, 3, 4), (11, 12)


def draw_persons(img, persons, k=1.0, min_conf=0.3, label=True):
    """persons = [{'bbox_xyxy', 'confidence', 'keypoints': [[x, y, conf] | None] (optional)}] in detector pixels; k = picture px per detector px."""
    for p in persons:
        x0, y0, x1, y1 = (int(round(float(q) * k)) for q in p['bbox_xyxy'])
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 2)
        if label:
            cv2.putText(img, f'Person {float(p["confidence"]):.2f}', (x0, max(18, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        kp = p.get('keypoints') or []
        ok = {i: (int(round(q[0] * k)), int(round(q[1] * k))) for i, q in enumerate(kp) if q is not None and float(q[2]) >= min_conf}
        for a, b in SKELETON:
            if a in ok and b in ok:
                cv2.line(img, ok[a], ok[b], (0, 200, 0), 2)
        for i, c in ok.items():
            cv2.circle(img, c, 4, (0, 255, 0), -1)
        for i in HEAD:
            if i in ok:
                cv2.drawMarker(img, ok[i], (0, 255, 255), cv2.MARKER_CROSS, 12, 2)
        if all(i in ok for i in HIPS):
            m = ((ok[11][0] + ok[12][0]) // 2, (ok[11][1] + ok[12][1]) // 2)
            cv2.drawMarker(img, m, (255, 255, 0), cv2.MARKER_CROSS, 16, 2)
    return img
