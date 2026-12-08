"""Qolda chizilgan chiziqni aniq geometrik shaklga aylantirish."""
import cv2
import numpy as np


def recognize(points):
    """('circle'|'triangle'|'quad'|'line'|'free', malumot) qaytaradi."""
    p = np.array(points, dtype=np.float32)
    if len(p) < 8:
        return "free", p
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    if length < 60:
        return "free", p

    chord = float(np.linalg.norm(p[-1] - p[0]))
    if chord < 0.2 * length:  # yopiq shakl
        hull = cv2.convexHull(p)
        area = cv2.contourArea(hull)
        per = cv2.arcLength(hull, True)
        if area < 400:
            return "free", p
        roundness = 4 * np.pi * area / per ** 2
        corners = cv2.approxPolyDP(hull, 0.04 * per, True).reshape(-1, 2)
        if len(corners) == 3:
            return "triangle", corners
        if len(corners) == 4 and roundness < 0.84:
            return "quad", corners
        if roundness > 0.82:
            (x, y), r = cv2.minEnclosingCircle(hull)
            r = (r + np.sqrt(area / np.pi)) / 2
            return "circle", (np.array([x, y]), float(r))
        return "free", p

    d = (p[-1] - p[0]) / chord  # togri chiziqdan eng katta ogish
    rel = p - p[0]
    if np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0]).max() < 0.08 * chord:
        return "line", np.array([p[0], p[-1]])
    return "free", p


def angles(corners):
    """Kopburchak burchaklari, butun gradusda; yigindisi aniq 180 yoki 360."""
    c = np.array(corners, dtype=float)
    n = len(c)
    raw = []
    for i in range(n):
        a, b = c[i - 1] - c[i], c[(i + 1) % n] - c[i]
        cos = a.dot(b) / (np.linalg.norm(a) * np.linalg.norm(b))
        raw.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    out = [int(v) for v in raw]
    rest = 180 * (n - 2) - sum(out)
    for i in sorted(range(n), key=lambda i: out[i] - raw[i])[:max(rest, 0)]:
        out[i] += 1
    return out


def draw(img, shape, color=(0, 255, 255)):
    kind, data = shape
    if kind == "circle":
        center, r = data
        c = tuple(int(v) for v in center)
        cv2.circle(img, c, int(r), color, 3, cv2.LINE_AA)
        cv2.circle(img, c, 4, color, -1, cv2.LINE_AA)
        return
    pts = np.array(data, dtype=np.int32)
    closed = kind in ("triangle", "quad")
    cv2.polylines(img, [pts], closed, color, 3, cv2.LINE_AA)
    if closed:
        center = pts.mean(axis=0)
        for pt, ang in zip(pts, angles(pts)):
            pos = pt + (center - pt) * 0.25
            cv2.putText(img, str(ang), (int(pos[0]) - 12, int(pos[1]) + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
