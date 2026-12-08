"""Doska holati, asboblar va chizish. Kamera va MediaPipe bu yerda yoq."""
import copy
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import econ
import geometry

W, H, BAR, BH = 1280, 720, 150, 60
TOOLS = ["QALAM", "SHAKL", "BOYASH", "SURISH", "NUQTA", "OCHIRISH"]
BUTTONS = TOOLS + ["RANG", "MODEL", "ORQAGA", "TOZALASH", "DOSKA", "SAQLASH"]
COLORS = [(0, 200, 255), (230, 120, 30), (60, 60, 230), (60, 160, 40), (200, 60, 170)]
DWELL = 0.7
FONT = cv2.FONT_HERSHEY_SIMPLEX


def save_folder():
    return Path(sys.executable if getattr(sys, "frozen", False) else __file__).parent


def outline(o):
    """Obyektning siniq chiziq korinishi."""
    if o["kind"] == "circle":
        t = np.linspace(0, 2 * np.pi, 90)
        return o["pts"][0] + o["r"] * np.c_[np.cos(t), np.sin(t)]
    p = o["pts"]
    return np.vstack([p, p[:1]]) if o["kind"] in ("triangle", "quad") else p


def distance(o, point):
    p = outline(o)
    a, ab = p[:-1], np.diff(p, axis=0)
    t = np.clip(((point - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    d = np.linalg.norm(a + t[:, None] * ab - point, axis=1)
    return float(d.min()), a[d.argmin()] + t[d.argmin()] * ab[d.argmin()]


def smooth(points):
    p = np.array(points, float)
    if len(p) < 7:
        return p
    k = np.ones(7) / 7
    pad = np.pad(p, ((3, 3), (0, 0)), mode="edge")
    out = np.c_[np.convolve(pad[:, 0], k, "valid"), np.convolve(pad[:, 1], k, "valid")]
    out[0], out[-1] = p[0], p[-1]
    return out


class Board:
    def __init__(self):
        self.objects, self.fills, self.history = [], [], []
        self.model = None
        self.tool, self.color, self.back = "QALAM", 0, 0
        self.stroke, self.drag = [], None
        self.menu = False
        self.cursor, self.pressed, self.missed = None, False, 0
        self.dwell_from, self.dwell_at, self.fired = 0.0, None, False
        self.message, self.message_until = "", 0.0
        self.version, self.cache = 0, (None, [])

    # ---------- holat ----------
    def remember(self):
        self.history.append(copy.deepcopy((self.objects, self.fills, self.model)))
        del self.history[:-30]

    def changed(self):
        self.version += 1

    def say(self, text):
        self.message, self.message_until = text, time.monotonic() + 2.5

    def undo(self):
        if self.history:
            self.objects, self.fills, self.model = self.history.pop()
            self.changed()

    def clear(self):
        self.remember()
        self.objects, self.fills, self.model = [], [], None
        self.changed()

    def load(self, index):
        self.remember()
        ylab, xlab, title, curves = econ.MODELS[index][1]()
        self.model = (ylab, xlab, title)
        self.objects, self.fills = curves, []
        self.tool = "SURISH"
        self.changed()

    # ---------- tugmalar ----------
    def button_at(self, point):
        x, y = point
        if x < BAR:
            return ("bar", min(int(y // BH), len(BUTTONS) - 1))
        if self.menu and x < BAR + 220:
            i = int(y // BH)
            if 0 <= i < len(econ.MODELS):
                return ("menu", i)
        return None

    def press_button(self, hit):
        where, i = hit
        if where == "menu":
            self.menu = False
            self.load(i)
            return
        name = BUTTONS[i]
        self.menu = name == "MODEL" and not self.menu
        if name in TOOLS:
            self.tool = name
        elif name == "RANG":
            self.color = (self.color + 1) % len(COLORS)
        elif name == "ORQAGA":
            self.undo()
        elif name == "TOZALASH":
            self.clear()
        elif name == "DOSKA":
            self.back = (self.back + 1) % 3
        elif name == "SAQLASH":
            self.save()

    def save(self):
        img = self.render(np.full((H, W, 3), 255, np.uint8), back=2, ui=False)
        path = save_folder() / f"chizma_{time.strftime('%Y%m%d_%H%M%S')}.png"
        try:
            path.write_bytes(cv2.imencode(".png", img)[1].tobytes())
            self.say("Saqlandi: " + path.name)
        except OSError:
            self.say("Saqlab bolmadi")

    # ---------- korsatkich ----------
    def pointer(self, mode, point, now=None, mouse=False):
        """mode: 'draw' (bosilgan), 'erase', 'idle'."""
        now = time.monotonic() if now is None else now
        if point is not None:
            point = np.array(point, float)
            self.cursor = point
        if mode == "draw" and point is not None:
            self.missed = 0
            first = not self.pressed
            self.pressed = True
            self._press(point, now, first, mouse)
            return
        self.missed += 1
        if self.pressed and (mouse or self.missed >= 5 or mode == "erase"):
            self._release()
        if mode == "erase" and point is not None:
            self.erase(point)

    def _press(self, point, now, first, mouse):
        hit = self.button_at(point)
        clicky = hit or self.tool == "BOYASH"
        if clicky and not self.stroke and self.drag is None:
            if mouse:
                if first:
                    self._click(point, hit)
                return
            moved = self.dwell_at is None or np.linalg.norm(point - self.dwell_at) > 30
            if first or moved:
                self.dwell_at, self.dwell_from, self.fired = point, now, False
            elif not self.fired and now - self.dwell_from >= DWELL:
                self.fired = True
                self._click(point, hit)
            return
        self.dwell_at = None
        if hit:
            return
        self.menu = False
        if self.tool in ("QALAM", "SHAKL"):
            if self.stroke and not mouse:
                point = (self.stroke[-1] + point) / 2
            self.stroke.append(point)
        elif self.tool == "SURISH":
            if first:
                near = [(distance(o, point)[0], i) for i, o in enumerate(self.objects)]
                if near and min(near)[0] < 45:
                    self.remember()
                    o = self.objects[min(near)[1]]
                    o.setdefault("ghost", o["pts"].copy())
                    self.drag = (o, point)
            elif self.drag:
                o, last = self.drag
                o["pts"] = o["pts"] + (point - last)
                self.drag = (o, point)
                self.changed()
        elif self.tool == "OCHIRISH":
            self.erase(point)

    def _click(self, point, hit):
        if hit:
            self.press_button(hit)
        else:
            self.menu = False
            self.fill(point)

    def _release(self):
        if self.drag and self.drag[0].get("role"):
            self.drag[0]["pts"] = econ.extend(self.drag[0]["pts"])
            self.changed()
        self.pressed, self.drag, self.dwell_at = False, None, None
        if len(self.stroke) > 2:
            self.remember()
            color = COLORS[self.color]
            if self.tool == "SHAKL":
                kind, data = geometry.recognize(self.stroke)
            else:
                kind, data = "curve", smooth(self.stroke)
            if kind == "circle":
                o = dict(kind=kind, pts=np.array([data[0]], float), r=data[1])
            else:
                o = dict(kind="curve" if kind in ("free", "line") else kind,
                         pts=np.array(data, float))
            o.update(color=color, label="", role=None)
            self.objects.append(o)
            self.changed()
        self.stroke = []

    # ---------- boyash va ochirish ----------
    def region(self, seed):
        """Chiziqlar bilan yopilgan soha maskasi; ochiq bolsa None."""
        wall = np.zeros((H, W), np.uint8)
        for o in self.objects:
            cv2.polylines(wall, [outline(o).astype(np.int32)], False, 255, 3)
        if self.model:
            cv2.line(wall, (econ.X0, econ.Y0), (econ.X0, econ.Y0 - econ.H - 40), 255, 3)
            cv2.line(wall, (econ.X0, econ.Y0), (econ.X0 + econ.W + 40, econ.Y0), 255, 3)
        for e in self.equilibria():
            x, y = int(e[0]), int(e[1])
            cv2.line(wall, (econ.X0, y), (x, y), 255, 3)
            cv2.line(wall, (x, y), (x, econ.Y0), 255, 3)
        x, y = int(seed[0]), int(seed[1])
        if not (0 <= x < W and 0 <= y < H) or wall[y, x]:
            return None
        mask = np.zeros((H + 2, W + 2), np.uint8)
        cv2.floodFill(wall, mask, (x, y), 128)
        area = wall == 128
        if area[0].any() or area[-1].any() or area[:, 0].any() or area[:, -1].any():
            return None
        return cv2.dilate(area.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    def fill(self, seed):
        if self.region(seed) is None:
            self.say("Bu soha yopiq emas")
            return
        self.remember()
        self.fills.append((np.array(seed, float), COLORS[self.color]))
        self.changed()

    def erase(self, point, radius=35):
        keep = [o for o in self.objects if distance(o, point)[0] >= radius]
        fills = self.fills
        if len(keep) == len(self.objects):  # chiziq yoq: boyoqni ochirish
            x, y = int(np.clip(point[0], 0, W - 1)), int(np.clip(point[1], 0, H - 1))
            fills = [f for f, m in zip(self.fills, self.masks()) if m is None or not m[y, x]]
            if len(fills) == len(self.fills):
                return
        self.remember()
        self.objects, self.fills = keep, fills
        self.changed()

    def masks(self):
        if self.cache[0] != self.version:
            self.cache = (self.version, [self.region(s) for s, _ in self.fills])
        return self.cache[1]

    def equilibria(self):
        if not self.model:
            return []
        found = [econ.intersect(d["pts"], s["pts"])
                 for d in self.objects if d.get("role") == "D"
                 for s in self.objects if s.get("role") == "S"]
        return [e for e in found if e is not None]

    # ---------- chizish ----------
    def render(self, frame, back=None, ui=True):
        back = self.back if back is None else back
        img = frame if back == 0 else np.full((H, W, 3), 0 if back == 1 else 255, np.uint8)
        ink = (30, 30, 30) if back == 2 else (255, 255, 255)

        def text(s, pos, color=ink, size=0.7, thick=2):
            org = (int(pos[0]), int(pos[1]))
            if back == 0:
                cv2.putText(img, s, org, FONT, size, (0, 0, 0), thick + 3, cv2.LINE_AA)
            cv2.putText(img, s, org, FONT, size, color, thick, cv2.LINE_AA)

        def dashed(a, b, color):
            a, b = np.array(a, float), np.array(b, float)
            n = max(int(np.linalg.norm(b - a) // 14), 1)
            for i in range(n):
                p, q = a + (b - a) * i / n, a + (b - a) * (i + 0.55) / n
                cv2.line(img, tuple(p.astype(int)), tuple(q.astype(int)), color, 2, cv2.LINE_AA)

        for (_, color), m in zip(self.fills, self.masks()):
            if m is not None:
                img[m] = (img[m] * 0.55 + np.array(color) * 0.45).astype(np.uint8)

        if self.model:
            ylab, xlab, title = self.model
            o = (econ.X0, econ.Y0)
            top, right = (econ.X0, econ.Y0 - econ.H - 40), (econ.X0 + econ.W + 40, econ.Y0)
            cv2.arrowedLine(img, o, top, ink, 3, cv2.LINE_AA, tipLength=0.025)
            cv2.arrowedLine(img, o, right, ink, 3, cv2.LINE_AA, tipLength=0.017)
            text(ylab, (top[0] - 60, top[1] - 8))
            text(xlab, (right[0] - 180, right[1] + 35))
            text("0", (o[0] - 22, o[1] + 25))
            text(title, (520, 40), size=0.9)

        for o in self.objects:
            if "ghost" in o and np.abs(o["ghost"] - o["pts"]).max() > 5:
                g = o["ghost"]
                for i in range(0, len(g) - 1, 6):
                    cv2.line(img, tuple(g[i].astype(int)),
                             tuple(g[min(i + 3, len(g) - 1)].astype(int)), (150, 150, 150), 2)
            if o["kind"] in ("triangle", "quad"):
                pts = o["pts"].astype(np.int32)
                cv2.polylines(img, [pts], True, o["color"], 3, cv2.LINE_AA)
                for pt, ang in zip(pts, geometry.angles(pts)):
                    pos = pt + (pts.mean(axis=0) - pt) * 0.25
                    text(str(ang), (pos[0] - 12, pos[1] + 6))
            else:
                cv2.polylines(img, [outline(o).astype(np.int32)], False, o["color"], 3, cv2.LINE_AA)
            if o["label"]:
                end = o["pts"][o.get("at", -1)]
                text(o["label"], (min(end[0] + 8, W - 110), max(end[1] - 8, 75)), o["color"], 0.8)

        for i, e in enumerate(self.equilibria()):
            x, y = int(e[0]), int(e[1])
            dashed((econ.X0, y), (x, y), ink)
            dashed((x, y), (x, econ.Y0), ink)
            cv2.circle(img, (x, y), 7, ink, -1, cv2.LINE_AA)
            n = str(i + 1) if len(self.equilibria()) > 1 else ""
            text("E" + n, (x + 12, y + 6))
            text("P" + (n or "*"), (econ.X0 - 45, y + 6))
            text("Q" + (n or "*"), (x - 15, econ.Y0 + 28))

        if len(self.stroke) > 1:
            cv2.polylines(img, [np.array(self.stroke, np.int32)], False,
                          COLORS[self.color], 3, cv2.LINE_AA)

        if not ui:
            return img

        if self.tool == "NUQTA" and self.model and self.cursor is not None and self.objects:
            d, p = min((distance(o, self.cursor) for o in self.objects), key=lambda r: r[0])
            if d < 60:
                x, y = int(p[0]), int(p[1])
                dashed((econ.X0, y), (x, y), (0, 140, 255))
                dashed((x, y), (x, econ.Y0), (0, 140, 255))
                cv2.circle(img, (x, y), 8, (0, 140, 255), -1, cv2.LINE_AA)
                u = (p[0] - econ.X0) / econ.W * 100
                v = (econ.Y0 - p[1]) / econ.H * 100
                text(f"x={u:.0f}  y={v:.0f}", (x + 12, y - 12))

        for i, name in enumerate(BUTTONS):
            active = name == self.tool
            cv2.rectangle(img, (0, i * BH), (BAR - 4, (i + 1) * BH - 3),
                          (0, 140, 255) if active else (60, 60, 60), -1)
            cv2.putText(img, name, (10, i * BH + 37), FONT, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            if name == "RANG":
                cv2.circle(img, (BAR - 30, i * BH + 30), 14, COLORS[self.color], -1)
        if self.menu:
            for i, (name, _) in enumerate(econ.MODELS):
                cv2.rectangle(img, (BAR, i * BH), (BAR + 216, (i + 1) * BH - 3), (90, 60, 30), -1)
                cv2.putText(img, name, (BAR + 12, i * BH + 37), FONT, 0.7,
                            (255, 255, 255), 2, cv2.LINE_AA)
        if time.monotonic() < self.message_until:
            text(self.message, (450, 700), (0, 140, 255), 0.8)
        if self.cursor is not None:
            c = tuple(self.cursor.astype(int))
            cv2.circle(img, c, 10, (0, 255, 0) if self.pressed else (128, 128, 128), 2, cv2.LINE_AA)
            if self.pressed and self.dwell_at is not None and not self.fired:
                part = min((time.monotonic() - self.dwell_from) / DWELL, 1)
                cv2.ellipse(img, c, (22, 22), -90, 0, 360 * part, (0, 140, 255), 4, cv2.LINE_AA)
        return img
