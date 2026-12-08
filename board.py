"""Doska holati, asboblar va chizish. Kamera va MediaPipe bu yerda yoq."""
import copy
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import econ
import geometry

W, H, BAR, BH, MH = 1280, 720, 150, 90, 60
BUTTONS = ["QALAM", "BOYASH", "SURISH", "OCHIRISH", "ORQAGA", "OLDINGA", "MODEL", "MENYU"]
MORE = ["SHAKL", "NUQTA", "RANG", "PROYEKTOR", "DOSKA", "KAMERA", "QOL",
        "TOZALASH", "PDF", "RASM", "CHIQISH"]
TOOLS = ["QALAM", "SHAKL", "BOYASH", "SURISH", "NUQTA", "OCHIRISH"]
PAGER, PY, PW = ["<", "", ">", "+"], 672, 60
PX = W - PW * len(PAGER)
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
        self.objects, self.fills, self.history, self.future = [], [], [], []
        self.model = None
        self.pages, self.page = [None], 0
        self.tool, self.color, self.back = "QALAM", 0, 2
        self.big, self.camera, self.hand, self.quit = False, True, True, False
        self.stroke, self.drag = [], None
        self.menu = None
        self.cursor, self.pressed, self.missed = None, False, 0
        self.dwell_from, self.dwell_at, self.fired = 0.0, None, False
        self.message, self.message_until = "", 0.0
        self.asked = (None, 0.0)
        self.version, self.cache = 0, (None, [])

    # ---------- holat ----------
    def snapshot(self):
        return copy.deepcopy((self.objects, self.fills, self.model))

    def remember(self):
        self.history.append(self.snapshot())
        del self.history[:-30]
        self.future = []

    def changed(self):
        self.version += 1

    def say(self, text):
        self.message, self.message_until = text, time.monotonic() + 2.5

    def confirm(self, name):
        """Xavfli amal 3 soniya ichida ikki marta bosilsa bajariladi."""
        if self.asked[0] == name and time.monotonic() - self.asked[1] < 3:
            self.asked = (None, 0.0)
            return True
        self.asked = (name, time.monotonic())
        self.say("Tasdiqlash uchun yana bir marta bosing")
        return False

    def undo(self, source=None, target=None):
        source = self.history if source is None else source
        target = self.future if target is None else target
        if source:
            target.append(self.snapshot())
            self.objects, self.fills, self.model = source.pop()
            self.changed()

    def redo(self):
        self.undo(self.future, self.history)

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

    # ---------- sahifalar ----------
    def state(self):
        return (self.objects, self.fills, self.model, self.history, self.future)

    def restore(self, state):
        state = state or ([], [], None, [], [])
        self.objects, self.fills, self.model, self.history, self.future = state
        self.stroke, self.drag = [], None
        self.changed()

    def go(self, index):
        if 0 <= index < len(self.pages) and index != self.page:
            self.pages[self.page] = self.state()
            self.page = index
            self.restore(self.pages[index])

    def new_page(self):
        self.pages[self.page] = self.state()
        self.page += 1
        self.pages.insert(self.page, None)
        self.restore(None)

    # ---------- tugmalar ----------
    def button_at(self, point):
        x, y = point
        if x < BAR:
            return ("bar", min(int(y // BH), len(BUTTONS) - 1))
        if y >= PY and x >= PX:
            return ("pager", min(int((x - PX) // PW), len(PAGER) - 1))
        if self.menu and x < BAR + 220:
            i = int(y // MH)
            if 0 <= i < len(self.items()):
                return (self.menu, i)
        return None

    def items(self):
        return [n for n, _ in econ.MODELS] if self.menu == "model" else MORE

    def press_button(self, hit):
        where, i = hit
        if where == "pager":
            self.menu = None
            if PAGER[i] == "<":
                self.go(self.page - 1)
            elif PAGER[i] == ">":
                self.go(self.page + 1)
            elif PAGER[i] == "+":
                self.new_page()
            return
        if where == "model":
            self.menu = None
            self.load(i)
            return
        name = BUTTONS[i] if where == "bar" else MORE[i]
        if name in ("MODEL", "MENYU"):
            target = "model" if name == "MODEL" else "more"
            self.menu = None if self.menu == target else target
            return
        self.menu = None
        self.action(name)

    def action(self, name):
        if name in TOOLS:
            self.tool = name
        elif name == "RANG":
            self.color = (self.color + 1) % len(COLORS)
            self.menu = "more"
        elif name == "ORQAGA":
            self.undo()
        elif name == "OLDINGA":
            self.redo()
        elif name == "TOZALASH":
            if self.confirm(name):
                self.clear()
            else:
                self.menu = "more"
        elif name == "CHIQISH":
            if self.confirm(name):
                self.quit = True
            else:
                self.menu = "more"
        elif name == "PROYEKTOR":
            self.big = not self.big
        elif name == "DOSKA":
            self.back = {2: 1, 1: 0, 0: 2}[self.back]
        elif name == "KAMERA":
            self.camera = not self.camera
        elif name == "QOL":
            self.hand = not self.hand
            self.say("Qol boshqaruvi " + ("yoqildi" if self.hand else "ochirildi (H)"))
        elif name == "PDF":
            self.export_pdf()
        elif name == "RASM":
            self.save()

    def picture(self):
        return self.render(np.full((H, W, 3), 255, np.uint8), back=2, ui=False)

    def save(self):
        path = save_folder() / f"chizma_{time.strftime('%Y%m%d_%H%M%S')}.png"
        try:
            path.write_bytes(cv2.imencode(".png", self.picture())[1].tobytes())
            self.say("Saqlandi: " + path.name)
        except OSError:
            self.say("Saqlab bolmadi")

    def export_pdf(self):
        """Bosh bolmagan hamma sahifalar bitta PDF faylga."""
        self.pages[self.page] = current = self.state()
        images = []
        for state in self.pages:
            if state and (state[0] or state[2]):
                self.restore(state)
                images.append(Image.fromarray(cv2.cvtColor(self.picture(), cv2.COLOR_BGR2RGB)))
        self.restore(current)
        if not images:
            self.say("Saqlaydigan chizma yoq")
            return
        path = save_folder() / f"dars_{time.strftime('%Y%m%d_%H%M%S')}.pdf"
        try:
            images[0].save(path, save_all=True, append_images=images[1:], resolution=110)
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
        self.menu = None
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
            self.menu = None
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
        video = frame
        back = self.back if back is None else back
        img = frame if back == 0 else np.full((H, W, 3), 0 if back == 1 else 255, np.uint8)
        ink = (30, 30, 30) if back == 2 else (255, 255, 255)
        line, font = (6, 1.3) if self.big else (3, 1.0)

        def text(s, pos, color=ink, size=0.7, thick=2):
            size, thick = size * font, thick + (1 if self.big else 0)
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
            cv2.arrowedLine(img, o, top, ink, line, cv2.LINE_AA, tipLength=0.025)
            cv2.arrowedLine(img, o, right, ink, line, cv2.LINE_AA, tipLength=0.017)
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
                cv2.polylines(img, [pts], True, o["color"], line, cv2.LINE_AA)
                for pt, ang in zip(pts, geometry.angles(pts)):
                    pos = pt + (pts.mean(axis=0) - pt) * 0.25
                    text(str(ang), (pos[0] - 12, pos[1] + 6))
            else:
                cv2.polylines(img, [outline(o).astype(np.int32)], False, o["color"], line, cv2.LINE_AA)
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
            text("P" + (n or "*"), (econ.X0 - 45 * font, y + 6))
            text("Q" + (n or "*"), (x - 15, econ.Y0 + 28))

        if len(self.stroke) > 1:
            cv2.polylines(img, [np.array(self.stroke, np.int32)], False,
                          COLORS[self.color], line, cv2.LINE_AA)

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

        def button(x, y, w, h, label, fill, size=0.6):
            cv2.rectangle(img, (x, y), (x + w - 4, y + h - 3), fill, -1)
            cv2.putText(img, label, (x + 10, y + h // 2 + 7), FONT, size,
                        (255, 255, 255), 2, cv2.LINE_AA)

        if back != 0 and self.camera:  # burchakdagi kichik kamera oynasi
            img[6:114, W - 198:W - 6] = cv2.resize(video, (192, 108))
        on, off = (0, 140, 255), (60, 60, 60)
        for i, name in enumerate(BUTTONS):
            label, active = name, name == self.tool
            if name == "MENYU" and self.tool in MORE:
                label, active = self.tool, True
            button(0, i * BH, BAR, BH, label, on if active else off)
        for i, name in enumerate(PAGER):
            button(PX + i * PW, PY, PW, H - PY, name or f"{self.page + 1}/{len(self.pages)}",
                   off, 0.55 if not name else 0.8)
        if self.menu:
            for i, name in enumerate(self.items()):
                state = {"PROYEKTOR": self.big, "KAMERA": self.camera, "QOL": self.hand}
                label = name + (": ha" if state[name] else ": yoq") if name in state else name
                button(BAR, i * MH, 220, MH, label, on if name == self.tool else (90, 60, 30))
                if name == "RANG":
                    cv2.circle(img, (BAR + 180, i * MH + 30), 14, COLORS[self.color], -1)
        if time.monotonic() < self.message_until:
            text(self.message, (450, 700), (0, 140, 255), 0.8)
        if self.cursor is not None:
            c = tuple(self.cursor.astype(int))
            cv2.circle(img, c, 10, (0, 255, 0) if self.pressed else (128, 128, 128), 2, cv2.LINE_AA)
            if self.pressed and self.dwell_at is not None and not self.fired:
                part = min((time.monotonic() - self.dwell_from) / DWELL, 1)
                cv2.ellipse(img, c, (22, 22), -90, 0, 360 * part, (0, 140, 255), 4, cv2.LINE_AA)
        return img
