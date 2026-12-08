"""Barmoq bilan geometriya chizish (sinov versiyasi)."""
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

import geometry

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
WINDOW = "Barmoq geometriya"
HELP = "1 barmoq: chizish | 2 barmoq: toxtash | kaft: ochirish | Z C S T B Q"


def model_bytes():
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
    path = base / "hand_landmarker.task"
    if not path.exists():
        print("Model yuklanmoqda (faqat birinchi marta internet kerak)...")
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    return path.read_bytes()


def gesture(lm):
    """'draw', 'erase' yoki 'idle'."""
    def dist(i):
        return np.hypot(lm[i].x - lm[0].x, lm[i].y - lm[0].y)
    up = [dist(tip) > dist(tip - 2) * 1.15 for tip in (8, 12, 16, 20)]
    if all(up):
        return "erase"
    if up == [True, False, False, False]:
        return "draw"
    return "idle"


class Board:
    def __init__(self):
        self.shapes, self.stroke = [], []
        self.correct = True
        self.missed = 0

    def update(self, mode, point):
        if mode == "draw":
            self.missed = 0
            if self.stroke:  # titrashni kamaytirish
                last = np.array(self.stroke[-1])
                point = tuple(last * 0.5 + np.array(point) * 0.5)
            self.stroke.append(point)
            return
        self.missed += 1
        if self.missed >= 5:  # qisqa uzilish chiziqni bolmasin
            self.finish()
        if mode == "erase":
            self.finish()
            self.shapes = [s for s in self.shapes if not near(s, point)]

    def finish(self):
        if len(self.stroke) > 2:
            shape = (geometry.recognize(self.stroke) if self.correct
                     else ("free", np.array(self.stroke)))
            self.shapes.append(shape)
        self.stroke = []


def near(shape, point, radius=50):
    kind, data = shape
    p = np.array(point, dtype=float)
    if kind == "circle":
        return abs(np.linalg.norm(p - data[0]) - data[1]) < radius
    pts = np.array(data, dtype=float)
    if kind in ("triangle", "quad"):
        pts = np.vstack([pts, pts[:1]])
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        t = np.clip((p - a).dot(ab) / max(ab.dot(ab), 1e-9), 0, 1)
        if np.linalg.norm(p - (a + t * ab)) < radius:
            return True
    return False


def main():
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    camera = cv2.VideoCapture(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not camera.isOpened():
        sys.exit("Kamera ochilmadi. Boshqa raqam bilan sinang: python main.py 1")

    board, black, start, last_ms = Board(), False, time.monotonic(), -1
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            last_ms = max(last_ms + 1, int((time.monotonic() - start) * 1000))
            result = detector.detect_for_video(image, last_ms)

            mode, point = "idle", None
            if result.hand_landmarks:
                lm = result.hand_landmarks[0]
                mode = gesture(lm)
                tip = lm[9] if mode == "erase" else lm[8]
                point = (tip.x * w, tip.y * h)
            board.update(mode, point)

            view = np.zeros_like(frame) if black else frame
            for shape in board.shapes:
                geometry.draw(view, shape)
            if len(board.stroke) > 1:
                geometry.draw(view, ("free", board.stroke), (0, 255, 0))
            if point:
                color = {"draw": (0, 255, 0), "erase": (0, 0, 255)}.get(mode, (255, 255, 255))
                cv2.circle(view, (int(point[0]), int(point[1])),
                           50 if mode == "erase" else 10, color, 2)
            cv2.putText(view, HELP, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("c"):
                board.shapes, board.stroke = [], []
            elif key == ord("z") and board.shapes:
                board.shapes.pop()
            elif key == ord("t"):
                board.correct = not board.correct
            elif key == ord("b"):
                black = not black
            elif key == ord("s"):
                ok, png = cv2.imencode(".png", view)
                Path(f"chizma_{int(time.time())}.png").write_bytes(png.tobytes())
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
