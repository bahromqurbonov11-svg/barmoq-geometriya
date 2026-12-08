"""Barmoq bilan geometriya chizish (sinov versiyasi)."""
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from board import Board, H, W

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
WINDOW = "Barmoq geometriya"
# Page Up / Page Down va chap / ong strelka kodlari (Windows va Linux)
PREVIOUS = {0x210000, 0x250000, 65365, 65361}
NEXT = {0x220000, 0x270000, 65366, 65363}
KEYS = {"z": "ORQAGA", "y": "OLDINGA", "c": "TOZALASH", "s": "RASM", "p": "PDF",
        "b": "DOSKA", "h": "QOL", "k": "KAMERA", "m": "PROYEKTOR", "q": "CHIQISH"}


def model_bytes():
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
    path = base / "hand_landmarker.task"
    if not path.exists():
        print("Model yuklanmoqda (faqat birinchi marta internet kerak)...", flush=True)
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


def fit(frame):
    """Kamera tasvirini nisbatini buzmay 1280x720 ga keltirish (ortigi qirqiladi)."""
    h, w = frame.shape[:2]
    k = max(W / w, H / h)
    big = cv2.resize(frame, (round(w * k), round(h * k)))
    y, x = (big.shape[0] - H) // 2, (big.shape[1] - W) // 2
    return big[y:y + H, x:x + W].copy()


def stretch(v, size):
    """Kadr chetiga yetish oson bolishi uchun orta 80% butun ekranga yoyiladi."""
    return float(np.clip((v - 0.1) / 0.8, 0, 1) * (size - 1))


def fail(text):
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, WINDOW, 0x10)
    sys.exit(text)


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
        fail("Kamera ochilmadi. Boshqa dastur kamerani band qilmaganini tekshiring.")

    board, start, last_ms = Board(), time.monotonic(), -1
    mouse = {"down": False, "pos": None, "last": 0.0, "events": []}

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse["down"] = True
        elif event == cv2.EVENT_LBUTTONUP:
            mouse["down"] = False
        elif event != cv2.EVENT_MOUSEMOVE:
            return
        mouse["last"] = time.monotonic()
        mouse["events"].append(("draw" if mouse["down"] else "idle", (x, y)))

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, W, H)
    cv2.setMouseCallback(WINDOW, on_mouse)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
    full, frames = False, 0
    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = camera.read()
            if not ok:
                fail("Kameradan tasvir kelmayapti.")
            frame = fit(cv2.flip(frame, 1))
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            last_ms = max(last_ms + 1, int((time.monotonic() - start) * 1000))
            result = detector.detect_for_video(image, last_ms)

            events, mouse["events"] = mouse["events"], []
            if events or mouse["down"] or time.monotonic() - mouse["last"] < 1.0:
                for mode, pos in events:  # sichqoncha ishlayotganda qol hisobga olinmaydi
                    board.pointer(mode, pos, mouse=True)
            else:
                mode, point = "idle", None
                if result.hand_landmarks:
                    lm = result.hand_landmarks[0]
                    mode = gesture(lm)
                    tip = lm[9] if mode == "erase" else lm[8]
                    point = (stretch(tip.x, W), stretch(tip.y, H))
                if board.hand:
                    board.pointer(mode, point)
                else:
                    board.pointer("idle", None)
                    board.cursor = None

            cv2.imshow(WINDOW, board.render(frame))
            frames += 1
            if frames == 10:  # ochilganda oldinga chiqsin, keyin boshqa oynalarga xalaqit bermasin
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 0)

            code = cv2.waitKeyEx(1)
            if code in PREVIOUS:  # prezentatsiya pulti yoki strelkalar
                board.go(board.page - 1)
            elif code in NEXT:
                if board.page == len(board.pages) - 1 and (board.objects or board.model):
                    board.new_page()
                else:
                    board.go(board.page + 1)
            key = chr(code & 0xFF).lower() if 0 <= code < 256 else ""
            if key in KEYS:
                board.action(KEYS[key])
            elif key == "f":
                full = not full
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
            if board.quit or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
