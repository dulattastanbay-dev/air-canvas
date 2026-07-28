"""
Air Canvas -- draw in the air with your finger
==============================================
Point your index finger at the webcam and move it to paint. Both hands are
tracked, each with its own independent pen, via Google MediaPipe's
HandLandmarker; OpenCV draws the strokes and shows the live preview.
Everything runs locally -- no frames leave your machine.

Gestures
--------
* Index finger up (middle down) ....... DRAW
* Index + middle up ................... move the pen without drawing
* Open hand (all fingers up) .......... ERASE around your fingertip
* Anything else ....................... pen up

Keys
----
  1-6   pick a colour        [ / ]   thinner / thicker brush
  c     clear the canvas     s       save a snapshot (PNG)
  q/ESC quit

Usage
-----
    python hand_draw.py
    python hand_draw.py --camera 1 --no-mirror
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit("Missing deps. Run:  pip install -r requirements.txt")

try:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
except ImportError:
    sys.exit("MediaPipe is not installed. Run:  pip install -r requirements.txt")


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_FILE = SCRIPT_DIR / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# 21-point hand topology (pairs of landmark indices) for drawing the skeleton.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm base
]

# Brush palette (BGR). Keys 1-6 select these in order.
PALETTE = [
    (80, 220, 60),    # green
    (60, 80, 240),    # red
    (240, 180, 40),   # blue
    (40, 220, 240),   # yellow
    (240, 120, 240),  # magenta
    (245, 245, 245),  # white
]

# Pen states
DRAW, MOVE, ERASE, IDLE = "Drawing...", "Move", "Erasing...", "Idle"


def ensure_model() -> Path:
    """Return the hand model path, downloading it once if missing."""
    if MODEL_FILE.exists() and MODEL_FILE.stat().st_size > 1_000_000:
        return MODEL_FILE
    print("Downloading hand-tracking model (one-time, ~7.8 MB)...")
    # Download to a temp file first, then move it into place atomically, so an
    # interrupted download can't leave a partial model that gets reused (the
    # size check above would happily accept a truncated >1 MB file).
    tmp = MODEL_FILE.with_name(MODEL_FILE.stem + ".part" + MODEL_FILE.suffix)
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(MODEL_FILE)
    finally:
        tmp.unlink(missing_ok=True)
    print("  done.")
    return MODEL_FILE


def fingers_up(lms) -> dict[str, bool]:
    """Which fingers are extended, from 21 normalized landmarks."""
    up = {}
    for name, tip, pip in (
        ("index", 8, 6), ("middle", 12, 10),
        ("ring", 16, 14), ("pinky", 20, 18),
    ):
        up[name] = lms[tip].y < lms[pip].y  # tip above its knuckle
    # Thumb: tip is farther from the palm side than its joint, in x.
    up["thumb"] = abs(lms[4].x - lms[17].x) > abs(lms[3].x - lms[17].x)
    return up


def classify(up: dict[str, bool]) -> str:
    if up["index"] and not up["middle"]:
        return DRAW
    if all(up[f] for f in ("index", "middle", "ring", "pinky")):
        return ERASE
    if up["index"] and up["middle"]:
        return MOVE
    return IDLE


class AirCanvas:
    def __init__(self, camera: int, mirror: bool) -> None:
        self.camera = camera
        self.mirror = mirror
        self.color_idx = 0
        self.thickness = 6
        self.eraser = 45

        self.canvas: np.ndarray | None = None
        # Per-hand pen state, keyed by handedness ("Left"/"Right"), so the two
        # hands draw independent strokes instead of one line jumping between them.
        self._hands: dict[str, dict] = {}
        self._fps = 0.0

        landmarker_opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(landmarker_opts)

    # -- drawing helpers ---------------------------------------------------- #
    @property
    def color(self):
        return PALETTE[self.color_idx]

    def _draw_skeleton(self, frame, lms, w, h) -> None:
        pts = [(int(p.x * w), int(p.y * h)) for p in lms]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (210, 210, 210), 2, cv2.LINE_AA)
        for i, (x, y) in enumerate(pts):
            shade = (0, 220, 255) if i in (4, 8, 12, 16, 20) else (255, 120, 0)
            cv2.circle(frame, (x, y), 4, shade, -1, cv2.LINE_AA)
        # Highlight the index fingertip (the "pen") in the active colour.
        cv2.circle(frame, pts[8], 10, self.color, 2, cv2.LINE_AA)

    def _apply_pen(self, key: str, mode: str, pt: tuple[int, int]) -> None:
        st = self._hands.setdefault(key, {"prev": None, "smooth": None})
        if mode == DRAW:
            if st["prev"] is not None:
                cv2.line(self.canvas, st["prev"], pt, self.color,
                         self.thickness, cv2.LINE_AA)
            st["prev"] = pt
        elif mode == ERASE:
            cv2.circle(self.canvas, pt, self.eraser, (0, 0, 0), -1)
            st["prev"] = None
        else:  # pen up
            st["prev"] = None

    def _smoothed_tip(self, key: str, lm8, w, h) -> tuple[int, int]:
        raw = (lm8.x * w, lm8.y * h)
        st = self._hands.setdefault(key, {"prev": None, "smooth": None})
        if st["smooth"] is None:
            st["smooth"] = raw
        else:  # exponential smoothing for "ultra smooth" lines
            a = 0.5
            st["smooth"] = (a * raw[0] + (1 - a) * st["smooth"][0],
                            a * raw[1] + (1 - a) * st["smooth"][1])
        return int(st["smooth"][0]), int(st["smooth"][1])

    def _composite(self, frame) -> np.ndarray:
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        inv = cv2.bitwise_not(mask)
        bg = cv2.bitwise_and(frame, frame, mask=inv)
        return cv2.add(bg, self.canvas)

    def _hud(self, frame, mode: str) -> None:
        h, w = frame.shape[:2]
        mode_color = {DRAW: (80, 220, 60), ERASE: (60, 80, 240)}.get(
            mode, (220, 220, 220))
        cv2.putText(frame, f"FPS: {self._fps:.0f}", (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 220, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, mode, (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    mode_color, 2, cv2.LINE_AA)
        # Brush swatch + size.
        cv2.rectangle(frame, (w - 70, 18), (w - 20, 58), self.color, -1)
        cv2.rectangle(frame, (w - 70, 18), (w - 20, 58), (255, 255, 255), 1)
        cv2.putText(frame, f"{self.thickness}px", (w - 120, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(frame, "1-6 colour  [ ] size  c clear  s save  q quit",
                    (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1, cv2.LINE_AA)

    # -- key handling ------------------------------------------------------- #
    def _handle_key(self, key: int, display) -> bool:
        """Return False to quit."""
        if key in (ord("q"), 27):
            return False
        if key == ord("c"):
            self.canvas[:] = 0
        elif key == ord("s"):
            name = SCRIPT_DIR / f"drawing_{int(time.time())}.png"
            cv2.imwrite(str(name), display)
            print(f"Saved {name.name}")
        elif key == ord("["):
            self.thickness = max(2, self.thickness - 2)
        elif key == ord("]"):
            self.thickness = min(40, self.thickness + 2)
        elif ord("1") <= key <= ord("6"):
            self.color_idx = key - ord("1")
        return True

    # -- main loop ---------------------------------------------------------- #
    def run(self) -> None:
        cap = cv2.VideoCapture(self.camera)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera #{self.camera}.")
        print("Air Canvas running. Index finger to draw, open hand to erase.")
        print("Press q (or ESC) in the window to quit.\n")

        start = time.monotonic()
        last_ts = -1
        last_t = start
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Lost the camera feed, stopping.")
                    break
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                if self.canvas is None:
                    self.canvas = np.zeros((h, w, 3), dtype=np.uint8)

                # MediaPipe wants RGB; VIDEO mode needs an increasing timestamp.
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts = max(last_ts + 1, int((time.monotonic() - start) * 1000))
                last_ts = ts
                result = self.landmarker.detect_for_video(mp_img, ts)

                modes: list[str] = []
                seen: set[str] = set()
                for i, lms in enumerate(result.hand_landmarks or []):
                    # Key per physical hand by handedness; fall back per index.
                    handed = result.handedness
                    label = (handed[i][0].category_name
                             if handed and i < len(handed) else f"H{i}")
                    key = label if label not in seen else f"{label}{i}"
                    seen.add(key)

                    mode = classify(fingers_up(lms))
                    modes.append(mode)
                    pt = self._smoothed_tip(key, lms[8], w, h)
                    self._apply_pen(key, mode, pt)
                    self._draw_skeleton(frame, lms, w, h)
                    if mode == ERASE:
                        cv2.circle(frame, pt, self.eraser, (60, 80, 240), 2)
                    wx, wy = int(lms[0].x * w), int(lms[0].y * h)
                    cv2.putText(frame, f"{label}: {mode}", (wx - 30, wy + 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color, 1,
                                cv2.LINE_AA)
                # Forget hands that are no longer on screen (reset their pens).
                for gone in [k for k in self._hands if k not in seen]:
                    del self._hands[gone]
                # Top-left HUD shows the most "active" gesture across both hands.
                mode = next((m for m in (DRAW, ERASE, MOVE) if m in modes), IDLE)

                # FPS (smoothed).
                now = time.monotonic()
                inst = 1.0 / max(now - last_t, 1e-6)
                last_t = now
                self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst

                display = self._composite(frame)
                self._hud(display, mode)
                cv2.imshow("Air Canvas (q to quit)", display)
                key = cv2.waitKey(1) & 0xFF
                if key != 255 and not self._handle_key(key, display):
                    break
        except KeyboardInterrupt:
            print("\nStopped by user.")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.landmarker.close()


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Draw in the air with your finger.")
    p.add_argument("--camera", type=int, default=0, help="Camera index.")
    p.add_argument("--no-mirror", action="store_true",
                   help="Don't mirror the webcam (mirror is on by default).")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        AirCanvas(camera=args.camera, mirror=not args.no_mirror).run()
    except (RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
