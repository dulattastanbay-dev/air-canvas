# Air Canvas ✍️

Draw in the air with your finger. Point your index finger at the webcam and
move it around to paint; the fingertip is tracked in real time and OpenCV
renders smooth strokes over the live video. **Both hands** are tracked at once,
each with its own independent pen. Everything runs **100% locally** — no frames
leave your machine.

Built on **Google MediaPipe** (HandLandmarker, the modern Tasks API) and
**OpenCV**.

## Gestures

| Gesture | Action |
| --- | --- |
| ☝️ Index finger up (middle down) | **Draw** |
| ✌️ Index + middle up | Move the pen without drawing |
| 🖐️ Open hand (all fingers up) | **Erase** around your fingertip |
| Anything else | Pen up |

## Keys

| Key | Action |
| --- | --- |
| `1`–`6` | Pick a brush colour |
| `[` / `]` | Thinner / thicker brush |
| `c` | Clear the canvas |
| `s` | Save a snapshot (PNG) |
| `q` / `Esc` | Quit |

## Setup

```bash
pip install -r requirements.txt
python hand_draw.py
```

> Requires Python 3.9–3.12 and a webcam. The hand-tracking model
> (`hand_landmarker.task`, ~7.8 MB) downloads automatically on first run.

## Usage

```bash
python hand_draw.py                 # default camera, mirrored view
python hand_draw.py --camera 1      # use a second camera
python hand_draw.py --no-mirror     # don't flip the webcam horizontally
```

## How it works

1. Grabs webcam frames with OpenCV and mirrors them (selfie view).
2. Runs **MediaPipe HandLandmarker** to get 21 landmarks for up to two hands.
3. Reads which fingers are extended on each hand to pick its mode
   (draw / move / erase), keeping a separate pen per hand.
4. Smooths the index-fingertip position (exponential moving average) and
   draws anti-aliased line segments onto a persistent canvas.
5. Composites the canvas over the live frame and overlays the hand skeleton,
   FPS, and current mode.

## Ideas to extend it

- Shape tools (straight lines, rectangles, circles) via held gestures.
- Two-handed mode: one hand draws, the other picks colours.
- Undo/redo stack.
- Export strokes as SVG.
```
