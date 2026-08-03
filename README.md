# VideoToHandTracking

A small OpenCV + MediaPipe prototype that tracks a hand from your webcam and uses the thumb-to-index distance to scrub through a local video.

## What it does

- Captures live webcam input.
- Detects one hand with MediaPipe Hand Landmarker.
- Smooths landmark positions frame-to-frame.
- Measures distance between landmarks **4** (thumb tip) and **8** (index tip).
- Maps that distance to a frame index in `mushrooms.mp4`.
- Shows two windows:
  - `display`: webcam feed with hand landmarks.
  - `vid`: video frame selected by hand gesture.

## Repository contents

- `main.py` — current script.
- `old_main_DO_NOT_USE.py` — old experimental version.
- `requirements.txt` — Python dependencies.
- `hand_landmarker.task` — MediaPipe hand-landmarker model.
- `mushrooms.mp4` / `bomb.mp4` — sample video assets.

## Requirements

- Python 3.10+ (recommended)
- Webcam
- The files `hand_landmarker.task` and `mushrooms.mp4` present in the project root

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

Press `q` to quit.

## Notes

- `main.py` currently opens webcam device `0` (`cv2.VideoCapture(0)`).
- If the camera does not open, check OS camera permissions and whether another app is using it.
- The script expects to run from the repository root so relative asset paths resolve correctly.
