# VideoToHandTracking

Small Python project that uses MediaPipe hand tracking and OpenCV to map hand motion from a webcam to playback position in a local video.

## What it does

- Captures live webcam input.
- Detects one hand and tracks landmarks.
- Measures thumb-tip to index-tip distance (landmarks 4 and 8).
- Uses that distance to seek through `mushrooms.mp4`. You can also edit the code in a very simple way to also track though `bomb.mp4`
- Shows two windows:
  - `display`: webcam feed with drawn hand points
  - `vid`: video frame selected by hand distance

## Repository contents

- `main.py` — current runnable script
- `requirements.txt` — pinned dependencies
- `hand_landmarker.task` — MediaPipe hand model asset
- `mushrooms.mp4` / `bomb.mp4` — sample video assets
- `old_main_DO_NOT_USE.py` — older experimental script

## Requirements

- Python 3
- A working webcam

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

- `main.py` currently uses webcam index `0` and loads `mushrooms.mp4` by default.
- Keep `hand_landmarker.task` in the project root so the model path resolves correctly.
