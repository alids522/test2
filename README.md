# Car Detection — Real-time Desktop Application

This application performs real-time car detection (YOLOv8n) from either a webcam or a screen capture, draws bounding boxes for cars, shows live FPS and timestamp, and includes an emergency collision-detection system with visual/audio/notification alerts and logging.

Key features:
- Dual input: Webcam (cycle with `C`) and Screen Share (toggle with `S`).
- YOLOv8n (`yolov8n.pt`) auto-download if missing.
- Detects only "car" (COCO class id 2).
- Emergency detection (collision) with overlay, blink, audio, desktop notification, saving pre-frames, and logging.
- Snapshot (`P`), Recording (`R`), Confidence threshold adjust (`+`/`-`), mute (`M`), test emergency (`T`), frame logging (`L`).

Requirements
- Python 3.9+
- See `requirements.txt` for pinned versions.

Installation
1. Create and activate a virtualenv:
   python -m venv venv
   source venv/bin/activate   # or venv\Scripts\activate on Windows

2. Install dependencies:
   pip install -r requirements.txt

Usage
- Run:
  python main.py

Controls (in-app)
- Q or ESC : Quit
- S        : Toggle source (Webcam <-> Screen)
- C        : Cycle webcams (when using webcam)
- P        : Snapshot (saves captures/*.png)
- R        : Start/Stop recording (saves captures/*.mp4)
- + / -    : Increase / Decrease confidence threshold
- E        : Enable/Disable emergency detection
- M        : Mute / Unmute audio alerts
- T        : Test emergency (simulate)
- L        : Toggle per-frame logging (saves detections/log.csv)
- I        : Toggle info panel (stub)
- D        : Enter ROI draw mode (stub)

Notes & Troubleshooting
- If the webcam cannot be opened, the app falls back to screen capture.
- If screen capture permissions are missing (macOS), you must grant screen recording permissions in System Preferences -> Security & Privacy.
- The model file `yolov8n.pt` will be downloaded to the working directory if not present. If download fails, ensure you have network access.
- If `alert.wav` is placed in the working directory, it will be played on emergencies; otherwise a system bell is used.

Extending
- ROI drawing, privacy mode, and movable dashboard are scaffolded in the code and can be extended.
- The simple tracker can be replaced by `sort` or other multi-object trackers for improved robustness.

License
- MIT-style — use at your own risk.
