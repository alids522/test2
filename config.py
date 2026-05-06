"""
config.py
Configuration constants for the application.
"""

# Window naming
WINDOW_NAME_PREFIX = "Car Detection"

# Default screen capture size
DEFAULT_SCREEN_WIDTH = 1280
DEFAULT_SCREEN_HEIGHT = 720

# Model
MODEL_FILE = "yolov8n.pt"
MODEL_URL = "https://ultralytics.com/assets/models/yolov8n.pt"

# COCO class id for car
CAR_CLASS_ID = 2
CAR_CLASS_NAME = "car"

# Default confidence threshold
DEFAULT_CONFIDENCE = 0.5

# Buffer frames to keep for emergencies (for saving pre-frames)
BUFFER_FRAMES = 60  # keep last 60 frames (~2-4 seconds depending on FPS)
EMERGENCY_PRE_FRAMES = 5
EMERGENCY_COOLDOWN = 10  # seconds

# Recording
RECORD_FPS = 20

# Performance
MIN_FPS_TARGET = 15

# Emergency visual behavior
EMERGENCY_OVERLAY_DURATION = 10  # seconds
EMERGENCY_BLINK_INTERVAL = 0.3  # seconds

# Directories
CAPTURES_DIR = "captures"
EMERGENCIES_DIR = "emergencies"
DETECTIONS_DIR = "detections"
