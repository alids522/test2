"""
logger.py
Logging utilities for detections (toggleable).
"""
import os
import csv
from datetime import datetime, timezone
from config import *

class DetectionsLogger:
    def __init__(self):
        self.enabled = False
        os.makedirs(DETECTIONS_DIR, exist_ok=True)
        self.csv_path = os.path.join(DETECTIONS_DIR, "log.csv")
        # ensure header exists
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["utc_timestamp", "num_cars", "avg_confidence", "source"])

    def log_frame(self, num_cars, avg_conf, source):
        if not self.enabled:
            return
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([datetime.now(timezone.utc).isoformat(),
                             num_cars, f"{avg_conf:.3f}", source])
