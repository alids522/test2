"""
detector.py
Wraps ultralytics YOLOv8 model loading, downloading if needed, and prediction.
Filters results to only the 'car' COCO class (id = 2).
"""
import os
import time
import numpy as np
from ultralytics import YOLO

from config import *
import requests

class Detector:
    def __init__(self, confidence_threshold=DEFAULT_CONFIDENCE):
        self.confidence_threshold = confidence_threshold
        self.model_path = MODEL_FILE
        self._ensure_model()
        try:
            self.model = YOLO(self.model_path)
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model: {e}")
        self.latest_confidences = []

    def _ensure_model(self):
        if os.path.exists(self.model_path):
            return
        print(f"[INFO] Model file {self.model_path} not found. Downloading...")
        try:
            r = requests.get(MODEL_URL, stream=True, timeout=30)
            r.raise_for_status()
            total = int(r.headers.get('content-length', 0))
            with open(self.model_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            print("[INFO] Model downloaded.")
        except Exception as e:
            raise RuntimeError(f"Failed to download model: {e}")

    def set_confidence(self, thr):
        self.confidence_threshold = thr

    def predict(self, frame):
        """
        Run model.predict on the frame and return the raw results.
        """
        try:
            results = self.model.predict(frame, imgsz=(640, 480), conf=self.confidence_threshold, verbose=False)
            return results
        except Exception as e:
            print("[ERROR] Model inference failed:", e)
            return []

    def parse_results(self, results, frame_shape):
        """
        Parse ultralytics results into a list of detections:
        [{'bbox': [x1,y1,x2,y2], 'conf': 0.92, 'class': 2}, ...]
        Filters to CAR_CLASS_ID only.
        """
        detections = []
        self.latest_confidences = []
        if results is None:
            return detections
        for res in results:
            boxes = res.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls = int(box.cls[0]) if hasattr(box, 'cls') else int(box.cls)
                conf = float(box.conf[0]) if hasattr(box, 'conf') else float(box.conf)
                xyxy = box.xyxy[0].tolist() if hasattr(box, 'xyxy') else box.xyxy.tolist()
                x1, y1, x2, y2 = [int(v) for v in xyxy]
                if cls == CAR_CLASS_ID and conf >= self.confidence_threshold:
                    det = {'bbox': [x1, y1, x2, y2], 'conf': conf, 'class': cls}
                    detections.append(det)
                    self.latest_confidences.append(conf)
        return detections

    def get_latest_confidences(self, detections):
        return [d['conf'] for d in detections]
