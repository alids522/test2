"""
renderer.py
Rendering utilities: draw bounding boxes, labels, overlays (FPS, timestamp, thresholds),
emergency banners and blinking boxes, privacy mode placeholder, info panel stub.
"""
import time
import cv2
import numpy as np
from datetime import datetime
from config import *

class Renderer:
    def __init__(self):
        self.info_panel = True
        self.privacy_mode = False

    def toggle_info_panel(self):
        self.info_panel = not self.info_panel

    def render(self, frame, detections, fps=0.0, confidence_threshold=0.5, source_name="Unknown",
               emergency_state=None, blink_on=True):
        H, W = frame.shape[:2]
        # Privacy mode: black out background if enabled (stub)
        if self.privacy_mode:
            frame[:] = 0

        # Mask detections outside ROI: ROI not implemented; skip

        # Draw detections
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['conf']
            cls_name = "car"
            color = (0, 255, 0)  # green
            thickness = 2
            if emergency_state and emergency_state.get('active'):
                if det.get('track_id') in emergency_state.get('involved_ids', []):
                    # blinking red
                    if blink_on:
                        color = (0, 0, 255)
                        thickness = 3
                    else:
                        continue  # skip drawing to achieve blinking
            # Draw rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            # Label background
            label = f"{cls_name} {conf:.2f}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - lh - 6), (x1 + lw + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # FPS (top-left)
        cv2.putText(frame, f"FPS: {fps:.1f}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Timestamp top-right
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        (tw, th), _ = cv2.getTextSize(ts, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(frame, ts, (frame.shape[1] - tw - 8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Confidence threshold display under FPS
        cv2.putText(frame, f"Conf: {confidence_threshold:.2f}", (8, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Source name
        cv2.putText(frame, f"Source: {source_name}", (8, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Emergency overlay
        if emergency_state and emergency_state.get('active'):
            overlay = frame.copy()
            banner_h = 40
            alpha = 0.6
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], banner_h), (0, 0, 255), -1)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            alert_text = f"⚠ EMERGENCY: COLLISION DETECTED ⚠  {ts}"
            (tw, th), _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.putText(frame, alert_text, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Optional info panel (stub)
        if self.info_panel:
            panel_w, panel_h = 200, 80
            x0, y0 = frame.shape[1] - panel_w - 10, 40
            cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (50, 50, 50), -1)
            cv2.putText(frame, f"Cars: {len(detections)}", (x0 + 8, y0 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            # Additional stats could go here

        return frame
