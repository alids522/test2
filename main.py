"""
main.py
Entry point for Car Detection application.

Controls (during app):
 - Q or ESC : Quit
 - S        : Toggle source (Webcam <-> Screen)
 - C        : Cycle webcams (when using webcam)
 - P        : Snapshot (saves captures/*.png)
 - R        : Start/Stop recording (saves captures/*.mp4)
 - + / -    : Increase / Decrease confidence threshold
 - E        : Enable/Disable emergency detection
 - M        : Mute / Unmute audio alerts
 - T        : Test emergency (simulates a collision)
 - L        : Toggle per-frame logging (detections/log.csv)
 - I        : Toggle info panel (stub)
 - D        : Enter ROI draw mode (stub)
"""
import os
import sys
import time
import threading
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from config import *
from capture import VideoSourceManager
from detector import Detector
from renderer import Renderer
from emergency import EmergencySystem
from logger import DetectionsLogger

# Ensure output directories exist
os.makedirs("captures", exist_ok=True)
os.makedirs("emergencies", exist_ok=True)
os.makedirs("detections", exist_ok=True)

def main():
    # Initialize components
    source_manager = VideoSourceManager(default_width=DEFAULT_SCREEN_WIDTH,
                                        default_height=DEFAULT_SCREEN_HEIGHT)
    active_source, source_name = source_manager.start_default()

    # Detector: loads yolov8n and filters to car class
    detector = Detector(confidence_threshold=DEFAULT_CONFIDENCE)

    renderer = Renderer()
    emergency = EmergencySystem(frames_buffer_size=BUFFER_FRAMES,
                                cooldown=EMERGENCY_COOLDOWN,
                                save_pre_frames=EMERGENCY_PRE_FRAMES)
    detections_logger = DetectionsLogger()

    # State
    recording = False
    video_writer = None
    last_frame = None
    frame_time = time.time()
    fps = 0.0
    snapshot_index = 0
    running = True
    mute = False
    logging_enabled = False

    # Frame buffer for emergencies
    frames_buffer = deque(maxlen=BUFFER_FRAMES)

    print("[INFO] Starting main loop. Press Q or ESC to quit.")
    while running:
        grab_start = time.time()
        ok, frame = active_source.read()
        if not ok:
            # Attempt to handle errors gracefully
            print("[WARN] Failed to read frame from source. Trying to recover...")
            time.sleep(0.5)
            active_source, source_name = source_manager.try_reopen(active_source)
            continue

        last_frame = frame.copy()
        frames_buffer.append(frame.copy())

        # Detection
        results = detector.predict(frame)
        detections = detector.parse_results(results, frame.shape)

        # Update tracker + emergency
        emergency.update_tracks_and_check(detections, frame.copy())

        # Rendering (boxes, FPS, timestamp, overlays)
        fps = 1.0 / max(1e-6, time.time() - frame_time)
        frame_time = time.time()

        annotated = renderer.render(frame.copy(),
                                    detections,
                                    fps=fps,
                                    confidence_threshold=detector.confidence_threshold,
                                    source_name=source_name,
                                    emergency_state=emergency.get_state(),
                                    blink_on=emergency.blink_state)

        # Recording
        if recording:
            if video_writer is None:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                fname = datetime.now().strftime("captures/recording_%Y%m%d_%H%M%S.mp4")
                h, w = annotated.shape[:2]
                video_writer = cv2.VideoWriter(fname, fourcc, RECORD_FPS, (w, h))
                print(f"[INFO] Recording started: {fname}")
            video_writer.write(annotated)

        # Display
        cv2.imshow(WINDOW_NAME_PREFIX + (" - " + source_name), annotated)

        # Key handler
        key = cv2.waitKey(1) & 0xFF
        if key != 255:
            ch = chr(key) if 0 <= key < 256 else ''
            ch_lower = ch.lower() if ch else ''
            if key in (ord('q'), 27):  # q or ESC
                running = False
                break
            elif ch_lower == 's':
                # Toggle source
                active_source, source_name = source_manager.toggle(active_source)
                cv2.destroyAllWindows()
                print(f"[INFO] Switched source -> {source_name}")
            elif ch_lower == 'c':
                # Cycle webcams (if applicable)
                if hasattr(active_source, 'cycle_camera'):
                    active_source.cycle_camera()
                    print("[INFO] Cycled webcam index.")
            elif ch_lower == 'p':
                # Snapshot
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                fname = f"captures/snapshot_{ts}.png"
                cv2.imwrite(fname, annotated)
                print(f"[INFO] Snapshot saved: {fname}")
            elif ch_lower == 'r':
                # Toggle recording
                recording = not recording
                if not recording and video_writer is not None:
                    video_writer.release()
                    video_writer = None
                    print("[INFO] Recording stopped and saved.")
            elif ch in (ord('+'), ord('=')):
                detector.set_confidence(min(0.99, detector.confidence_threshold + 0.05))
                print(f"[INFO] Confidence threshold: {detector.confidence_threshold:.2f}")
            elif ch in (ord('-'), ord('_')):
                detector.set_confidence(max(0.05, detector.confidence_threshold - 0.05))
                print(f"[INFO] Confidence threshold: {detector.confidence_threshold:.2f}")
            elif ch_lower == 'e':
                emergency.toggle_enabled()
                print(f"[INFO] Emergency detection enabled: {emergency.enabled}")
            elif ch_lower == 'm':
                mute = not mute
                emergency.set_mute(mute)
                print(f"[INFO] Mute is now: {mute}")
            elif ch_lower == 't':
                emergency.test_trigger(frames_buffer, annotated)
                print("[INFO] Test emergency triggered.")
            elif ch_lower == 'l':
                logging_enabled = not logging_enabled
                detections_logger.enabled = logging_enabled
                print(f"[INFO] Frame logging enabled: {logging_enabled}")
            elif ch_lower == 'i':
                # Toggle info panel (stub)
                renderer.toggle_info_panel()
            elif ch_lower == 'd':
                # Enter ROI draw mode (stub)
                print("[INFO] ROI drawing mode is not implemented in this build.")
            else:
                pass

        # Frame-by-frame logging
        if detections_logger.enabled:
            detections_logger.log_frame(len(detections),
                                        np.mean([d['conf'] for d in detections]) if detections else 0.0,
                                        source_name)

        # Handle emergency actions (blinking toggles, cooldowns, audio)
        emergency.step(frames_buffer, detector.get_latest_confidences(detections))

    # Cleanup
    if video_writer is not None:
        video_writer.release()
    source_manager.stop_all()
    cv2.destroyAllWindows()
    print("[INFO] Exiting. Goodbye.")

if __name__ == "__main__":
    main()
