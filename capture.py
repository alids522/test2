"""
capture.py
Handles webcam and screen capture. Provides an abstraction VideoSource with a read() method.
Supports cycling webcams and switching to screen capture mid-session.
"""
import platform
import threading
import time
import cv2
import numpy as np
import mss

from config import *

class WebcamSource:
    def __init__(self, cam_index=0, width=None, height=None):
        self.cam_index = cam_index
        self.cap = None
        self.width = width
        self.height = height
        self.open()

    def open(self):
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = cv2.VideoCapture(self.cam_index, cv2.CAP_DSHOW if platform.system() == "Windows" else 0)
        if not self.cap.isOpened():
            raise RuntimeError(f"Webcam index {self.cam_index} not available.")
        if self.width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    def read(self):
        if self.cap is None:
            return False, None
        ok, frame = self.cap.read()
        if not ok:
            return False, None
        return True, frame

    def cycle_camera(self):
        self.cam_index += 1
        # Try a few indices
        for i in range(5):
            try:
                self.open()
                return
            except RuntimeError:
                self.cam_index += 1
        # Reset
        self.cam_index = 0
        self.open()

    def stop(self):
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass

class ScreenSource:
    def __init__(self, width=DEFAULT_SCREEN_WIDTH, height=DEFAULT_SCREEN_HEIGHT, region=None):
        self.width = width
        self.height = height
        self.sct = mss.mss()
        self.region = region  # dict(left, top, width, height) or None -> full primary
        self._validate_region()

    def _validate_region(self):
        monitor = self.sct.monitors[1]
        if self.region is None:
            self.region = {
                "left": monitor["left"],
                "top": monitor["top"],
                "width": min(self.width, monitor["width"]),
                "height": min(self.height, monitor["height"])
            }

    def read(self):
        try:
            img = np.array(self.sct.grab(self.region))
            # mss returns BGRA
            frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height))
            return True, frame
        except PermissionError as e:
            print("[ERROR] Screen capture permission error:", e)
            return False, None
        except Exception as e:
            print("[ERROR] Screen capture failed:", e)
            return False, None

    def stop(self):
        try:
            self.sct.close()
        except Exception:
            pass

class VideoSourceManager:
    def __init__(self, default_width=DEFAULT_SCREEN_WIDTH, default_height=DEFAULT_SCREEN_HEIGHT):
        self.default_width = default_width
        self.default_height = default_height
        self.current_mode = "webcam"  # or "screen"
        self.webcam_src = None
        self.screen_src = None

    def start_default(self):
        # Try webcam first, fallback to screen
        try:
            self.webcam_src = WebcamSource(cam_index=0, width=self.default_width, height=self.default_height)
            self.current_mode = "webcam"
            return self.webcam_src, "Webcam"
        except Exception as e:
            print("[WARN] Webcam not available or access denied:", e)
            print("[INFO] Falling back to screen capture.")
            try:
                self.screen_src = ScreenSource(width=self.default_width, height=self.default_height)
                self.current_mode = "screen"
                return self.screen_src, "Screen Share"
            except Exception as e2:
                raise RuntimeError("No valid video source available.") from e2

    def toggle(self, active_source):
        # Switch between webcam and screen
        if self.current_mode == "webcam":
            # switch to screen
            if self.screen_src is None:
                self.screen_src = ScreenSource(width=self.default_width, height=self.default_height)
            self.current_mode = "screen"
            return self.screen_src, "Screen Share"
        else:
            # switch to webcam
            if self.webcam_src is None:
                try:
                    self.webcam_src = WebcamSource(cam_index=0, width=self.default_width, height=self.default_height)
                except Exception as e:
                    print("[ERROR] Cannot switch to webcam:", e)
                    return active_source, "Screen Share"
            self.current_mode = "webcam"
            return self.webcam_src, "Webcam"

    def try_reopen(self, active_source):
        # Try to reopen same type
        try:
            if self.current_mode == "webcam":
                if self.webcam_src is None:
                    self.webcam_src = WebcamSource(cam_index=0, width=self.default_width, height=self.default_height)
                else:
                    self.webcam_src.open()
                return self.webcam_src, "Webcam"
            else:
                if self.screen_src is None:
                    self.screen_src = ScreenSource(width=self.default_width, height=self.default_height)
                return self.screen_src, "Screen Share"
        except Exception as e:
            print("[ERROR] Reopen failed:", e)
            return active_source, self.current_mode.capitalize()

    def stop_all(self):
        if self.webcam_src:
            self.webcam_src.stop()
        if self.screen_src:
            self.screen_src.stop()
