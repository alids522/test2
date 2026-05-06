"""
emergency.py
Lightweight tracking and collision detection plus alerting system.

Collision detection logic:
- Track bounding boxes across frames using simple IoU matching
- A collision occurs when two cars:
  - previously had IoU < 0.2 for at least N consecutive frames (N=3)
  - then have IoU >= 0.5 for at least M consecutive frames (M=2)

On trigger:
- Visual overlay, blinking red boxes
- Play alert.wav if available; else generate beep
- Desktop notification (plyer)
- Save last N pre-frames + current into emergencies/ with UTC timestamps
- Log into emergencies/log.csv
"""
import os
import time
import csv
from collections import deque, defaultdict
from datetime import datetime, timezone

import numpy as np
import cv2

import pygame
from plyer import notification

from config import *

ALERT_WAV = "alert.wav"

def iou(boxA, boxB):
    # boxes in [x1,y1,x2,y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    if interArea == 0:
        return 0.0
    boxAArea = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    boxBArea = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    return interArea / float(boxAArea + boxBArea - interArea)

class EmergencySystem:
    def __init__(self, frames_buffer_size=BUFFER_FRAMES, cooldown=EMERGENCY_COOLDOWN, save_pre_frames=EMERGENCY_PRE_FRAMES):
        self.enabled = True
        self.muted = False
        self.tracks = {}  # id -> {'bbox':[], 'last_seen':ts, 'history':deque, 'conf_history':deque}
        self.next_id = 1
        self.pair_iou_hist = defaultdict(lambda: deque(maxlen=20))  # (id1,id2) -> deque of ious
        self.active = False
        self.active_since = 0.0
        self.active_until = 0.0
        self.involved_ids = []
        self.cooldown = cooldown
        self.last_trigger_ts = 0.0
        self.frames_buffer_size = frames_buffer_size
        self.save_pre_frames = save_pre_frames
        self.frames_saved = 0
        self.blink_state = True
        self._last_blink = time.time()
        self.blink_interval = EMERGENCY_BLINK_INTERVAL
        # prepare audio
        try:
            pygame.mixer.init()
            if os.path.exists(ALERT_WAV):
                self.alert_sound = pygame.mixer.Sound(ALERT_WAV)
            else:
                self.alert_sound = None
        except Exception:
            self.alert_sound = None

    def set_mute(self, val):
        self.muted = val

    def toggle_enabled(self):
        self.enabled = not self.enabled

    def get_state(self):
        return {'active': self.active, 'involved_ids': list(self.involved_ids)}

    def update_tracks_and_check(self, detections, frame_snapshot):
        """
        Update track assignments using simple IoU matching and check for collisions.
        Detections: list of {'bbox': [...], 'conf': float}
        """
        if not self.enabled:
            return

        now = time.time()
        assigned = set()
        det_ids = []

        # Build current detections
        det_bboxes = [d['bbox'] for d in detections]
        det_confs = [d.get('conf', 0.0) for d in detections]

        # Match detections to existing tracks by IoU
        # For each detection, find track with max IoU > 0.3
        matches = {}
        used_tracks = set()
        for i, db in enumerate(det_bboxes):
            best_tid = None
            best_iou = 0.0
            for tid, t in self.tracks.items():
                tbox = t['bbox']
                val = iou(db, tbox)
                if val > best_iou:
                    best_iou = val
                    best_tid = tid
            if best_iou > 0.3 and best_tid is not None and best_tid not in used_tracks:
                # assign
                matches[i] = best_tid
                used_tracks.add(best_tid)

        # Update matched tracks
        for i, db in enumerate(det_bboxes):
            if i in matches:
                tid = matches[i]
                t = self.tracks[tid]
                t['bbox'] = db
                t['last_seen'] = now
                t['history'].append(db)
                t['conf_history'].append(det_confs[i] if i < len(det_confs) else 0.0)
            else:
                # create new track
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    'bbox': db,
                    'last_seen': now,
                    'history': deque([db], maxlen=30),
                    'conf_history': deque([det_confs[i] if i < len(det_confs) else 0.0], maxlen=30),
                }
            det_ids.append((tid, db))

        # Remove stale tracks
        stale = []
        for tid, t in list(self.tracks.items()):
            if now - t['last_seen'] > 2.0:  # not seen for 2 seconds
                stale.append(tid)
        for tid in stale:
            del self.tracks[tid]
            # Clean pair history entries
            keys = [k for k in self.pair_iou_hist.keys() if tid in k]
            for k in keys:
                del self.pair_iou_hist[k]

        # Update pair IoU history
        tids = list(self.tracks.keys())
        for i in range(len(tids)):
            for j in range(i + 1, len(tids)):
                a = tids[i]
                b = tids[j]
                boxA = self.tracks[a]['bbox']
                boxB = self.tracks[b]['bbox']
                val = iou(boxA, boxB)
                pair = tuple(sorted((a, b)))
                self.pair_iou_hist[pair].append((time.time(), val))

        # Check collision patterns
        self._detect_collisions()

    def _detect_collisions(self):
        if self.active:
            return  # already active; cooldown enforced elsewhere

        now = time.time()
        if now - self.last_trigger_ts < self.cooldown:
            return

        N = 3
        M = 2
        for pair, hist in self.pair_iou_hist.items():
            # hist: deque of tuples (ts, iou)
            ious = [v for (_, v) in hist]
            if len(ious) < N + M:
                continue
            # Check last M are >= 0.5
            if all(iv >= 0.5 for iv in ious[-M:]) and all(iv < 0.2 for iv in ious[-(N + M):-M]):
                # collision detected
                self.trigger(pair, confidence=(sum(ious[-M:]) / M))
                break
        # Additional check: aspect ratio change
        for tid, t in list(self.tracks.items()):
            hs = list(t['history'])
            if len(hs) >= 4:
                # compute aspect ratios
                ars = []
                for box in hs[-4:]:
                    w = max(1, box[2] - box[0])
                    h = max(1, box[3] - box[1])
                    ars.append(w / h)
                if max(ars) / min(ars) >= 2.0:
                    # flag lower-confidence emergency
                    self.trigger((tid,), confidence=0.5, reason="aspect_ratio")
                    break

    def trigger(self, pair_or_single, confidence=1.0, reason="collision"):
        now = time.time()
        # Respect cooldown
        if now - self.last_trigger_ts < self.cooldown:
            return
        self.last_trigger_ts = now
        self.active = True
        self.active_since = now
        self.active_until = now + EMERGENCY_OVERLAY_DURATION
        if isinstance(pair_or_single, tuple):
            self.involved_ids = list(pair_or_single)
        else:
            self.involved_ids = [pair_or_single]
        # Audio
        if not self.muted:
            try:
                if self.alert_sound:
                    self.alert_sound.play()
                else:
                    print('\a')  # system bell
            except Exception:
                print("[WARN] Unable to play alert sound.")
        # Desktop notification
        try:
            ts = datetime.now().strftime("%H:%M:%S")
            notification.notify(title="Car Detection: Collision detected",
                                message=f"Collision detected at {ts}",
                                timeout=5)
        except Exception:
            pass
        # Logging
        try:
            self._log_event(confidence, reason)
        except Exception as e:
            print("[WARN] Logging emergency failed:", e)

    def _log_event(self, confidence, reason):
        os.makedirs(EMERGENCIES_DIR, exist_ok=True)
        csv_path = os.path.join(EMERGENCIES_DIR, "log.csv")
        header = ["utc_timestamp", "event_type", "confidence", "involved_ids"]
        exists = os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not exists:
                writer.writerow(header)
            ts = datetime.now(timezone.utc).isoformat()
            writer.writerow([ts, reason, f"{confidence:.3f}", "|".join(map(str, self.involved_ids))])

    def step(self, frames_buffer, latest_confidences):
        """
        Called periodically from main loop. Handles overlay timing, blinking, auto-saving frames when active.
        """
        # Blink state toggle
        if time.time() - self._last_blink >= self.blink_interval:
            self.blink_state = not self.blink_state
            self._last_blink = time.time()

        # If active and newly just triggered, save last frames
        if self.active:
            # Save pre-frames and current frame once
            if self.frames_saved == 0:
                # Save last SAVE_PRE_FRAMES frames from frames_buffer
                os.makedirs(EMERGENCIES_DIR, exist_ok=True)
                to_save = list(frames_buffer)[-self.save_pre_frames:]
                for i, f in enumerate(to_save):
                    fname = os.path.join(EMERGENCIES_DIR, f"emergency_pre_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{i}.png")
                    cv2.imwrite(fname, f)
                # If possible, save the most recent frame again as current
                if frames_buffer:
                    fname = os.path.join(EMERGENCIES_DIR, f"emergency_now_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.png")
                    cv2.imwrite(fname, frames_buffer[-1])
                self.frames_saved = 1
            # End active after duration
            if time.time() >= self.active_until:
                self.active = False
                self.involved_ids = []
                self.frames_saved = 0

    def test_trigger(self, frames_buffer, annotated_frame):
        """
        Simulate an emergency: create two synthetic overlapping boxes and trigger.
        Also save frames similar to real trigger.
        """
        # insert fake tracks to tracks dict to simulate ids
        tid1 = self.next_id; self.next_id += 1
        tid2 = self.next_id; self.next_id += 1
        H, W = annotated_frame.shape[:2]
        box1 = [int(W * 0.3), int(H * 0.4), int(W * 0.5), int(H * 0.6)]
        box2 = [int(W * 0.45), int(H * 0.45), int(W * 0.65), int(H * 0.65)]
        self.tracks[tid1] = {'bbox': box1, 'last_seen': time.time(), 'history': deque([box1], maxlen=30), 'conf_history': deque([0.9], maxlen=30)}
        self.tracks[tid2] = {'bbox': box2, 'last_seen': time.time(), 'history': deque([box2], maxlen=30), 'conf_history': deque([0.88], maxlen=30)}
        # update pair history to have pattern consistent with collision
        pair = tuple(sorted((tid1, tid2)))
        self.pair_iou_hist[pair].extend([ (time.time()-5, 0.0), (time.time()-4, 0.0), (time.time()-3, 0.0),
                                          (time.time()-2, 0.6), (time.time()-1, 0.7) ])
        self.trigger(pair, confidence=0.9, reason="test")
