"""Finds foreground objects by comparing each frame with a learned background."""
from dataclasses import dataclass

import cv2
import numpy as np

ADAPT_SECONDS = 20  # how quickly empty areas follow lighting changes
ABSORB_SECONDS = 180  # how quickly something left in place becomes background


@dataclass
class Detection:
    box: tuple  # x, y, width, height
    area: float
    motion: float  # share of the box that changed since the previous frame

    @property
    def center(self):
        x, y, w, h = self.box
        return x + w / 2, y + h / 2

    @property
    def foot(self):
        x, y, w, h = self.box
        return x + w / 2, y + h


def changed(first, second, threshold):
    """Mask of pixels where any colour channel differs by more than `threshold`."""
    blue, green, red = cv2.split(cv2.absdiff(first, second))
    largest = cv2.max(cv2.max(blue, green), red)
    return cv2.threshold(largest, threshold, 255, cv2.THRESH_BINARY)[1]


class Detector:
    def __init__(self, config, fps):
        self.config = config
        self.fps = fps
        self.reset()

    def reset(self):
        self.background = None
        self.previous = None
        self._samples = []
        self._seen = 0

    @property
    def ready(self):
        return self.background is not None

    def _learn(self, frame):
        """The median of the warm-up frames removes anything passing through."""
        needed = max(3, round(self.config.warmup_seconds * self.fps))
        step = max(1, needed // 25)
        if self._seen % step == 0:
            self._samples.append(frame)
        self._seen += 1
        if self._seen >= needed:
            self.background = np.median(self._samples, axis=0).astype(np.float32)
            self._samples = []

    def detect(self, frame):
        """Return (detections, share of the frame that is foreground)."""
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        if not self.ready:
            self._learn(blurred)
            self.previous = blurred
            return [], 0.0

        threshold = self.config.threshold
        mask = changed(blurred, cv2.convertScaleAbs(self.background), threshold)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 5), np.uint8))
        moving = changed(blurred, self.previous, threshold)
        self.previous = blurred

        coverage = cv2.countNonZero(mask) / mask.size
        cv2.accumulateWeighted(blurred, self.background, 1 / (ADAPT_SECONDS * self.fps),
                               mask=cv2.bitwise_not(mask))
        cv2.accumulateWeighted(blurred, self.background, 1 / (ABSORB_SECONDS * self.fps),
                               mask=mask)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.config.min_area * mask.size:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            motion = cv2.countNonZero(moving[y:y + h, x:x + w]) / (w * h)
            detections.append(Detection((x, y, w, h), area, motion))
        return detections, coverage
