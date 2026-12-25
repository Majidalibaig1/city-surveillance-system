"""Turns tracks into anomaly events."""
from dataclasses import dataclass
from math import dist

import cv2
import numpy as np

CROWD_HOLD = 1.0  # seconds a crowd must last
SPEED_WINDOW = 0.5  # seconds over which speed is measured
REPEAT_AFTER = 30.0  # seconds before a scene-wide alert can repeat


@dataclass
class Event:
    time: float
    type: str
    message: str
    box: tuple | None = None
    track_id: int | None = None


class Rules:
    def __init__(self, config, width, height):
        self.config = config
        self.width = width
        self.zones = [
            np.array([(x * width, y * height) for x, y in zone], np.float32)
            for zone in config.restricted_zones
        ]
        self.frame_area = width * height
        self._reported = set()
        self._crowd_since = None
        self._last_crowd = None

    def check(self, tracks, time):
        events = []
        for track in tracks:
            for kind, message in self._check_track(track, time):
                if (kind, track.id) not in self._reported:
                    self._reported.add((kind, track.id))
                    events.append(Event(time, kind, message, track.detection.box, track.id))
        crowd = self._check_crowd(tracks, time)
        return events + ([crowd] if crowd else [])

    def _check_track(self, track, time):
        config = self.config
        foot = track.detection.foot
        if any(cv2.pointPolygonTest(zone, foot, False) >= 0 for zone in self.zones):
            yield "intrusion", "Object entered a restricted zone"

        if config.max_speed:
            path = track.since(SPEED_WINDOW)
            if path:
                seconds = path[-1][0] - path[0][0]
                speed = dist(path[0][1:], path[-1][1:]) / self.width / max(seconds, 1e-6)
                if speed > config.max_speed:
                    yield "speeding", f"Unusually fast movement ({speed:.2f} widths/s)"

        still_for = time - track.still_since
        small = track.detection.area <= config.abandoned_max_area * self.frame_area
        if config.abandoned_seconds and small and still_for >= config.abandoned_seconds:
            yield "abandoned_object", f"Small object left still for {still_for:.0f} s"

        if config.loiter_seconds and still_for < 2:
            path = track.since(config.loiter_seconds)
            if path:
                points = np.array(path)[:, 1:]
                spread = np.linalg.norm(points - points.mean(axis=0), axis=1).max()
                if spread < config.loiter_radius * self.width:
                    yield "loitering", f"Stayed in one area for {config.loiter_seconds:.0f} s"

    def _check_crowd(self, tracks, time):
        size = self.config.crowd_size
        if not size or len(tracks) < size:
            self._crowd_since = None
            return None
        if self._crowd_since is None:
            self._crowd_since = time
        recent = self._last_crowd is not None and time - self._last_crowd < REPEAT_AFTER
        if time - self._crowd_since < CROWD_HOLD or recent:
            return None
        self._last_crowd = time
        return Event(time, "crowd", f"{len(tracks)} objects in view at once")
