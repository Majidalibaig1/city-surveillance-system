"""Links detections between frames so each object keeps one ID."""
from collections import deque
from math import dist

HISTORY_SECONDS = 60
CONFIRM_SECONDS = 0.3  # ignores flicker


class Track:
    def __init__(self, track_id, detection, time):
        self.id = track_id
        self.first_seen = time
        self.still_since = time
        self.history = deque()  # (time, x, y)
        self.update(detection, time)

    def update(self, detection, time):
        self.detection = detection
        self.last_seen = time
        self.history.append((time, *detection.center))
        while time - self.history[0][0] > HISTORY_SECONDS:
            self.history.popleft()
        if detection.motion > 0.02:
            self.still_since = time

    @property
    def center(self):
        return self.history[-1][1:]

    def predicted(self, time):
        """Expected position if the object keeps its recent speed."""
        if len(self.history) < 2:
            return self.center
        t0, x0, y0 = self.history[-min(5, len(self.history))]
        t1, x1, y1 = self.history[-1]
        ahead = min(time - t1, 0.5) / max(t1 - t0, 1e-6)
        return x1 + (x1 - x0) * ahead, y1 + (y1 - y0) * ahead

    def since(self, seconds):
        """Positions from the last `seconds`, or None if not tracked that long."""
        start = self.last_seen - seconds
        if self.history[0][0] > start + 1e-6:
            return None
        return [point for point in self.history if point[0] >= start - 1e-6]


class Tracker:
    def __init__(self, width, max_gap=0.8):
        self.max_distance = width * 0.09
        self.max_gap = max_gap
        self.reset()

    def reset(self):
        self.tracks = []
        self._next_id = getattr(self, "_next_id", 1)

    def update(self, detections, time):
        """Match nearest pairs first; return the confirmed, visible tracks."""
        pairs = sorted(
            (dist(track.predicted(time), found.center), t, d)
            for t, track in enumerate(self.tracks)
            for d, found in enumerate(detections)
        )
        used_tracks, used_detections = set(), set()
        for distance, t, d in pairs:
            if distance > self.max_distance:
                break
            if t in used_tracks or d in used_detections:
                continue
            self.tracks[t].update(detections[d], time)
            used_tracks.add(t)
            used_detections.add(d)

        for d, found in enumerate(detections):
            if d not in used_detections:
                self.tracks.append(Track(self._next_id, found, time))
                self._next_id += 1
        self.tracks = [t for t in self.tracks if time - t.last_seen <= self.max_gap]
        return [
            t for t in self.tracks
            if t.last_seen == time and time - t.first_seen >= CONFIRM_SECONDS
        ]
