"""Runs detection, tracking and rules on one camera's frames."""
import cv2

from .detector import Detector
from .rules import Event, Rules
from .tracker import Tracker

TAMPER_COVERAGE = 0.6  # share of the frame that must change at once
TAMPER_HOLD = 1.0  # seconds

RED, GREEN, AMBER, WHITE = (60, 60, 230), (90, 200, 90), (0, 170, 255), (255, 255, 255)


class Analyzer:
    def __init__(self, config, fps):
        self.config = config
        self.detector = Detector(config, fps)
        self.tracker = Tracker(config.width)
        self.rules = None
        self.tracks = []
        self._blocked_since = None
        self._alerts = {}  # track id -> latest event type

    def process(self, frame, time):
        """Analyse one frame; return (resized frame, list of new events)."""
        height = round(frame.shape[0] * self.config.width / frame.shape[1])
        frame = cv2.resize(frame, (self.config.width, height), interpolation=cv2.INTER_AREA)
        if self.rules is None:
            self.rules = Rules(self.config, self.config.width, height)

        detections, coverage = self.detector.detect(frame)
        if coverage > TAMPER_COVERAGE:
            return frame, self._scene_changed(time)
        self._blocked_since = None

        self.tracks = self.tracker.update(detections, time)
        events = self.rules.check(self.tracks, time)
        for event in events:
            if event.track_id is not None:
                self._alerts[event.track_id] = event.type
        return frame, events

    def _scene_changed(self, time):
        """A covered, moved or blinded camera changes most of the picture."""
        self.tracks = []
        if self._blocked_since is None:
            self._blocked_since = time
        if time - self._blocked_since < TAMPER_HOLD:
            return []
        self._blocked_since = None
        self.detector.reset()  # learn the new view
        self.tracker.reset()
        return [Event(time, "camera_tampering", "View blocked, moved or suddenly changed")]

    def draw(self, frame, time):
        """Return a copy of the frame with zones, boxes and labels."""
        image = frame.copy()
        for zone in self.rules.zones:
            cv2.polylines(image, [zone.astype("int32")], True, AMBER, 2)
        for track in self.tracks:
            x, y, w, h = track.detection.box
            alert = self._alerts.get(track.id)
            color = RED if alert else GREEN
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            label = f"{track.id} {alert.replace('_', ' ')}" if alert else str(track.id)
            _text(image, label, (x, max(y - 5, 32)), color)
        status = "" if self.detector.ready else "  learning background"
        cv2.rectangle(image, (0, 0), (image.shape[1], 20), (30, 30, 30), -1)
        _text(image, f"{self.config.name}  {time:6.1f}s  objects: {len(self.tracks)}{status}",
              (6, 14), WHITE)
        return image


def _text(image, text, position, color):
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
