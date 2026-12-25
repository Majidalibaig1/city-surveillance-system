import json
import tempfile
import unittest
from pathlib import Path

from make_demo import EXPECTED, FPS, RESTRICTED_ZONE, frames
from surveillance import Analyzer, CameraConfig, load_cameras
from surveillance.detector import Detection
from surveillance.tracker import Tracker


def run(anomalies, **settings):
    analyzer = Analyzer(CameraConfig(restricted_zones=[RESTRICTED_ZONE], **settings), FPS)
    events = []
    for time, frame in frames(anomalies):
        events += analyzer.process(frame, time)[1]
    return events


class StagedVideoTests(unittest.TestCase):
    def test_each_anomaly_is_reported_once_at_the_right_time(self):
        events = run(anomalies=True)
        self.assertEqual(sorted(e.type for e in events), sorted(EXPECTED))
        for event in events:
            earliest, latest = EXPECTED[event.type]
            with self.subTest(event=event.type):
                self.assertTrue(earliest <= event.time <= latest, event.time)


class NormalVideoTests(unittest.TestCase):
    def test_ordinary_street_raises_no_alerts(self):
        self.assertEqual(run(anomalies=False), [])


class TrackerTests(unittest.TestCase):
    @staticmethod
    def at(x):
        return Detection((x, 100, 20, 50), 800, 0.3)

    def test_objects_keep_their_ids_while_moving(self):
        tracker = Tracker(640)
        for step in range(20):
            tracks = tracker.update([self.at(50 + step * 5), self.at(500 - step * 5)], step / 10)
        self.assertEqual({t.id: t.detection.box[0] for t in tracks}, {1: 145, 2: 405})

    def test_short_gaps_are_bridged_and_long_ones_are_not(self):
        tracker = Tracker(640)
        for step in range(5):
            tracker.update([self.at(100)], step / 10)
        tracker.update([], 0.5)
        self.assertEqual(tracker.update([self.at(100)], 0.8)[0].id, 1)
        tracker.update([], 3.0)
        self.assertEqual(tracker.tracks, [])


class ConfigTests(unittest.TestCase):
    def load(self, cameras):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps({"cameras": cameras}), encoding="utf-8")
            return load_cameras(path)

    def test_valid_config(self):
        cameras = self.load([{"name": "A", "source": "a.mp4"}, {"name": "B", "crowd_size": None}])
        self.assertEqual([c.name for c in cameras], ["A", "B"])

    def test_mistakes_are_rejected(self):
        for cameras in (
            [],
            [{"name": "A"}, {"name": "A"}],
            [{"name": "A", "loiter_secs": 5}],
            [{"name": "A", "restricted_zones": [[[0, 0], [1, 1]]]}],
            [{"name": "A", "restricted_zones": [[[0, 0], [640, 0], [1, 1]]]}],
        ):
            with self.subTest(cameras=cameras), self.assertRaises(ValueError):
                self.load(cameras)


if __name__ == "__main__":
    unittest.main()
