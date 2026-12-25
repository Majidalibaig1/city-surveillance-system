"""Watch one or more video feeds and report anomalies."""
import argparse
import csv
import re
import sys
import threading
import time as clock
from datetime import datetime
from pathlib import Path

import cv2

from surveillance import Analyzer, load_cameras

MAX_READ_FAILURES = 5  # reconnect attempts for a live stream


def open_source(source):
    return cv2.VideoCapture(int(source) if source.isdigit() else source)


class EventLog:
    """Writes events.csv and a snapshot per event; shared by all cameras."""

    def __init__(self, folder):
        self.folder = folder
        (folder / "snapshots").mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._file = open(folder / "events.csv", "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._file)
        self._csv.writerow(["logged_at", "camera", "video_time_s", "type", "message", "snapshot"])
        self.count = 0

    def add(self, camera, event, image):
        with self._lock:
            self.count += 1
            name = f"{self.count:04d}_{file_name(camera)}_{event.type}.jpg"
            cv2.imwrite(str(self.folder / "snapshots" / name), image)
            self._csv.writerow([datetime.now().isoformat(timespec="seconds"), camera,
                                f"{event.time:.1f}", event.type, event.message, name])
            self._file.flush()
            print(f"[{camera}] {event.time:7.1f}s  {event.type:17} {event.message}", flush=True)

    def close(self):
        self._file.close()


def file_name(text):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text)


def watch(config, log, folder, stop, show=False, save_video=True):
    """Process one camera until it ends or `stop` is set. Returns True if it ran."""
    is_file = Path(config.source).is_file()
    capture = open_source(config.source)
    if not capture.isOpened():
        print(f"[{config.name}] cannot open source: {config.source}", file=sys.stderr)
        return False
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 120 else 25.0
    analyzer = Analyzer(config, fps)
    writer, index, failures, started = None, 0, 0, clock.monotonic()

    try:
        while not stop.is_set():
            ok, frame = capture.read()
            if not ok:
                failures += 1
                if is_file or failures > MAX_READ_FAILURES:
                    break
                capture.release()
                stop.wait(2)
                capture = open_source(config.source)
                continue
            failures = 0
            time = index / fps if is_file else clock.monotonic() - started
            index += 1

            small, events = analyzer.process(frame, time)
            image = analyzer.draw(small, time)
            for event in events:
                log.add(config.name, event, image)
            if save_video:
                if writer is None:
                    size = (image.shape[1], image.shape[0])
                    path = str(folder / f"{file_name(config.name)}.mp4")
                    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                writer.write(image)
            if show:
                cv2.imshow(config.name, image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stop.set()
    finally:
        capture.release()
        if writer:
            writer.release()
    if not index:
        print(f"[{config.name}] no frames could be read", file=sys.stderr)
    return index > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json", help="camera settings file")
    parser.add_argument("--source", help="use this video, stream URL or webcam number instead "
                                         "of the sources in the config (first camera only)")
    parser.add_argument("--output", default="output", help="folder for results")
    parser.add_argument("--show", action="store_true", help="show live video (one camera only)")
    parser.add_argument("--no-video", action="store_true", help="do not save annotated video")
    args = parser.parse_args()

    try:
        cameras = load_cameras(args.config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Problem in {args.config}: {error}")
    if args.source:
        cameras = cameras[:1]
        cameras[0].source = args.source
    if args.show and len(cameras) > 1:
        sys.exit("--show works with one camera; use --source or a config with one camera")

    # Each run gets its own folder, so earlier results are never overwritten.
    folder = Path(args.output) / datetime.now().strftime("%Y%m%d_%H%M%S")
    log, stop, results = EventLog(folder), threading.Event(), []

    def run(camera):
        try:
            results.append(watch(camera, log, folder, stop, args.show, not args.no_video))
        except Exception as error:  # one broken feed must not stop the others
            print(f"[{camera.name}] stopped: {error}", file=sys.stderr)
            results.append(False)

    try:
        if len(cameras) == 1:
            run(cameras[0])
        else:
            threads = [threading.Thread(target=run, args=(c,)) for c in cameras]
            for thread in threads:
                thread.start()
            while any(thread.is_alive() for thread in threads):
                clock.sleep(0.2)
    except KeyboardInterrupt:
        print("Stopping...")
        stop.set()
        if len(cameras) > 1:
            for thread in threads:
                thread.join()
    log.close()
    cv2.destroyAllWindows() if args.show else None
    print(f"{log.count} event(s). Results: {folder}")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
