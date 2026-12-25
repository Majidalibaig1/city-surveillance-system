"""Camera settings. Every value can be overridden per camera in config.json."""
import json
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass
class CameraConfig:
    name: str = "camera"
    source: str = "0"  # video file, stream URL or webcam number

    # Detection
    width: int = 640  # frames are resized to this width before analysis
    warmup_seconds: float = 2.0  # used to learn the empty background
    threshold: int = 28  # brightness/colour change that counts as foreground
    min_area: float = 0.0015  # smallest object, as a share of the frame

    # Rules. Distances are shares of the frame width; null turns a rule off.
    restricted_zones: list = field(default_factory=list)  # polygons, points 0-1
    loiter_seconds: float | None = 12.0
    loiter_radius: float = 0.12
    abandoned_seconds: float | None = 6.0
    abandoned_max_area: float = 0.01  # ignores parked cars
    max_speed: float | None = 0.35  # frame widths per second
    crowd_size: int | None = 6

    def __post_init__(self):
        if not isinstance(self.width, int) or self.width < 160:
            raise ValueError("width must be a whole number of at least 160")
        for zone in self.restricted_zones:
            valid = len(zone) >= 3 and all(
                len(p) == 2 and all(0 <= v <= 1 for v in p) for p in zone
            )
            if not valid:
                raise ValueError("each restricted zone needs 3+ points with values from 0 to 1")


def load_cameras(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    known = {f.name for f in fields(CameraConfig)}
    cameras = []
    for entry in data["cameras"]:
        unknown = set(entry) - known
        if unknown:
            raise ValueError(f"unknown setting(s): {', '.join(sorted(unknown))}")
        cameras.append(CameraConfig(**entry))
    names = [c.name for c in cameras]
    if not cameras or len(set(names)) != len(names):
        raise ValueError("config needs at least one camera, each with a different name")
    return cameras
