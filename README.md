# City Surveillance System

Detects unusual events in city video feeds with Python and OpenCV. It watches
video files, webcams or network streams, and saves an event log, a snapshot of
each event and an annotated video.

![Six detected events in the demo video](docs/events.jpg)

*The demo video is drawn by code. It shows no real people or places.*

## What it detects

| Event | Meaning |
| --- | --- |
| `intrusion` | Something enters a restricted zone you define |
| `speeding` | An object moves unusually fast |
| `loitering` | Something stays in one small area too long |
| `abandoned_object` | A small object is left completely still |
| `crowd` | Too many objects are in view at once |
| `camera_tampering` | The view is covered, moved or suddenly changes |

## Run the demo

Requires Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt

python make_demo.py           # creates demo.mp4
python main.py --show         # press q to stop
```

Each run saves to its own folder in `output/`: `events.csv`, `snapshots/` and
the annotated video.

## Use your own video

```bash
python main.py --source street.mp4 --show
python main.py --source 0 --show                       # webcam
python main.py --source rtsp://CAMERA_ADDRESS/stream   # network camera
```

`--source` uses the first camera's rules from `config.json`, including its
restricted zone, so adjust those for your scene. Don't commit a config that
contains a camera password.

To watch several feeds at once, add more entries under `cameras`:

```json
{
  "name": "Main Gate",
  "source": "gate.mp4",
  "restricted_zones": [[[0.1, 0.5], [0.4, 0.5], [0.4, 0.9], [0.1, 0.9]]],
  "loiter_seconds": 30,
  "abandoned_seconds": 20,
  "max_speed": 0.5,
  "crowd_size": 10
}
```

Zone points run from 0 to 1, starting at the top left. `max_speed` is in frame
widths per second. Set a rule to `null` to turn it off. All settings are in
`surveillance/config.py`.

## How it works

1. **Background model:** the first two seconds teach the system what the empty
   scene looks like. It then adapts slowly to changing light.
2. **Detection:** pixels that differ from the background are grouped into objects.
3. **Tracking:** objects are matched between frames by distance, so each keeps an ID.
4. **Rules:** each track's position, speed and stillness is checked for anomalies.

There is no trained AI model. The rules are explainable and run on an ordinary CPU.

## Results

On the synthetic 74-second demo, all six staged events were reported within the
expected time, with no false alerts. A version with only ordinary pedestrians
and a car raised none. Analysis ran at about 80 frames per second at 640×360 on
the development laptop.

**These numbers are for the synthetic demo only.** Accuracy on real street
footage has not been measured and will be lower.

## Limitations

- Objects are not classified: a person, a car and a dog are all "objects".
- Objects with colours close to the background can be missed. In the demo crowd,
  6 of 8 people are detected when the alert fires.
- People walking close together may be counted as one, which affects `crowd`.
- Shadows, rain, headlights, swaying trees or a moving camera can cause false alerts.
- Speed is measured in the image, so distant objects seem slower.

## Responsible use

The system does not recognise faces or identify people. It does save images, so
follow local privacy law, tell people they are being recorded, limit how long
recordings are kept, and have a person review every alert before acting on it.

## Tests

```bash
python -m unittest
```

## License

[MIT](LICENSE)
