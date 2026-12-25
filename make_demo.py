"""Creates demo.mp4: a synthetic street with staged anomalies at known times.

The clip is drawn by code, so it needs no download and shows no real people.
"""
import math
import sys

import cv2
import numpy as np

WIDTH, HEIGHT, FPS = 640, 360, 20
DURATION = 74
RESTRICTED_ZONE = [[0.78, 0.36], [0.99, 0.36], [0.99, 0.55], [0.78, 0.55]]

# Event type -> (earliest, latest) second at which it should be reported.
EXPECTED = {
    "intrusion": (10, 16),
    "speeding": (18, 22),
    "abandoned_object": (28, 38),
    "loitering": (50, 58),
    "crowd": (60, 68),
    "camera_tampering": (70, 73),
}


def street():
    image = np.full((HEIGHT, WIDTH, 3), (120, 125, 128), np.uint8)
    cv2.rectangle(image, (0, 0), (WIDTH, 110), (150, 140, 128), -1)
    for x in range(20, WIDTH, 90):
        cv2.rectangle(image, (x, 30), (x + 45, 80), (105, 92, 80), -1)
    cv2.rectangle(image, (0, 270), (WIDTH, HEIGHT), (78, 78, 80), -1)
    for x in range(0, WIDTH, 80):
        cv2.rectangle(image, (x, 312), (x + 40, 317), (200, 200, 200), -1)
    cv2.rectangle(image, (505, 105), (630, 135), (90, 105, 85), -1)
    return image


def person(image, x, foot_y, time, color, walking=True):
    """Draw a simple 50-pixel-tall figure standing at (x, foot_y)."""
    swing = math.sin(time * 9) * (7 if walking else 2)
    x, y = int(x), int(foot_y)
    for side in (-1, 1):
        cv2.line(image, (x, y - 22), (int(x + side * swing), y), (45, 40, 40), 5)
    cv2.ellipse(image, (x, y - 31), (8, 14), 0, 0, 360, color, -1)
    cv2.circle(image, (x + int(swing / 4), y - 49), 6, (150, 175, 215), -1)


def render(time, anomalies=True):
    """Draw the scene at `time` seconds."""
    image = street()

    def walk(start, x0, speed, y, color):
        x = x0 + speed * (time - start)
        if time >= start and -20 < x < WIDTH + 20:
            person(image, x, y, time, color)

    # Ordinary pedestrians and one car
    walk(3, -15, 70, 215, (160, 70, 50))
    walk(23, 655, -65, 212, (60, 110, 60))
    walk(39, -15, 75, 250, (50, 60, 150))
    car = 660 - 110 * (time - 13)
    if -80 < car < WIDTH:
        cv2.rectangle(image, (int(car), 285), (int(car) + 75, 312), (170, 60, 40), -1)
        cv2.rectangle(image, (int(car) + 15, 272), (int(car) + 55, 287), (200, 180, 160), -1)

    if anomalies:
        if 9 <= time < 17:  # walks into the restricted zone and out again
            step = time - 9 if time < 13 else 17 - time
            person(image, 420 + step * 38, 175, time, (40, 40, 170))
        walk(18, -15, 300, 235, (30, 130, 190))  # runs
        if 24 <= time < 30:  # drops a bag and leaves
            person(image, 300 - (time - 24) * 55 if time >= 24 else 300, 245, time, (120, 50, 120))
        if 24 <= time < 38:
            cv2.rectangle(image, (318, 228), (340, 245), (25, 25, 60), -1)
        if 40 <= time < 58:  # paces back and forth
            person(image, 180 + 30 * math.sin((time - 40) * 0.9), 180, time, (150, 130, 30))
        if 59 <= time < 68:  # a group gathers
            for i in range(8):
                person(image, 60 + i * 62 + 6 * math.sin(time + i), 200 + 28 * (i % 2),
                       time + i, (40 + 25 * i, 150 - 12 * i, 60 + 15 * i))
        if time >= 70:  # lens covered
            image[:] = (28, 26, 30)
    return image


def frames(anomalies=True, seed=1):
    """Yield (time, noisy frame) like a cheap camera with drifting light."""
    random = np.random.default_rng(seed)
    # A few noise images, shifted at random, are much faster than new noise each time.
    noise = random.normal(0, 5, (6, HEIGHT, WIDTH, 3)).round().astype(np.int16)
    for index in range(DURATION * FPS):
        time = index / FPS
        light = round(6 * math.sin(time / 9))
        grain = np.roll(noise[random.integers(6)], random.integers(WIDTH), axis=1)
        image = render(time, anomalies).astype(np.int16) + grain + light
        yield time, np.clip(image, 0, 255).astype(np.uint8)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "demo.mp4"
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        sys.exit(f"Could not create {path}")
    for _, frame in frames():
        writer.write(frame)
    writer.release()
    print(f"Created {path} ({DURATION} s)")


if __name__ == "__main__":
    main()
