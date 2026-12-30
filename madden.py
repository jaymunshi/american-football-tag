"""Prototype: play art like a football video game. Arrows on the grass show where each player runs next.

python madden.py play.mp4 out.mp4 --tracks play.pkl [--stills folder]
Recorded plays only: the arrows are the real paths, known because the whole play was tracked first.
Make the tracks file with graphics.py.
"""
import argparse
import pickle
import subprocess
import time
from pathlib import Path as File

import cv2
import imageio_ffmpeg
import numpy as np

import fixup
from graphics import FADE_PICTURES, in_front, visible
from tagger import HEIGHT, WIDTH, open_video, read

COLORS = [(255, 190, 30), (20, 150, 255)]  # light team blue, dark team orange (BGR)
FLAT = .37            # how flat a circle on the grass looks from the camera
AHEAD_SECONDS = 1.6   # how much of the coming run an arrow shows
FREEZE_SECONDS = 2.5
SHORTEST_RUN = .9     # in player heights; anything shorter gets no arrow


def calm(points, reach=14):
    """Take the wobble out of a route, keeping its two ends."""
    if len(points) < 5:
        return points
    reach = min(reach, len(points) // 2)
    padded = np.concatenate([2 * points[0] - points[reach:0:-1], points, 2 * points[-1] - points[-2:-reach - 2:-1]])
    window = np.hanning(2 * reach + 3)[1:-1]
    window /= window.sum()
    return np.stack([np.convolve(padded[:, c], window, "valid") for c in range(2)], 1)


def even(points, step):
    """The same route with points at equal distances."""
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    at = np.linspace(0, along[-1], max(3, int(along[-1] / step)))
    return np.stack([np.interp(at, along, points[:, c]) for c in range(2)], 1), along[-1]


def arrow(points, height):
    """Outlines of the shaft and head of an arrow lying on the grass, or None for a player who barely moves."""
    ground = calm(points) / [1, FLAT]
    ground, length = even(ground, 4)
    start, head = .34 * height, .34 * height  # leave the ring free, then room for the head
    if length < SHORTEST_RUN * height:
        return None
    step = length / (len(ground) - 1)
    ground = ground[int(start / step):]
    back = max(1, int(head / step))
    if len(ground) < back + 2:
        return None
    shaft, tip = ground[:-back], ground[-1]
    along = np.gradient(shaft, axis=0)
    along /= np.maximum(np.hypot(*along.T), 1e-6)[:, None]
    side = np.stack([-along[:, 1], along[:, 0]], 1)
    width = np.linspace(.045, .08, len(shaft))[:, None] * height
    body = np.concatenate([shaft + side * width, (shaft - side * width)[::-1]])
    aim = tip - shaft[-1]
    aim /= max(np.hypot(*aim), 1e-6)
    across = np.array([-aim[1], aim[0]]) * .2 * height
    point = np.stack([shaft[-1] + across, tip, shaft[-1] - across])
    return [np.int32(np.round(shape * [1, FLAT] * 16)) for shape in (body, point)]


def paint(picture, tracks, k, ahead, shown=1., hide=()):
    """ahead: pictures of coming run to show. shown: the part of each route drawn so far, for the freeze."""
    everyone = visible(tracks, k)  # hidden people still cover the grass behind them
    found = [f for f in everyone if f[0] not in hide]
    from_first = np.linalg.inv(tracks["to_first"][k])
    ink = [np.zeros((HEIGHT, WIDTH), np.uint8) for _ in COLORS]
    edge = np.zeros((HEIGHT, WIDTH), np.uint8)
    for i, team, x, y, height in found:
        if not (-20 < x < WIDTH + 20 and 30 < y < HEIGHT + 20):
            continue
        places = tracks["players"][i][1]
        last = max(places)
        strength = min(1., (last - k + 1) / FADE_PICTURES, 1. if min(places) == 0 else (k - min(places) + 1) / FADE_PICTURES)
        bright = int(235 * strength)
        coming = range(k, min(last, k + max(2, int(ahead * shown))) + 1)
        shapes = None
        if len(coming) > 4:
            world = np.array([[*places[j][:2], 1] for j in coming])
            shapes = arrow((world @ from_first.T)[:, :2], height)
        for shape in shapes or []:
            cv2.polylines(edge, [shape], True, int(150 * strength), max(3, int(.05 * height)), cv2.LINE_AA, 4)
            cv2.fillPoly(ink[team], [shape], bright, cv2.LINE_AA, 4)
        size = int(np.clip(height * .3, 12, 95)), int(np.clip(height * .3 * FLAT, 5, 35))
        center = int(x), int(y - .02 * height)
        thick = max(2, int(height * .04))
        cv2.ellipse(edge, center, size, 0, 0, 360, int(150 * strength), thick + 4, cv2.LINE_AA)
        disc = np.zeros_like(edge)
        cv2.ellipse(disc, center, size, 0, 0, 360, int(90 * strength), -1, cv2.LINE_AA)
        cv2.ellipse(disc, center, size, 0, 0, 360, bright, thick, cv2.LINE_AA)
        np.maximum(ink[team], disc, out=ink[team])
    grass = 1 - in_front(picture, everyone)
    out = picture.astype(np.float32) * (1 - edge / 255 * grass)[..., None]
    for layer, color in zip(ink, COLORS):
        alpha = (layer / 255 * grass)[..., None].astype(np.float32)
        out = out * (1 - alpha) + np.float32(color) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def save(video_path, out, tracks, stills, hide):
    fps = tracks["fps"]
    ahead = int(AHEAD_SECONDS * fps)
    video = open_video(video_path)
    encoder = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-threads", "1",
         "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for k in range(tracks["count"]):
        ok, picture = read(video)
        if not ok:
            break
        if k == 0:
            pictures = int(FREEZE_SECONDS * fps)
            for f in range(pictures):
                shown = min(1., f / (.6 * pictures))
                encoder.stdin.write(paint(picture, tracks, 0, tracks["count"], shown, hide).tobytes())
        settle = max(0., 1 - k / fps) ** 2  # from whole routes in the freeze to the next moments
        done = paint(picture, tracks, k, ahead + settle * (tracks["count"] - ahead), hide=hide)
        encoder.stdin.write(done.tobytes())
        if stills and k % max(1, tracks["count"] // 6) == 0:
            cv2.imwrite(str(File(stills) / f"madden_{k:04d}.jpg"), done)
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit("Saving the video failed")


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("video")
    options.add_argument("out")
    options.add_argument("--tracks", required=True)
    options.add_argument("--fixes", help="file saved by fixup.py")
    options.add_argument("--stills")
    options.add_argument("--hide", type=int, nargs="*", default=[], help="track numbers to leave out, such as referees")
    options = options.parse_args()
    began = time.time()
    tracks = pickle.loads(File(options.tracks).read_bytes())  # only ever our own file
    hide, _ = fixup.apply(tracks, options.fixes) if options.fixes else (set(), set())
    save(options.video, options.out, tracks, options.stills, set(options.hide) | hide)
    print(f"saved {options.out}, {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
