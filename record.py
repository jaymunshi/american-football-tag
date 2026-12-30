"""Tag a recorded play and save it as a video. Looks at every picture, then draws with the whole play known."""
import argparse
import subprocess
import time

import cv2
import imageio_ffmpeg
import numpy as np

from tagger import HEIGHT, WIDTH, Tagger, draw, open_video, pick_detector, read, two_shirts

SHORTEST_PATH = 6  # pictures; anything seen for less time is noise
SMALL_EVERY = 3    # with --small, look at every third picture


def smooth(places):
    """Fill the gaps in one player's path and calm the jitter."""
    seen = np.array(sorted(places))
    values = np.array([places[k] for k in seen])
    every = np.arange(seen[0], seen[-1] + 1)
    weights = np.array([1, 2, 3, 2, 1]) / 9
    columns = [np.interp(every, seen, values[:, c]) for c in range(3)]
    columns = [np.convolve(np.pad(c, 2, mode="edge"), weights, "valid") for c in columns]
    return dict(zip(every.tolist(), np.stack(columns, 1)))


def teams(path, shirts):
    """The team at each picture, from shirts seen shortly before and after: in a crowd a path can jump to another player."""
    seen = np.array(sorted(path.shirts))
    colors = np.array([path.shirts[k][:shirts.shape[1]] for k in seen])
    distance = np.linalg.norm(colors[:, None] - shirts, axis=2)
    dark = np.where(distance[:, 1] < distance[:, 0], 1., -1.)
    return {k: int((dark * np.exp(-((seen - k) / 8) ** 2)).sum() > 0) for k in range(seen[0], seen[-1] + 1)}


def tag(video_path, start=0, end=None, small=False, detector=None):
    """Returns {picture number: rings} and the pictures per second."""
    video = open_video(video_path)
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    video.set(cv2.CAP_PROP_POS_FRAMES, start)
    every = SMALL_EVERY if small else 1
    tagger = Tagger(max_missed=12 // every, small=small, **(detector or pick_detector()))
    paths = {}
    number = start
    while end is None or number < end:
        ok, picture = read(video)
        if not ok:
            break
        tagger.camera(number, picture)
        if (number - start) % every == 0:
            tagger.look(number, picture)
        paths.update((id(p), p) for p in tagger.paths)
        number += 1
    colors = [c for p in paths.values() for c in p.shirts.values()]
    if len(colors) < 2:
        raise SystemExit("No players found on a field")
    shirts = two_shirts([c[:3] for c in colors], tries=8)
    players = [(teams(p, shirts), smooth(p.places)) for p in paths.values() if len(p.places) * every >= SHORTEST_PATH]
    players.sort(key=lambda p: -len(p[1]))  # the longest path wins when two land on one player
    result = {}
    for k in range(start, number):
        from_first = np.linalg.inv(tagger.to_first[k])
        rings = result[k] = []
        for team, places in players:
            if k in places:
                x, y = (from_first @ [*places[k][:2], 1])[:2]
                height = float(places[k][2])
                if all(np.hypot(x - r[1], y - r[2]) > .12 * height for r in rings):
                    rings.append((team[k], float(x), float(y), height))
    return result, fps


def save(video_path, out, result, fps):
    video = open_video(video_path)
    video.set(cv2.CAP_PROP_POS_FRAMES, min(result))
    encoder = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-threads", "1",
         "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for k in sorted(result):
        ok, picture = read(video)
        if not ok:
            break
        encoder.stdin.write(draw(picture, result[k]).tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit("Saving the video failed")


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("video")
    options.add_argument("out", help="the tagged video, such as tagged.mp4")
    options.add_argument("--start", type=int, default=0, help="first picture")
    options.add_argument("--end", type=int, help="stop before this picture")
    options.add_argument("--model", help="detector file; if left out, the big one with a GPU and the small one without")
    options.add_argument("--device", help="0 for the first GPU, or cpu; if left out, a GPU is used when there is one")
    options.add_argument("--small", action="store_true", help="players are small in the picture: looks closer, takes longer")
    options = options.parse_args()
    began = time.time()
    result, fps = tag(options.video, options.start, options.end, options.small, pick_detector(options.model, options.device))
    save(options.video, options.out, result, fps)
    print(f"{len(result)} pictures in {time.time() - began:.0f} s, saved {options.out}")


if __name__ == "__main__":
    main()
