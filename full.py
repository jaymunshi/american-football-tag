"""Prototype: the whole look in one video. Arrows, scrimmage and first-down lines, only for people inside the sidelines.

python full.py play.mp4 out.mp4 --points play.json --tracks play.pkl --scrimmage 36 --first 41.5 [--hide 3 9] [--stills folder]
"""
import argparse
import json
import pickle
import subprocess
import time
from pathlib import Path as File

import cv2
import imageio_ffmpeg
import numpy as np

import effects
import firstdown
import fixup
import madden
from graphics import visible
from tagger import HEIGHT, WIDTH, open_video, read

FASTEST = 12.  # yards a second; nobody on the field runs faster, so more than this means two players were mixed up


def on_field(h, x, y):
    """Where a point in the picture is on the field: yards along, yards across."""
    p = np.linalg.inv(h) @ [x, y, 1]
    return (p[0] / p[2] + 1) * 50, (p[1] / p[2] + 1) * firstdown.ACROSS / 2


def off_the_field(tracks, maps):
    """Tracks to leave out: people beyond the sidelines, and paths that move faster than a person can."""
    walks = {}
    for k, h in maps.items():
        if h is None or k not in tracks["to_first"]:
            continue
        for i, _, x, y, _ in visible(tracks, k):
            walks.setdefault(i, {})[k] = on_field(h, x, y)
    outside, mixed = set(), set()
    for i, walk in walks.items():
        across = np.array([p[1] for p in walk.values()])
        if ((across > .5) & (across < firstdown.ACROSS - .5)).mean() < .7:
            outside.add(i)
            continue
        gap = max(5, int(tracks["fps"] / 3))
        speeds = [np.hypot(*np.subtract(walk[k + gap], walk[k])) * tracks["fps"] / gap for k in walk if k + gap in walk]
        if speeds and np.percentile(speeds, 90) > FASTEST:
            mixed.add(i)
    return outside, mixed


def keep_part(tracks, parts):
    """Use only the good part of a track that jumps to someone else, such as 17:0-100."""
    for part in parts:
        i, span = part.split(":")
        first, last = map(int, span.split("-"))
        team, places = tracks["players"][int(i)]
        kept = {k: p for k, p in places.items() if first <= k <= last}
        if not kept:
            raise SystemExit(f"--keep {part}: track {i} has no pictures there, only {min(places)}-{max(places)}")
        tracks["players"][int(i)] = team, kept


def at_rate(tracks, fps):
    """The same tracks at a higher picture rate: places in between are filled in. Track numbers stay the same."""
    times = round(fps / tracks["fps"])
    if times < 2:
        return tracks
    between = lambda a, b, part: np.asarray(a, float) * (1 - part) + np.asarray(b, float) * part
    fill = lambda values, near: {k * times + i: near(values[k], values[k + 1], i / times) if i else values[k]
                                 for k in values for i in range(times if k + 1 in values else 1)}
    players = [(fill(team, lambda a, b, part: a if part < .5 else b), fill(places, between)) for team, places in tracks["players"]]
    return {**tracks, "players": players, "to_first": fill(dict(tracks["to_first"]), between),
            "count": (tracks["count"] - 1) * times + 1, "fps": tracks["fps"] * times}


def frame(picture, k, tracks, maps, wanted, hide, body, ahead, shown=1.):
    done = madden.paint(picture, tracks, k, ahead, shown, hide)
    if maps.get(k) is not None:  # the lines go on last but only on grass, so they pass under the arrows
        done = firstdown.paint(done, maps[k], wanted, visible(tracks, k), body)
    return np.clip(done * (1 - body[..., None]) + picture * body[..., None], 0, 255).astype(np.uint8)


def save(video_path, out, tracks, maps, wanted, hide, outlines, stills, play=None):
    finish = lambda done, k, hold=None: effects.add(done, picture, play, maps, k, body, hold) if play else done
    fps, count = tracks["fps"], tracks["count"]
    ahead, video = int(madden.AHEAD_SECONDS * fps), open_video(video_path)
    encoder = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-threads", "1",
         "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for k in range(count):
        ok, picture = read(video)
        if not ok:
            break
        body = outlines(picture)
        if play:
            body = play.in_front(body, k)
        if k == 0:
            hold = int(madden.FREEZE_SECONDS * fps)
            for f in range(hold):
                encoder.stdin.write(finish(frame(picture, 0, tracks, maps, wanted, hide, body, count, min(1., f / (.6 * hold))), 0).tobytes())
        settle = max(0., 1 - k / fps) ** 2
        done = frame(picture, k, tracks, maps, wanted, hide, body, ahead + settle * (count - ahead))
        if play and k == play.throw[0]:
            hold = int(effects.HOLD_SECONDS * fps)
            for f in range(hold):
                still = finish(done, k, f / hold)
                encoder.stdin.write(still.tobytes())
            if stills:
                cv2.imwrite(str(File(stills) / "full_throw.jpg"), still)
        done = finish(done, k)
        encoder.stdin.write(done.tobytes())
        if stills and k % max(1, count // 8) == 0:
            cv2.imwrite(str(File(stills) / f"full_{k:04d}.jpg"), done)
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit("Saving the video failed")


def main():
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("video")
    options.add_argument("out")
    options.add_argument("--points", required=True)
    options.add_argument("--tracks", required=True)
    options.add_argument("--scrimmage", type=float)
    options.add_argument("--first", type=float)
    options.add_argument("--hide", type=int, nargs="*", default=[], help="more track numbers to leave out, such as referees")
    options.add_argument("--keep", nargs="*", default=[], help="track:first-last picture to use, when the rest of the track is wrong")
    options.add_argument("--show", type=int, nargs="*", default=[], help="track numbers to keep even when a check wants to leave them out")
    options.add_argument("--fixes", help="file saved by fixup.py")
    options.add_argument("--effects", help="plan file for effects.py")
    options.add_argument("--stills")
    options.add_argument("--device", default="0")
    options = options.parse_args()
    began = time.time()
    tracks = pickle.loads(File(options.tracks).read_bytes())  # only ever our own file
    keep_part(tracks, options.keep)
    hide, show = fixup.apply(tracks, options.fixes) if options.fixes else (set(), set())
    slow, tracks = tracks, at_rate(tracks, open_video(options.video).get(cv2.CAP_PROP_FPS))
    maps, _ = firstdown.follow(options.video, json.loads(File(options.points).read_text()))
    outside, mixed = off_the_field(slow, {k: maps.get(k * round(tracks["fps"] / slow["fps"])) for k in range(slow["count"])})
    print(f"{len(tracks['players'])} tracks: left out {len(outside)} off the field, {len(mixed)} mixed up {sorted(mixed)}")
    wanted = [(a, c) for a, c in ((options.scrimmage, firstdown.BLUE), (options.first, firstdown.YELLOW)) if a is not None]
    if options.stills:
        File(options.stills).mkdir(parents=True, exist_ok=True)
    save(options.video, options.out, tracks, maps, wanted, ((outside | mixed) - set(options.show) - show) | set(options.hide) | hide, firstdown.Outlines(options.device), options.stills,
         effects.Play(options.effects, tracks["fps"]) if options.effects else None)
    print(f"saved {options.out}, {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
