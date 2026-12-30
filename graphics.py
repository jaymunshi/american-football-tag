"""Prototype: rings that lie on the grass behind the players, and trails that stay fixed to the field.

python graphics.py play.mp4 out.mp4 [--small] [--tracks play.pkl]
The tracking is the same as record.py. Only the drawing is new.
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

from record import SHORTEST_PATH, SMALL_EVERY, smooth, teams
from tagger import HEIGHT, RING_COLORS, WIDTH, Tagger, field_color, is_field, open_video, pick_detector, read, two_shirts

TRAIL_SECONDS = 1.0
FADE_PICTURES = 8
FIELD_WIDTH = 53.33  # yards
PERSON = 1.2, 2.6     # yards tall in the picture; a pile of players is low, someone on a podium is too tall
EDGE = 2.5            # yards from a sideline; who stays there the whole time is not playing


def split_teams(paths, by):
    """Each path's team per picture. By "light" uses the shirt color as seen; "color" is steadier with sun and shade."""
    every = np.array([c for p in paths for c in p.shirts.values()])
    if by == "color":
        middle, spread = every[:, 3:5].mean(0), every[:, 3:5].std(0) + 1e-6
        seen = np.float32((every[:, 3:5] - middle) / spread)
        two = two_shirts(seen, tries=8)
        nearest = np.linalg.norm(seen[:, None] - two, axis=2).argmin(1)
        two = two[np.argsort([-np.median(every[nearest == i, 0]) for i in (0, 1)])]  # light shirts first
        for p in paths:
            p.shirts = {k: (c[3:5] - middle) / spread for k, c in p.shirts.items()}
    else:
        two = two_shirts(every[:, :3], tries=8)
        for p in paths:
            p.shirts = {k: c[:3] for k, c in p.shirts.items()}
    return {id(p): teams(p, two) for p in paths}


def is_referee(path):
    """Clear upright stripes most of the time. Blurred or sunlit referees are missed; players should never be taken for one."""
    if len(path.shirts) < 10:
        return False
    pattern, changes = np.median([c[5:7] for c in path.shirts.values()], 0)
    return pattern > .6 and changes > 3.5


def join(players, fps, longest=.7, nearest=.8):
    """Join two tracks when one stops and another of the same team starts close by, soon after. The closest pair goes first."""
    players, pairs = list(players), []
    for i, (team, places) in enumerate(players):
        end = max(places)
        back = max((k for k in places if k <= end - 5), default=end)
        speed = (places[end][:2] - places[back][:2]) / max(end - back, 1)
        for j, (team2, places2) in enumerate(players):
            start = min(places2)
            if i == j or not end < start <= end + longest * fps or team[end] != team2[start]:
                continue
            size = max(places[end][2], 1)  # places are in the first picture; near enough for a short gap
            far = min(np.hypot(*(places2[start][:2] - places[end][:2] - speed * go * (start - end))) for go in (0, 1))
            if far < nearest * size and .6 < places2[start][2] / size < 1.6:
                pairs.append((far / size, i, j))
    after, taken = {}, set()
    for _, i, j in sorted(pairs):
        if i not in after and j not in taken:
            after[i] = j
            taken.add(j)
    joined = []
    for i in range(len(players)):
        if i in taken:
            continue
        team, places = dict(players[i][0]), dict(players[i][1])
        while i in after:
            i = after[i]
            end, start = max(places), min(players[i][1])
            for k in range(end + 1, start):
                part = (k - end) / (start - end)
                places[k], team[k] = (1 - part) * places[end] + part * players[i][1][start], team[end]
            places.update(players[i][1])
            team.update(players[i][0])
        joined.append((team, places))
    return joined


def yards(h, x, y):
    """Where a point in the picture is on the field: along, across."""
    p = np.linalg.inv(h) @ [x, y, 1]
    return (p[0] / p[2] + 1) * 50, (p[1] / p[2] + 1) * FIELD_WIDTH / 2


def at_the_edge(places, to_first, maps):
    """True for someone who spends nearly all the time at a sideline: bench, staff, chain crew."""
    near = []
    for k, place in places.items():
        if maps.get(k) is not None:
            x, y = (np.linalg.inv(to_first[k]) @ [*place[:2], 1])[:2]
            near.append(not EDGE < yards(maps[k], x, y)[1] < FIELD_WIDTH - EDGE)
    return bool(near) and np.mean(near) > .8


def inside(maps, ends, spare=.7):
    """A test for the tagger: feet between the sidelines and the two back lines, and as tall as a person there."""
    def test(number, x, y, height):
        h = maps.get(number)
        if h is None:
            return None
        along, across = yards(h, x, y)
        tall = height * abs(yards(h, x + 10, y)[0] - along) / 10
        return bool(PERSON[0] < tall < PERSON[1] and ends[0] - spare < along < ends[1] + spare and -spare < across < FIELD_WIDTH + spare)
    return test


def track(video_path, small, points=None, by="light", detector=None):
    """Every player's path and the camera movement, for the whole play."""
    video = open_video(video_path)
    fps = video.get(cv2.CAP_PROP_FPS) or 30
    every = SMALL_EVERY if small else 1
    test = None
    if points == "auto":
        import fieldlines
        found = fieldlines.find(video_path)
        if found:
            points, maps = found
            test = inside(maps, [-1000, 1000])
        else:
            print("not sure where the field is: going by the grass instead")
            points = None
    elif points:
        import firstdown  # it uses this file too
        maps, _ = firstdown.follow(video_path, points)
        test = inside(maps, points.get("ends", [-1000, 1000]))
    tagger = Tagger(max_missed=12 // every, small=small, on_field=test, steady=True, **(detector or pick_detector()))
    paths, number = {}, 0
    while True:
        ok, picture = read(video)
        if not ok:
            break
        tagger.camera(number, picture)
        if number % every == 0:
            tagger.look(number, picture)
        paths.update((id(p), p) for p in tagger.paths)
        number += 1
    colors = [c for p in paths.values() for c in p.shirts.values()]
    if len(colors) < 2:
        raise SystemExit("No players found on a field")
    referees = {i for i, p in paths.items() if is_referee(p)}
    if referees:
        print(f"left out {len(referees)} referees")
        paths = {i: p for i, p in paths.items() if i not in referees}
    team = split_teams(list(paths.values()), by)
    players = [(team[id(p)], smooth(p.places)) for p in paths.values() if len(p.places) * every >= SHORTEST_PATH]
    if points:
        playing = [p for p in players if not at_the_edge(p[1], tagger.to_first, maps)]
        print(f"left out {len(players) - len(playing)} of {len(players)} tracks that stay at a sideline")
        players = playing
    players = join(players, fps)
    players.sort(key=lambda p: -len(p[1]))
    return {"players": players, "to_first": tagger.to_first, "count": number, "fps": fps}


def visible(tracks, k):
    """Players to draw at picture k: (index, team, x, y, height). The same choice as record.py."""
    from_first = np.linalg.inv(tracks["to_first"][k])
    found = []
    for i, (team, places) in enumerate(tracks["players"]):
        if k in places:
            x, y = (from_first @ [*places[k][:2], 1])[:2]
            height = float(places[k][2])
            if all(np.hypot(x - f[2], y - f[3]) > .12 * height for f in found):
                found.append((i, team[k], float(x), float(y), height))
    return found


def paint_colors(picture, field, x, y, h):
    """The colors of the ground around these feet when it is mostly not grass, as in a painted end zone. Otherwise none."""
    top, bottom = int(np.clip(y - .12 * h, 0, HEIGHT - 1)), int(np.clip(y + .15 * h, 1, HEIGHT))
    sides = [picture[top:bottom, int(np.clip(a, 0, WIDTH)):int(np.clip(b, 0, WIDTH))].reshape(-1, 3) for a, b in ((x - 1.3 * h, x - .4 * h), (x + .4 * h, x + 1.3 * h))]
    ground = np.concatenate(sides)
    if len(ground) < 60:
        return []
    ground = cv2.cvtColor(ground[None], cv2.COLOR_BGR2LAB)[0].astype(np.float32)
    other = ground[~is_field(ground, field)]
    if len(other) < .6 * len(ground):
        return []
    cv2.setRNGSeed(1)
    _, kind, colors = cv2.kmeans(other, 2, None, (3, 20, .5), 2, cv2.KMEANS_PP_CENTERS)
    return [c for i, c in enumerate(colors) if (kind == i).mean() > .25]


def in_front(picture, found):
    """1 where a player covers the grass. White yard lines outside the players stay grass."""
    near = np.zeros((HEIGHT, WIDTH), np.uint8)
    for _, _, x, y, h in found:
        cv2.rectangle(near, (int(x - .36 * h), int(y - 1.05 * h)), (int(x + .36 * h), int(y + .02 * h)), 1, -1)
    colors = cv2.cvtColor(picture, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    chosen = near.ravel() > 0
    body = np.zeros(HEIGHT * WIDTH, np.uint8)
    field = field_color(picture)
    body[chosen] = ~is_field(colors[chosen].astype(np.float32), field)
    body, colors = body.reshape(HEIGHT, WIDTH), colors.reshape(HEIGHT, WIDTH, 3)
    for _, _, x, y, h in found:
        part = slice(int(np.clip(y - .25 * h, 0, HEIGHT)), int(np.clip(y + .05 * h, 0, HEIGHT))), slice(int(np.clip(x - .37 * h, 0, WIDTH)), int(np.clip(x + .37 * h, 0, WIDTH)))
        for paint in paint_colors(picture, field, x, y, h):
            body[part][np.linalg.norm(colors[part] - paint, axis=2) < 16] = 0
    body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    body = cv2.medianBlur(body, 3)
    return cv2.GaussianBlur(body.astype(np.float32), (3, 3), 0)


def trail(alpha, places, from_first, k, length, height, strength):
    """A line along the last second of the path, fading toward its tail."""
    past = [j for j in range(k - length, k + 1) if j in places]
    if len(past) < 3:
        return
    world = np.array([[*places[j][:2], 1] for j in past])
    points = (world @ from_first.T)[:, :2]
    if np.hypot(*(points[-1] - points[0])) < .35 * height:
        return  # standing still: a trail would only be jitter
    width = max(2, int(height * .035))
    layer = np.zeros_like(alpha)
    for a, b, j in zip(points[:-1], points[1:], past[1:]):
        fade = strength * (1 - (k - j) / length) ** 1.4
        cv2.line(layer, tuple(int(v) for v in a), tuple(int(v) for v in b), .75 * fade, width, cv2.LINE_AA)
    np.maximum(alpha, layer, out=alpha)


def paint(picture, tracks, k, trails=True):
    found = visible(tracks, k)
    from_first = np.linalg.inv(tracks["to_first"][k])
    length = int(TRAIL_SECONDS * tracks["fps"])
    ink = [np.zeros((HEIGHT, WIDTH), np.float32) for _ in RING_COLORS]
    shade = np.zeros((HEIGHT, WIDTH), np.float32)
    for i, team, x, y, height in found:
        if not (-20 < x < WIDTH + 20 and 30 < y < HEIGHT + 20):
            continue
        places = tracks["players"][i][1]
        strength = min(1, (k - min(places) + 1) / FADE_PICTURES, (max(places) - k + 1) / FADE_PICTURES)
        if min(places) == 0:
            strength = min(1, (max(places) - k + 1) / FADE_PICTURES)
        if trails:
            trail(ink[team], places, from_first, k, length, height, strength)
        size = int(np.clip(height * .30, 12, 95)), int(np.clip(height * .11, 5, 34))
        center = int(x), int(y - .02 * height)
        disc, ring = np.zeros_like(shade), np.zeros_like(shade)
        cv2.ellipse(shade, center, (size[0] + 3, size[1] + 3), 0, 0, 360, .35 * strength, 3, cv2.LINE_AA)
        cv2.ellipse(disc, center, size, 0, 0, 360, .22 * strength, -1, cv2.LINE_AA)
        cv2.ellipse(ring, center, size, 0, 0, 360, .95 * strength, max(2, int(height * .028)), cv2.LINE_AA)
        np.maximum(ink[team], np.maximum(disc, ring), out=ink[team])
    grass = 1 - in_front(picture, found)
    out = picture.astype(np.float32)
    out *= (1 - shade * grass)[..., None]
    for alpha, color in zip(ink, RING_COLORS):
        half = cv2.resize(alpha, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.resize(cv2.GaussianBlur(half, (0, 0), 2.5), (WIDTH, HEIGHT))
        alpha = (np.maximum(alpha, .45 * glow) * grass)[..., None]
        out = out * (1 - alpha) + np.float32(color) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def save(video_path, out, tracks, trails):
    video = open_video(video_path)
    encoder = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(tracks["fps"]), "-i", "-", "-c:v", "libx264", "-threads", "1",
         "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for k in range(tracks["count"]):
        ok, picture = read(video)
        if not ok:
            break
        encoder.stdin.write(paint(picture, tracks, k, trails).tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit("Saving the video failed")


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("video")
    options.add_argument("out")
    options.add_argument("--model", help="detector file; if left out, the big one with a GPU and the small one without")
    options.add_argument("--device", help="0 for the first GPU, or cpu; if left out, a GPU is used when there is one")
    options.add_argument("--shirts", choices=["light", "color"], default="light", help="how to tell the teams apart; color helps with sun and shade when one team has a strong color")
    options.add_argument("--small", action="store_true")
    options.add_argument("--points", help="field points for firstdown.py, or auto to look for the field lines: then the field map decides who is a player")
    options.add_argument("--no-trails", action="store_true")
    options.add_argument("--tracks", help="keep the tracking in this file, to redraw without tracking again")
    options = options.parse_args()
    began = time.time()
    kept = File(options.tracks) if options.tracks else None
    if kept and kept.exists():
        tracks = pickle.loads(kept.read_bytes())  # only ever our own file
    else:
        tracks = track(options.video, options.small, options.points if options.points in (None, "auto") else json.loads(File(options.points).read_text()), options.shirts,
                       pick_detector(options.model, options.device))
        if kept:
            kept.write_bytes(pickle.dumps(tracks))
    print(f"tracked {tracks['count']} pictures, {time.time() - began:.0f} s", flush=True)
    save(options.video, options.out, tracks, not options.no_trails)
    print(f"saved {options.out}, {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
