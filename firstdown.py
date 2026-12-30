"""Prototype: scrimmage and first-down lines painted on the grass, held in place while the camera moves.

python firstdown.py play.mp4 --points play.json --check check.jpg
python firstdown.py play.mp4 out.mp4 --points play.json --tracks play.pkl --scrimmage 32 --first 42

play.json: {"picture": 0, "points": [[x, y, along, across], ...]} with 4 or more points seen in that picture (1920x1080).
along: yards from the left goal line, 0 to 100. across: yards from the near sideline: 0, 53.33 for the far sideline,
20 and 33.33 for the college hash marks (NFL: 23.58 and 29.75). Not all points on one line. Tracks come from graphics.py.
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

from ultralytics import YOLO

from graphics import in_front, visible
from tagger import HEIGHT, WIDTH, field_color, is_field, open_video, read

ACROSS = 53.33
BLUE, YELLOW = (255, 120, 20), (0, 225, 255)  # BGR
LINES = np.arange(5, 100, 5)
FEWEST = 25  # line points needed to call a picture locked


def norm(field):
    """Yards to about -1..1, which keeps the arithmetic steady."""
    return np.c_[np.asarray(field)[:, 0] / 50 - 1, np.asarray(field)[:, 1] / (ACROSS / 2) - 1, np.ones(len(field))]


def project(h, field):
    p = norm(field) @ h.T
    return p[:, :2] / p[:, 2:]


def in_picture(h, field, edge=6):
    """Which field points are in front of the camera and inside the picture."""
    p = norm(field) @ h.T
    xy = p[:, :2] / np.where(abs(p[:, 2:]) < 1e-9, 1e-9, p[:, 2:])
    return (p[:, 2] * np.sign(h[2, 2]) > 0) & (xy > edge).all(1) & (xy[:, 0] < WIDTH - edge) & (xy[:, 1] < HEIGHT - edge)


def painted(gray, h, reach):
    """Find the painted yard lines near where the map expects them: field points, picture places, directions across the line."""
    fields, places, normals = [], [], []
    for along in LINES:
        across = np.arange(.6, ACROSS - .4, .6)
        field = np.c_[np.full(len(across), along), across]
        ok = in_picture(h, field)
        if ok.sum() < 8:
            continue
        field = field[ok]
        here = project(h, field)
        ahead = project(h, field + [0, .3]) - here
        normal = np.c_[-ahead[:, 1], ahead[:, 0]] / np.maximum(np.hypot(*ahead.T), 1e-6)[:, None]
        space = abs(((project(h, field + [5, 0]) - here) * normal).sum(1))
        steps = np.arange(-reach - 6, reach + 6.5, .5)
        look = here[:, None] + steps[None, :, None] * normal[:, None]
        shade = cv2.remap(gray, np.float32(look[..., 0]), np.float32(look[..., 1]), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)
        both = np.maximum(np.roll(shade, 10, 1), np.roll(shade, -10, 1))  # 5 px to either side
        ridge = np.where(abs(steps) <= reach, shade - both, -99)
        best = ridge.argmax(1)
        near = ridge[np.arange(len(best))[:, None], np.clip(best[:, None] + np.arange(-3, 4), 0, len(steps) - 1)]
        weight = np.maximum(near, 0) + 1e-6
        offset = (weight * steps[np.clip(best[:, None] + np.arange(-3, 4), 0, len(steps) - 1)]).sum(1) / weight.sum(1)
        good = (ridge.max(1) > 10) & (space > 2.5 * reach)
        if good.sum() < 6:
            continue
        middle = np.median(offset[good])  # players' white shirts pull single points away: keep what agrees
        good &= abs(offset - middle) < max(1.5, reach * .35)
        if good.sum() < 6:
            continue
        fields.append(field[good])
        places.append(here[good] + offset[good, None] * normal[good])
        normals.append(normal[good])
    if not fields:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2))
    return np.concatenate(fields), np.concatenate(places), np.concatenate(normals)


def fit(h, field, places, normals):
    """Move the map so its yard lines land on the painted ones; where no line helps, stay with the camera movement."""
    grid = np.array([[a, b] for a in range(0, 101, 5) for b in np.linspace(0, ACROSS, 7)])
    grid = grid[in_picture(h, grid)]
    if len(grid) < 4:
        return h
    keep, h = project(h, grid), h / h[2, 2]
    for _ in range(4):
        rows, errors = [], []
        for points, target, direction, trust in ((field, places, normals, 1.), (grid, keep, None, .12)):
            n = norm(points)
            p = n @ h.T
            xy, w = p[:, :2] / p[:, 2:], p[:, 2:]
            zero = np.zeros_like(n)
            dx, dy = np.c_[n / w, zero, -xy[:, :1] * n[:, :2] / w], np.c_[zero, n / w, -xy[:, 1:] * n[:, :2] / w]
            off = target - xy
            if direction is None:
                rows += [trust * dx, trust * dy]
                errors += [trust * off[:, 0], trust * off[:, 1]]
            else:
                error = (off * direction).sum(1)
                sure = np.sqrt(1 / np.maximum(1, abs(error) / 1.5))
                rows.append((dx * direction[:, :1] + dy * direction[:, 1:]) * sure[:, None])
                errors.append(error * sure)
        change = np.linalg.lstsq(np.concatenate(rows), np.concatenate(errors), rcond=None)[0]
        h = h + np.append(change, 0).reshape(3, 3)
    return h


def lock(gray, h, reaches=(10, 6, 4)):
    """Returns the better map, how many line points it rests on, and how far off they are in pixels."""
    start = h
    for reach in reaches:
        field, places, normals = painted(gray, h, reach)
        if len(field) < FEWEST or len(np.unique(field[:, 0])) < 2:
            return start, 0, np.nan
        h = fit(h, field, places, normals)
    field, places, normals = painted(gray, h, 4)
    if len(field) < FEWEST:
        return start, 0, np.nan
    return h, len(field), float(np.median(abs(((project(h, field) - places) * normals).sum(1))))


def moved(before, after):
    """A quick first idea of the camera movement between two pictures."""
    points = cv2.goodFeaturesToTrack(before, 300, .01, 24)
    if points is None or len(points) < 20:
        return None
    ahead, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, winSize=(21, 21), maxLevel=4)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(after, before, ahead, None, winSize=(21, 21), maxLevel=4)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.hypot(*(back - points).reshape(-1, 2).T) < .8)
    if good.sum() < 15:
        return None
    return cv2.findHomography(points[good], ahead[good], cv2.RANSAC, 1.5)[0]


class Anchor:
    """Camera movement from one picture to later ones. The stands and the field all count: a camera that turns and
    zooms in one place moves them together, and people who walk are thrown out."""

    def __init__(self, gray):
        self.gray = gray
        found = [cv2.goodFeaturesToTrack(gray[y:y + 180, x:x + 240], 40, .02, 12) for y in range(0, HEIGHT, 180) for x in range(0, WIDTH, 240)]
        corners = [(x, y) for y in range(0, HEIGHT, 180) for x in range(0, WIDTH, 240)]
        self.points = np.concatenate([f + np.float32(c) for f, c in zip(found, corners) if f is not None])

    def to(self, gray, guess):
        """The map from the anchor to this picture, starting from a guess, and how many points agree."""
        there = cv2.perspectiveTransform(self.points, guess).astype(np.float32)
        inside = (there[:, 0] > 12).all(1) & (there[:, 0, 0] < WIDTH - 12) & (there[:, 0, 1] < HEIGHT - 12)
        if inside.sum() < 60:
            return None, 0
        a, b = self.points[inside], there[inside]
        ahead, ok, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, a, b.copy(), winSize=(25, 25), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        ok = ok.ravel() == 1
        if ok.sum() < 60:
            return None, 0
        h, agree = cv2.findHomography(a[ok], ahead[ok], cv2.RANSAC, 1.5)
        return h, 0 if h is None else int(agree.sum())


def camera(grays, order, start):
    """Camera maps from the start picture to each picture in order. None from where it is lost."""
    anchor, base, last, out = Anchor(grays[start]), np.eye(3), np.eye(3), {start: np.eye(3)}
    before = start
    for k in order:
        guess = last
        quick = moved(grays[before], grays[k])
        if quick is not None:
            guess = quick @ last
        h, agree = anchor.to(grays[k], guess)
        if agree < 120 and before != start:  # too little left in common: go on from the picture before
            anchor, base = Anchor(grays[before]), out[before]
            h, agree = anchor.to(grays[k], np.eye(3) if quick is None else quick)
        if agree < 60:
            break
        last, before = h, k
        out[k] = h @ base
    return out


def calm_maps(maps, cameras, reach):
    """Smooth only the small correction on top of the camera movement, so real camera shake is still followed."""
    fix = {k: np.linalg.inv(cameras[k]) @ h for k, h in maps.items() if h is not None}
    fix = {k: f / f[2, 2] for k, f in fix.items()}
    out = dict(maps)
    for k in fix:
        near = [(fix[j], 1 + np.cos(np.pi * (j - k) / (reach + 1))) for j in range(k - reach, k + reach + 1) if j in fix]
        out[k] = cameras[k] @ (sum(f * w for f, w in near) / sum(w for _, w in near))
    return out


def first_map(points):
    points = np.array(points, float)
    h, _ = cv2.findHomography(norm(points[:, 2:]), points[:, :2]) if len(points) >= 4 else (None, None)
    if h is None:
        raise SystemExit("Need 4 or more points that are not all on one line")
    return h


def follow(video_path, clicked):
    """The map for every picture, worked out forward and backward from the clicked one."""
    video, grays = open_video(video_path), []
    fps = (video.get(cv2.CAP_PROP_FPS) if hasattr(video, "get") else 0) or 30
    while True:
        ok, picture = read(video)
        if not ok:
            break
        grays.append(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
    start = clicked["picture"]
    maps, notes = {}, {}
    maps[start], *notes[start] = lock(grays[start], first_map(clicked["points"]), (14, 8, 5))
    cameras = {}
    for order in (range(start + 1, len(grays)), range(start - 1, -1, -1)):
        cameras.update(camera(grays, order, start))
        for k in order:
            if k in cameras:
                maps[k], *notes[k] = lock(grays[k], cameras[k] @ maps[start])
            else:  # lost: nothing is drawn, no line is better than a wrong one
                maps[k], notes[k] = None, [0, np.nan]
    return calm_maps(maps, cameras, max(2, round(fps / 8))), notes


def stripe(shape, h, along, width=.32):
    """How strongly the painted line covers each pixel, 0 to 1."""
    across = np.linspace(0, ACROSS, 90)
    edges = [np.c_[np.full(90, along + s * width / 2), across] for s in (-1, 1)]
    outline = np.concatenate([edges[0], edges[1][::-1]])
    ahead = (norm(outline) @ h.T)[:, 2] * np.sign(h[2, 2]) > .02
    cover = np.zeros(shape, np.uint8)
    if ahead.sum() > 3:
        cv2.fillPoly(cover, [np.int32(np.round(np.clip(project(h, outline[ahead]), -20000, 20000) * 16))], 255, cv2.LINE_AA, 4)
    return cover.astype(np.float32) / 255


class Outlines:
    """Where people are, whatever they wear. Looks at the picture in 6 overlapping parts, so far players count too."""

    def __init__(self, device):
        self.model, self.device = YOLO("yolo26n-seg.pt"), device

    def __call__(self, picture):
        body = np.zeros((HEIGHT, WIDTH), np.uint8)
        for x in (0, 580, 1160):
            for y in (0, 460):
                part = picture[y:y + 620, x:x + 760]
                found = self.model.predict(part, imgsz=960, conf=.2, classes=[0], device=self.device, retina_masks=True, verbose=False)[0]
                if found.masks is not None:
                    mask = found.masks.data.amax(0).cpu().numpy() > .5
                    body[y:y + 620, x:x + 760] |= mask.astype(np.uint8)
        return cv2.GaussianBlur(cv2.dilate(body, np.ones((3, 3), np.uint8)).astype(np.float32), (3, 3), 0)


def paint(picture, h, wanted, people, body=None):
    """Lines go on grass and field paint only, so players stay in front even when the tracker missed them."""
    colors = cv2.cvtColor(picture, cv2.COLOR_BGR2LAB)
    grass = is_field(colors.reshape(-1, 3).astype(np.float32), field_color(picture)).reshape(HEIGHT, WIDTH)
    paint_white = (colors[..., 0] > 150) & (abs(colors[..., 1].astype(int) - 128) < 16) & (abs(colors[..., 2].astype(int) - 128) < 28)
    key = cv2.morphologyEx((grass | paint_white).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(np.float32)
    key = cv2.GaussianBlur(key, (3, 3), 0) * (1 - in_front(picture, people))
    if body is not None:
        key = key * (1 - body)
    out = picture.astype(np.float32)
    shade = (.55 + .45 * out.mean(2) / max(1., float(out[grass].mean()) if grass.any() else 1.))[..., None]  # keeps the grass texture
    for along, color in wanted:
        cover = (stripe(picture.shape[:2], h, along) * key * .88)[..., None]
        out = out * (1 - cover) + np.clip(np.float32(color) * np.minimum(shade, 1.15), 0, 255) * cover
    return np.clip(out, 0, 255).astype(np.uint8)


def grid(picture, h):
    """The whole map drawn over the picture, to check the clicked points by eye."""
    out = picture.copy()
    for along in range(0, 101, 5):
        across = np.c_[np.full(60, along), np.linspace(0, ACROSS, 60)]
        across = across[in_picture(h, across, 0)]
        if len(across) > 1:
            cv2.polylines(out, [np.int32(project(h, across))], False, (0, 0, 255), 1, cv2.LINE_AA)
            cv2.putText(out, str(along), tuple(int(v) for v in project(h, across[:1])[0] + [4, -6]), 0, .7, (0, 0, 255), 2, cv2.LINE_AA)
    for across in (0, 20, 33.33, ACROSS):
        along = np.c_[np.linspace(0, 100, 200), np.full(200, across)]
        along = along[in_picture(h, along, 0)]
        if len(along) > 1:
            cv2.polylines(out, [np.int32(project(h, along))], False, (255, 0, 255), 1, cv2.LINE_AA)
    return out


def save(video_path, out, maps, wanted, tracks, outlines=None):
    video = open_video(video_path)
    encoder = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(video.get(cv2.CAP_PROP_FPS) or 30), "-i", "-", "-c:v", "libx264", "-threads", "1",
         "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for k in range(len(maps)):
        ok, picture = read(video)
        if not ok:
            break
        if maps[k] is not None:
            people = visible(tracks, k) if tracks and k < tracks["count"] else []
            picture = paint(picture, maps[k], wanted, people, outlines(picture) if outlines else None)
        encoder.stdin.write(picture.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit("Saving the video failed")


def main():
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("video")
    options.add_argument("out", nargs="?")
    options.add_argument("--points", required=True)
    options.add_argument("--check", help="only draw the map over the clicked picture and save it here")
    options.add_argument("--tracks")
    options.add_argument("--scrimmage", type=float)
    options.add_argument("--first", type=float)
    options.add_argument("--device", default="0", help="0 for the first GPU, or cpu")
    options = options.parse_args()
    clicked = json.loads(File(options.points).read_text())
    if options.check:
        video = open_video(options.video)
        video.set(cv2.CAP_PROP_POS_FRAMES, clicked["picture"])
        ok, picture = read(video)
        if not ok:
            raise SystemExit("Can't read that picture")
        h, count, off = lock(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), first_map(clicked["points"]), (14, 8, 5))
        cv2.imwrite(options.check, grid(picture, h))
        print(f"{count} painted line points, {off:.2f} px off" if count else "No painted lines found there: check the points")
        return
    wanted = [(a, c) for a, c in ((options.scrimmage, BLUE), (options.first, YELLOW)) if a is not None]
    if not options.out or not wanted:
        raise SystemExit("Give an output file and --scrimmage or --first")
    began = time.time()
    maps, notes = follow(options.video, clicked)
    tracks = pickle.loads(File(options.tracks).read_bytes()) if options.tracks else None  # only ever our own file
    save(options.video, options.out, maps, wanted, tracks, Outlines(options.device))
    locked = [n[1] for n in notes.values() if n[0]]
    drawn = sum(m is not None for m in maps.values())
    print(f"{len(maps)} pictures, line drawn on {drawn}, locked to painted lines on {len(locked)}, "
          f"usual error {np.median(locked) if locked else float('nan'):.2f} px, {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
