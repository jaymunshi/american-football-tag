"""Prototype: the coach's board. The film on the left, the field from above on the right.

python topdown.py play.mp4 out.mp4 --points play.json --tracks play.pkl --scrimmage 36 --first 41 [--hide 3 9] [--star 14] [--stills folder]
Only what the camera sees is known. The part of the field outside the picture is drawn darker.
"""
import argparse
import json
import pickle
import subprocess
from pathlib import Path as File

import cv2
import imageio_ffmpeg
import numpy as np

import firstdown
from full import at_rate, keep_part, off_the_field, on_field
from graphics import visible
from madden import COLORS
from tagger import HEIGHT, WIDTH, open_video, read

SCALE, TOP, RIGHT = 17, 90, 24  # pixels a yard, and the free edges of the board
FILM = (960, 540)
TAIL_SECONDS = 1.5
STAR = (40, 200, 255)
END_ZONE = (50, 82, 44)
DARK, GRASS, LINE = (26, 20, 16), (62, 110, 58), (225, 235, 228)


def walks(tracks, maps, hide):
    """Where every player is on the field, in yards, with the shake taken out: {number: {picture: (along, across)}}."""
    out, team = {}, {}
    for k in range(tracks["count"]):
        if maps.get(k) is None:
            continue
        for i, t, x, y, _ in visible(tracks, k):
            if i not in hide:
                out.setdefault(i, {})[k] = on_field(maps[k], x, y)
                team.setdefault(i, []).append(t)
    reach = max(1, round(tracks["fps"] * .12))
    for i, walk in out.items():
        out[i] = {k: tuple(np.mean([walk[j] for j in range(k - r, k + r + 1)], axis=0))
                  for k in walk for r in [next(r for r in range(reach, -1, -1) if all(j in walk for j in range(k - r, k + r + 1)))]}
    return out, {i: round(np.mean(t)) for i, t in team.items()}


def marked(plan, maps, fps, walk):
    """The receiver the operator clicked, as one path in yards. Tracked dots of the same person are taken out."""
    clicks = {int(k) * fps / plan["fps"]: v for k, v in plan["receiver"].items()}
    at, path = sorted(clicks), {}
    for k in range(int(np.ceil(at[0])), int(at[-1]) + 1):
        if maps.get(k) is not None:
            path[k] = on_field(maps[k], *(np.interp(k, at, [clicks[a][c] for a in at]) for c in range(2)))
    for i, other in walk.items():
        walk[i] = {k: p for k, p in other.items() if k not in path or np.hypot(*np.subtract(p, path[k])) > 1.5}
    return path


class Board:
    """The field from above. The offense goes to the right, and the far sideline is at the top."""

    def __init__(self, first_yard, yards, scrimmage, first, goal=None):
        self.start, self.yards = first_yard, yards
        self.size = round(yards * SCALE), round(firstdown.ACROSS * SCALE)
        w, h = self.size
        self.field = np.full((h, w, 3), GRASS, np.uint8)
        if goal is not None:
            cv2.rectangle(self.field, self.at(goal, firstdown.ACROSS), self.at(goal + 10, 0), END_ZONE, -1)
        last = 100 if goal is None else goal
        for a in range(int(np.ceil(first_yard)), int(first_yard + yards) + 1):
            x = self.at(a, 0)[0]
            if (a % 5 == 0 or a == last) and 0 <= a <= last:
                cv2.line(self.field, (x, 0), (x, h), LINE, 7 if a == last else 2, cv2.LINE_AA)
            elif 0 < a < last:
                for b in (.7, 19.67, 33.66, 52.6):
                    y = self.at(a, b)[1]
                    cv2.line(self.field, (x, y - 4), (x, y + 4), LINE, 1, cv2.LINE_AA)
        for a, color in ((scrimmage, firstdown.BLUE), (first, firstdown.YELLOW)):
            if a is not None:
                cv2.line(self.field, self.at(a, 0), self.at(a, firstdown.ACROSS), [int(c) for c in color], 5, cv2.LINE_AA)
        cv2.rectangle(self.field, (0, 0), (w - 1, h - 1), LINE, 3)

    def at(self, along, across):
        return round((along - self.start) * SCALE), round((firstdown.ACROSS - across) * SCALE)

    def seen(self, h):
        """1 where the camera can see the ground."""
        w, tall = self.size
        a, b = np.meshgrid(self.start + np.arange(0, w, 4) / SCALE, firstdown.ACROSS - np.arange(0, tall, 4) / SCALE)
        p = firstdown.norm(np.c_[a.ravel(), b.ravel()]) @ h.T
        ahead = p[:, 2] * np.sign(h[2, 2]) > .02
        x, y = (p[:, :2] / np.where(ahead, p[:, 2], 1)[:, None]).T
        inside = ahead & (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
        return cv2.resize(cv2.GaussianBlur(inside.reshape(a.shape).astype(np.float32), (0, 0), 1.5), (w, tall), interpolation=cv2.INTER_LINEAR)

    def draw(self, k, h, walk, team, star, tail):
        done = self.field.copy()
        if h is not None:
            done = (done * (.5 + .5 * self.seen(h)[..., None])).astype(np.uint8)
        here = [i for i in walk if k in walk[i]]
        for i in here:
            way = [self.at(*walk[i][j]) for j in range(k - tail, k + 1) if j in walk[i]]
            if len(way) > 1:
                cv2.polylines(done, [np.int32(way)], False, STAR if i == star else COLORS[team[i]], 3, cv2.LINE_AA)
        for i in here:
            spot = self.at(*walk[i][k])
            cv2.circle(done, spot, 12, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(done, spot, 10, STAR if i == star else COLORS[team[i]], -1, cv2.LINE_AA)
        return done


def page(picture, board, names):
    out = np.full((HEIGHT, WIDTH, 3), DARK, np.uint8)
    h, w = board.shape[:2]
    out[TOP:TOP + h, WIDTH - RIGHT - w:WIDTH - RIGHT] = board
    left = (WIDTH - RIGHT - w - FILM[0]) // 2
    y = TOP + (h - FILM[1]) // 2
    out[y:y + FILM[1], left:left + FILM[0]] = cv2.resize(picture, FILM, interpolation=cv2.INTER_AREA)
    text = lambda s, x, y, size=.8: cv2.putText(out, s, (x, y), cv2.FONT_HERSHEY_DUPLEX, size, (235, 235, 235), 1, cv2.LINE_AA)
    text("FILM", left, y - 18)
    text("FROM ABOVE", WIDTH - RIGHT - w, TOP - 18)
    x = left
    for name, color in zip(names, COLORS):
        cv2.circle(out, (x + 10, y + FILM[1] + 40), 10, color, -1, cv2.LINE_AA)
        text(name, x + 32, y + FILM[1] + 48)
        x += 60 + cv2.getTextSize(name, cv2.FONT_HERSHEY_DUPLEX, .8, 1)[0][0]
    text("Darker grass: outside the picture", left, y + FILM[1] + 90, .6)
    return out


def main():
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("video")
    options.add_argument("out")
    options.add_argument("--points", required=True)
    options.add_argument("--tracks", required=True)
    options.add_argument("--scrimmage", type=float)
    options.add_argument("--first", type=float)
    options.add_argument("--goal", type=float, help="where the goal line is, counted like the points")
    options.add_argument("--from-yard", type=float, help="left end of the board; worked out from the players if left out")
    options.add_argument("--yards", type=float, default=50)
    options.add_argument("--names", nargs=2, default=["Blue", "Orange"])
    options.add_argument("--star", type=int, help="track number of the player to mark in yellow")
    options.add_argument("--effects", help="plan file for effects.py; its receiver is marked instead of --star")
    options.add_argument("--hide", type=int, nargs="*", default=[])
    options.add_argument("--show", type=int, nargs="*", default=[])
    options.add_argument("--keep", nargs="*", default=[])
    options.add_argument("--fixes", help="file saved by fixup.py")
    options.add_argument("--stills")
    options = options.parse_args()
    tracks = pickle.loads(File(options.tracks).read_bytes())  # only ever our own file
    keep_part(tracks, options.keep)
    hide, show = set(), set()
    if options.fixes:
        import fixup
        hide, show = fixup.apply(tracks, options.fixes)
    slow, tracks = tracks, at_rate(tracks, open_video(options.video).get(cv2.CAP_PROP_FPS))
    maps, _ = firstdown.follow(options.video, json.loads(File(options.points).read_text()))
    outside, mixed = off_the_field(slow, {k: maps.get(k * round(tracks["fps"] / slow["fps"])) for k in range(slow["count"])})
    walk, team = walks(tracks, maps, ((outside | mixed) - set(options.show) - show) | set(options.hide) | hide)
    if not walk:
        raise SystemExit("No players left to draw")
    if options.effects:
        plan = json.loads(File(options.effects).read_text(encoding="utf8"))
        options.star = -1
        walk[-1], team[-1] = marked(plan, maps, tracks["fps"], walk), 0
    along = [p[0] for w in walk.values() for p in w.values()]
    start = options.from_yard if options.from_yard is not None else np.mean(np.percentile(along, [2, 98])) - options.yards / 2
    board, tail = Board(start, options.yards, options.scrimmage, options.first, options.goal), round(TAIL_SECONDS * tracks["fps"])
    if options.stills:
        File(options.stills).mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(tracks["fps"]), "-i", "-", "-c:v", "libx264", "-threads", "1",
         "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", options.out], stdin=subprocess.PIPE)
    video = open_video(options.video)
    for k in range(tracks["count"]):
        ok, picture = read(video)
        if not ok:
            break
        done = page(picture, board.draw(k, maps.get(k), walk, team, options.star, tail), options.names)
        encoder.stdin.write(done.tobytes())
        if options.stills and k % max(1, tracks["count"] // 8) == 0:
            cv2.imwrite(str(File(options.stills) / f"top_{k:04d}.jpg"), done)
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit("Saving the video failed")
    print(f"{len(walk)} players, board from yard {start:.1f}, saved {options.out}")


if __name__ == "__main__":
    main()
