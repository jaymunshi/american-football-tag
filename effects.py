"""Prototype: game-style effects for one marked play: spotlight, trail, pass arc, landing marker and score bar.

The plan file is typed by a person who watched the play (picture numbers, 1920x1080 places):
{"fps": 30, "receiver": {"120": [894, 497], ...}, "height": 70, "throw": [141, 555, 480], "catch": [182, 1200, 474],
 "touchdown": 200, "bar": {"home": "UCF", "away": "FAU", "before": [35, 23], "after": [41, 23], "info": "3RD QTR"}}
Optional "camera": {"0": [960, 500, 1100], ...} zooms in like a TV camera: middle x, middle y and width of the part to show.
Optional "in front": [{"0": [1043, 631, 1102, 686], ...}, ...] things that stand before the field, such as a camera box: left, top, right, bottom.
The ball's path between throw and catch is worked out from its flight time, not measured.
"""
import json
from pathlib import Path as File

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tagger import HEIGHT, WIDTH

GOLD, WHITE = (40, 200, 255), (255, 255, 255)  # BGR
FLAT = .37
TRAIL_SECONDS = 1.3
HOLD_SECONDS = 2.  # stop at the throw, to show where the ball will go
FONT = "C:/Windows/Fonts/bahnschrift.ttf"


def ease(v):
    v = min(1., max(0., v))
    return v * v * (3 - 2 * v)


class Play:
    def __init__(self, path, fps):
        plan = json.loads(File(path).read_text(encoding="utf8"))
        self.fps, self.height, self.bar = fps, plan["height"], plan["bar"]
        now = lambda k: round(int(k) * fps / plan["fps"])  # the plan may be marked at another picture rate
        self.marks = {now(k): np.array(p, float) for k, p in plan["receiver"].items()}
        self.throw, self.catch = ([now(plan[name][0]), *plan[name][1:]] for name in ("throw", "catch"))
        self.touchdown = now(plan["touchdown"])
        self.first, self.last = min(self.marks), max(self.marks)
        self.camera = {now(k): np.array(v, float) for k, v in plan.get("camera", {}).items()}

        self.things = [{now(k): np.array(v, float) for k, v in thing.items()} for thing in plan.get("in front", [])]

    def in_front(self, body, k):
        """The people, plus the marked things that nothing may be painted over."""
        body = body.copy()
        for thing in self.things:
            marks = sorted(thing)
            left, top, right, bottom = (int(round(np.interp(k, marks, [thing[m][c] for m in marks]))) for c in range(4))
            body[max(0, top):max(0, bottom), max(0, left):max(0, right)] = 1
        return body

    def framed(self, picture, k):
        """The part of the picture the camera plan asks for, at full size. Moves start and stop softly."""
        if not self.camera:
            return picture
        marks = sorted(self.camera)
        before, after = max([m for m in marks if m <= k], default=marks[0]), min([m for m in marks if m >= k], default=marks[-1])
        part = ease((k - before) / (after - before)) if after > before else 0.
        x, y, wide = self.camera[before] * (1 - part) + self.camera[after] * part
        wide = min(wide, WIDTH)
        tall = wide * HEIGHT / WIDTH
        left, top = np.clip(x - wide / 2, 0, WIDTH - wide), np.clip(y - tall / 2, 0, HEIGHT - tall)
        zoom = WIDTH / wide
        return cv2.warpAffine(picture, np.float32([[zoom, 0, -left * zoom], [0, zoom, -top * zoom]]), (WIDTH, HEIGHT), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def carry(self, maps, j, k, point):
        """Where a place in picture j is in picture k, now that the camera has moved."""
        p = maps[k] @ np.linalg.inv(maps[j]) @ [*point, 1]
        return p[:2] / p[2]

    def route(self, maps, k, start, end):
        """The receiver's feet from picture start to end, as seen from picture k, with the clicking wobble taken out."""
        steps, marks = np.arange(self.first, self.last + 1), sorted(self.marks)
        there = np.array([self.carry(maps, j, k, self.marks[j]) for j in marks])
        path = np.stack([np.interp(steps, marks, there[:, c]) for c in range(2)], 1)
        reach = int(self.fps / 6)
        window = np.hanning(2 * reach + 3)[1:-1] / np.hanning(2 * reach + 3)[1:-1].sum()
        path = np.stack([np.convolve(np.pad(path[:, c], reach, mode="reflect", reflect_type="odd"), window, "valid") for c in range(2)], 1)
        return path[(steps >= start) & (steps <= end)]

    def ball(self, maps, k, part):
        """The ball at a part (0 to 1) of its flight, as seen from picture k."""
        a = self.carry(maps, self.throw[0], k, self.throw[1:])
        b = self.carry(maps, self.catch[0], k, self.catch[1:])
        seconds = (self.catch[0] - self.throw[0]) / self.fps
        rise = 9.81 * seconds ** 2 / 8 * self.height / 1.9  # metres to pixels, by the receiver's height
        part = np.asarray(part, float)[..., None]
        return a + (b - a) * part - [0, 4 * rise] * part * (1 - part)


def glow(picture, layer, color, strength=1.):
    """A bright core with a soft halo around it."""
    halo = cv2.GaussianBlur(layer, (0, 0), 9)
    light = np.clip(layer.astype(np.float32) / 255 + halo.astype(np.float32) / 255 * .9, 0, 1)[..., None] * strength
    return picture * (1 - light) + np.float32(color) * light


def spots(points):
    return np.int32(np.round(np.asarray(points) * 16))


def on_grass(play, maps, k, flight):
    """Trail, ring and landing marker: one layer each, so people can stand in front of them."""
    layer, height = np.zeros((HEIGHT, WIDTH), np.uint8), play.height
    if play.first <= k <= play.last:
        path = play.route(maps, k, max(play.first, k - int(TRAIL_SECONDS * play.fps)), k)
        for i in range(1, len(path)):
            fresh = i / len(path)
            cv2.line(layer, tuple(spots(path[i - 1]).tolist()), tuple(spots(path[i]).tolist()), int(230 * fresh ** 1.5), max(2, int(.11 * height * fresh)), cv2.LINE_AA, 4)
        x, y = path[-1]
        cv2.ellipse(layer, (int(x), int(y)), (int(.42 * height), int(.42 * height * FLAT)), 0, 0, 360, 255, 3, cv2.LINE_AA)
    if flight is not None:
        x, y = play.carry(maps, play.catch[0], k, play.route(maps, play.catch[0], play.catch[0], play.catch[0])[0])
        beat = .5 + .5 * np.sin(k / play.fps * 2 * np.pi * 2)
        for size in (.35, .6 + .25 * beat):
            cv2.ellipse(layer, (int(x), int(y)), (int(size * height), int(size * height * FLAT)), 0, 0, 360, 235, 2, cv2.LINE_AA)
    return layer


def text(draw, place, words, size, color, anchor="mm"):
    draw.text(place, words, font=ImageFont.truetype(FONT, size), fill=color, anchor=anchor)


def bar(picture, play, k):
    """The score bar. It is drawn from what was typed in, nothing is read from the video."""
    b, scored = play.bar, k >= play.touchdown
    left, top, wide, tall = 560, 960, 800, 76
    image = Image.fromarray(cv2.cvtColor(np.clip(picture, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB))
    shade = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(shade)
    draw.rounded_rectangle((left, top, left + wide, top + tall), 12, fill=(12, 16, 24, 235))
    draw.rounded_rectangle((left, top, left + 230, top + tall), 12, fill=(24, 24, 26, 255))
    draw.rectangle((left, top + 8, left + 7, top + tall - 8), fill=(255, 200, 40, 255))
    draw.rectangle((left + 240, top + 8, left + 247, top + tall - 8), fill=(60, 130, 255, 255))
    score = b["after"] if scored else b["before"]
    middle = top + tall // 2
    text(draw, (left + 28, middle), b["home"], 40, (255, 255, 255), "lm")
    text(draw, (left + 214, middle), str(score[0]), 46, (255, 200, 40) if scored else (255, 255, 255), "rm")
    text(draw, (left + 266, middle), b["away"], 40, (255, 255, 255), "lm")
    text(draw, (left + 446, middle), str(score[1]), 46, (255, 255, 255), "rm")
    draw.rectangle((left + 466, top + 14, left + 468, top + tall - 14), fill=(90, 100, 115, 255))
    text(draw, (left + 634, middle), "TOUCHDOWN" if scored else b["info"], 40 if scored else 30, (255, 200, 40) if scored else (225, 232, 240))
    image = Image.alpha_composite(image.convert("RGBA"), shade).convert("RGB")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR).astype(np.float32)


def add(done, picture, play, maps, k, body, hold=None):
    """All effects on one finished picture. hold: 0 to 1 while the video stands still at the throw."""
    out, (start, end) = done.astype(np.float32), (play.throw[0], play.catch[0])
    flight = None
    if maps.get(k) is not None and (hold is not None or start <= k <= end):
        flight = 0. if hold is not None else (k - start) / (end - start)
    if maps.get(k) is not None:
        dim = ease(hold * 4) if hold is not None else ease(1 - (k - end) / (.4 * play.fps)) if k >= start else 0.
        if dim > 0:
            x, y = play.route(maps, k, k, k)[0] if play.first <= k <= play.last else (0, 0)
            beam = np.zeros((HEIGHT // 4, WIDTH // 4), np.float32)
            for px, py in ((x, y),) + (((*play.carry(maps, start, k, play.throw[1:]),),) if hold is not None else ()):
                cv2.ellipse(beam, (int(px / 4), int((py - .35 * play.height) / 4)), (int(.3 * play.height), int(.26 * play.height)), 0, 0, 360, 1., -1)
            beam = cv2.resize(cv2.GaussianBlur(beam, (0, 0), 5), (WIDTH, HEIGHT))
            out *= (1 - .5 * dim * (1 - beam))[..., None]
        lit = (on_grass(play, maps, k, flight) * (1 - body)).astype(np.uint8)
        out = glow(out, lit, GOLD)
    if flight is not None:
        sky = np.zeros((HEIGHT, WIDTH), np.uint8)
        far = ease((hold - .25) / .5) if hold is not None else flight
        whole = play.ball(maps, k, np.linspace(0, 1, 61))
        if hold is None or hold > .25:
            for i in range(0, int(60 * (far if hold is not None else 1)), 2):  # dashes: where the ball will go
                cv2.line(sky, tuple(spots(whole[i]).tolist()), tuple(spots(whole[i + 1]).tolist()), 150, 2, cv2.LINE_AA, 4)
        out = glow(out, sky, WHITE, .8)
        if hold is None:
            behind = play.ball(maps, k, np.linspace(max(0, flight - .3), flight, 16))
            tail = np.zeros((HEIGHT, WIDTH), np.uint8)
            for i in range(1, 16):
                cv2.line(tail, tuple(spots(behind[i - 1]).tolist()), tuple(spots(behind[i]).tolist()), 15 * i, 1 + i // 3, cv2.LINE_AA, 4)
            cv2.circle(tail, tuple(spots(behind[-1]).tolist()), 6 * 16, 255, -1, cv2.LINE_AA, 4)
            out = glow(out, tail, GOLD)
    return np.clip(bar(play.framed(out, k), play, k), 0, 255).astype(np.uint8)
