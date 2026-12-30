"""Find the players, follow them while the camera moves, and split them into two teams by shirt color.

Everything works on 1920x1080 pictures; other sizes are resized when read.
"""
import threading
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import torch_utils

# One thread keeps a laptop cool. Ultralytics picks its own number unless told otherwise.
torch_utils.cpu_threads = lambda *args, **kwargs: 1
torch.set_num_threads(1)
cv2.setNumThreads(1)

MODEL = "yolo26n-pose.pt"  # fast enough for live use; Ultralytics downloads it on first use
BIG_MODEL = "yolo26x.pt"   # finds more far players; for recorded plays, needs a GPU
WIDTH, HEIGHT = 1920, 1080
DETECT_SIZE = 1280         # smaller is faster but misses far players
FORGET_AFTER = 14          # looks without a match before a path is dropped
MAX_JUMP = 0.55            # how far a player may be from where we expect them, in player heights
WRONG_TEAM = 0.25          # extra distance when the shirt doesn't match the path
LARGE = 260                  # taller than this may not fit in one part of the picture
SHORTEST, TALLEST = 35, 620  # player height in the picture
RING_COLORS = [(255, 255, 255), (40, 170, 255)]  # light team, dark team (BGR)


def open_video(path):
    video = cv2.VideoCapture(path)
    if not video.isOpened():
        raise SystemExit(f"Can't open {path}")
    return video


def read(video):
    ok, picture = video.read()
    if ok and picture.shape[:2] != (HEIGHT, WIDTH):
        shrink = picture.shape[1] > WIDTH
        picture = cv2.resize(picture, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
    return ok, picture


def camera_movement(before, after):
    """How the camera moved between two 640x360 gray pictures, as a 3x3 matrix."""
    points = []
    for y in range(0, 360, 120):  # corners from every part of the picture, not only the busiest
        for x in range(0, 640, 160):
            found = cv2.goodFeaturesToTrack(before[y:y + 120, x:x + 160], 12, 0.02, 8)
            if found is not None:
                points.append(found + np.float32([x, y]))
    still = np.eye(3)
    if sum(map(len, points)) < 8:
        return still
    points = np.concatenate(points)
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, winSize=(15, 15), maxLevel=3)
    ok = ok.ravel() == 1
    points, moved = points[ok], moved[ok]
    if len(points) < 8:
        return still
    # Logos and scoreboards never move: ignore them when the rest of the picture does.
    moving = np.hypot(*(moved - points).reshape(-1, 2).T) > 0.6
    if moving.sum() >= 8 and moving.mean() > 0.3:
        points, moved = points[moving], moved[moving]
    matrix = cv2.estimateAffinePartial2D(points, moved, ransacReprojThreshold=2)[0]
    return still if matrix is None else np.vstack([matrix, [0, 0, 1]])


def lab(pixels):
    return cv2.cvtColor(np.ascontiguousarray(pixels), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)


MOST_GRASS_COLORS = 2  # in the sun and in the shade


def biggest_piece(mask):
    """The largest connected part, and its size."""
    count, labels, sizes, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return np.zeros_like(mask), 0
    best = 1 + sizes[1:, cv2.CC_STAT_AREA].argmax()
    return (labels == best).astype(np.uint8), sizes[best, cv2.CC_STAT_AREA]


def find_field(picture):
    """The grass colors, one row each, and the part of the picture (at quarter size) that is field.

    In a low shot the middle of the picture is crowd, so look for the most common greenish color instead.
    Grass in the sun and grass in the shade are two colors: a second one counts when it is large and touches the first."""
    small = cv2.resize(picture, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA)
    light, a, b = np.moveaxis(cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(int), 2, 0)
    green = (a < 124) & (b > 126)
    green[:HEIGHT // 16] = False
    if green.mean() < .03:  # no green field: the usual color in the middle, anywhere
        return np.median(lab(picture[250:950:10, 100:1820:10]), 0)[None], np.ones(light.shape, np.uint8)
    colors, field = [], np.zeros(light.shape, np.uint8)
    for _ in range(MOST_GRASS_COLORS):
        counts, _, _ = np.histogram2d(a[green], b[green], bins=[np.arange(80, 130, 2), np.arange(120, 190, 2)])
        i, j = np.unravel_index(cv2.GaussianBlur(counts, (3, 3), 0).argmax(), counts.shape)
        away = np.hypot(a - 81 - 2 * i, b - 121 - 2 * j)
        alike = green & (away < 6)
        if not alike.any():
            break
        usual = np.median(light[alike])
        grass = ((away < 12) & (abs(light - usual) < 60)).astype(np.uint8)
        grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        piece, size = biggest_piece(grass)
        color = np.array([usual, 81. + 2 * i, 121. + 2 * j])
        if colors:
            other = np.hypot(*(color - colors[0])[1:]) > 11 or abs(color[0] - colors[0][0]) > 38
            border = (cv2.dilate(piece, np.ones((9, 9), np.uint8)) & cv2.dilate(field, np.ones((9, 9), np.uint8))).sum()
            if not other or color[1] > 118 or size < .02 * light.size or border < 2 * WIDTH // 4:
                break
        colors.append(color)
        field |= piece
        green &= (away >= 12) & (field == 0)
        if green.mean() < .02:
            break
    area = np.zeros_like(field)
    if field.any():
        cv2.fillConvexPoly(area, cv2.convexHull(cv2.findNonZero(field)), 1)
    return np.array(colors), area


def field_color(picture):
    return find_field(picture)[0]


def is_field(colors, field):
    """True where a color is close to one of the grass colors."""
    difference = colors[:, None] - np.atleast_2d(field)[None]
    return ((abs(difference[..., 0]) < 38) & (np.hypot(difference[..., 1], difference[..., 2]) < 11)).any(1)


def stripes(picture, box):
    """How striped the chest is, as on a referee: upright against flat pattern, and how often light and dark alternate."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    chest = picture[int(max(0, y0 + .2 * h)):int(max(0, y0 + .42 * h)), int(max(0, x0 + .22 * w)):int(max(0, x1 - .22 * w))]
    if min(chest.shape[:2]) < 6:
        return np.zeros(2)
    chest = cv2.resize(chest, (24, 24), interpolation=cv2.INTER_AREA if min(chest.shape[:2]) > 24 else cv2.INTER_LINEAR)
    light = cv2.cvtColor(chest, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    upright, flat = cv2.blur(light, (1, 5)), cv2.blur(light, (5, 1))
    upright, flat = [(p - cv2.GaussianBlur(p, (0, 0), 3.5))[3:21, 3:21] for p in (upright, flat)]
    clear = .35 * upright.std()
    changes = np.mean([(np.diff(np.sign(row[abs(row) >= clear])) != 0).sum() for row in upright])
    return np.array([np.log((upright.std() + 1) / (flat.std() + 1)), changes])


def shirt_color(picture, box, field, check=True):
    """Shirt color without field pixels, or None when the person isn't standing on the field."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    rows, columns = picture.shape[:2]
    shirt = picture[int(max(0, y0 + .18 * h)):int(max(1, y0 + .5 * h)),
                    int(max(0, x0 + .2 * w)):int(max(1, x1 - .2 * w))]
    # A wide strip around the feet: a line or logo right under them is still the field.
    ground = picture[int(np.clip(y1 - .25 * h, 0, rows - 2)):int(np.clip(y1 + .25 * h, 1, rows)):3,
                     int(max(0, x0 - 4 * w)):int(min(columns, x1 + 4 * w)):3]
    if shirt.size < 30:
        return None
    if check and (ground.size < 30 or is_field(lab(ground), field).mean() < .05):  # feet on a big logo still count
        return None
    colors = lab(shirt)
    player = ~is_field(colors, field)
    if player.sum() <= 20:
        player[:] = True
    colors, pixels = colors[player], shirt.reshape(-1, 3)[player.ravel()]
    light = np.log((np.median(pixels, 0) / 255) ** 2.2 + .003)
    # First the shirt color; then two measures that change little between sun and shade: blue against red, and how blue.
    # The last two are the stripes.
    return np.r_[np.median(colors, 0), light[0] - light[2], np.percentile(colors[:, 2], 35), stripes(picture, box)]


def without_doubles(boxes, scores):
    """Overlapping parts of the picture find the same player twice: keep the surest box."""
    keep = []
    for i in np.argsort(-scores):
        x0, y0, x1, y1 = boxes[i]
        area = (x1 - x0) * (y1 - y0)
        for j in keep:
            a0, b0, a1, b1 = boxes[j]
            shared = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
            if shared > .55 * min(area, (a1 - a0) * (b1 - b0)):
                break
        else:
            keep.append(i)
    return boxes[keep]


def part_of_someone(box, large):
    """True for a box that is only a piece of a large player: mostly inside, and not a whole small player far behind."""
    if not len(large):
        return False
    shared = np.clip(np.minimum(box[2:], large[:, 2:]) - np.maximum(box[:2], large[:, :2]), 0, None).prod(1)
    inside = shared / max((box[2] - box[0]) * (box[3] - box[1]), 1)
    return bool(((inside > .7) & (box[3] - box[1] > .35 * (large[:, 3] - large[:, 1]))).any())


def two_shirts(colors, tries=5):
    """The two shirt colors, light one first."""
    cv2.setRNGSeed(1)
    _, _, centers = cv2.kmeans(np.float32(colors), 2, None, (3, 50, .2), tries, cv2.KMEANS_PP_CENTERS)
    return centers[np.argsort(-centers[:, 0])]


def move(matrix, x, y):
    return (matrix @ [x, y, 1])[:2]


def pick_detector(model=None, device=None):
    """For recorded plays: the big model on a GPU, the small one without."""
    device = device or ("0" if torch.cuda.is_available() else "cpu")
    model = model or (MODEL if device == "cpu" else BIG_MODEL)
    print(f"detector {model} on {'the processor' if device == 'cpu' else 'GPU ' + device}", flush=True)
    return {"model": model, "device": device}


SHIRT_SPREAD = np.array([44, 9, 13, .85, 13])  # usual spread of each shirt color measure
STRIPE_SPREAD = .35


def unlike(shirt, usual):
    """How different two shirts are, as extra distance: by color, and by stripes for a referee next to a white shirt."""
    color = np.sqrt(np.mean(((shirt - usual)[:5] / SHIRT_SPREAD) ** 2))
    stripe = abs(np.clip(shirt[5] - usual[5], -1, 1)) / STRIPE_SPREAD
    return .3 * min(2, color) + .3 * min(2, stripe)


class Path:
    """One player over time. Places are in the first picture's coordinates, so the camera is taken out."""

    def __init__(self, look, keep=.5):
        self.keep = keep            # how much of the old speed stays at each look
        self.usual = None           # shirt over time
        self.places = {}            # picture number -> x, y, height
        self.shirts = {}            # picture number -> shirt color
        self.speed = np.zeros(2)    # per picture
        self.vote = 0               # above 0 = dark team
        self.last_look = look

    def add(self, number, place, shirt, look):
        if self.places:
            last = max(self.places)
            self.speed = self.keep * self.speed + (1 - self.keep) * (place[:2] - self.places[last][:2]) / (number - last)
        self.places[number] = place
        self.shirts[number] = shirt
        self.usual = shirt if self.usual is None else .85 * self.usual + .15 * shirt
        self.last_look = look


class Tagger:
    """Call camera() on every picture, look() on as many as there is time for, and rings() to draw."""

    def __init__(self, max_missed=3, small=False, on_field=None, model=MODEL, device="cpu", steady=False):
        self.steady = steady          # for recorded plays: compare shirts too, and trust the movement longer
        self.on_field = on_field      # (picture number, x, y, height) -> yes or no, from a field map; None goes by the grass
        self.model, self.device = YOLO(model), device
        self.small = small            # look at the picture in 6 parts, for players far from the camera
        self.max_missed = max_missed  # looks a player may be hidden before a new path starts
        self.paths = []
        self.to_first = {}            # picture number -> matrix to the first picture
        self.looked = []              # picture numbers the detector has seen
        self.shirts = None
        self.previous = None
        self.look_ms, self.camera_ms = [], []
        self.lock = threading.Lock()

    def _people(self, picture):
        found = self.model.predict(picture, imgsz=DETECT_SIZE, conf=.25, classes=[0], device=self.device, verbose=False)[0].boxes  # 0 = person
        return found.xyxy.cpu().numpy(), found.conf.cpu().numpy()

    def detect(self, picture):
        if not self.small:
            return self._people(picture)[0]
        boxes, scores = [], []
        for x in (0, 580, 1160):
            for y in (0, 460):
                part = picture[y:y + 620, x:x + 760]
                b, c = self._people(part)
                # A box touching an inner edge is a player cut in half; the next part has the whole player.
                cut = ((b[:, 0] < 3) & (x > 0)) | ((b[:, 2] > 757) & (x < 1160)) | ((b[:, 1] < 3) & (y > 0)) | ((b[:, 3] > 617) & (y < 460))
                boxes.append(b[~cut] + np.array([x, y, x, y]))
                scores.append(c[~cut])
        boxes, scores = np.concatenate(boxes), np.concatenate(scores)
        if self.steady:  # someone close to the camera doesn't fit in a part: take the big ones from the whole picture
            whole, sure = self._people(picture)
            large = whole[:, 3] - whole[:, 1] > LARGE
            whole, sure = whole[large], sure[large]
            piece = np.array([part_of_someone(box, whole) for box in boxes], bool)
            boxes, scores = np.concatenate([boxes[~piece], whole]), np.concatenate([scores[~piece], sure])
        return without_doubles(boxes, scores)

    def camera(self, number, picture):
        start = time.perf_counter()
        gray = cv2.cvtColor(cv2.resize(picture, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self.previous is None:
            self.to_first[number] = np.eye(3)
        else:
            before, before_gray = self.previous
            full = np.diag([WIDTH / 640, HEIGHT / 360, 1])
            moved = full @ camera_movement(before_gray, gray) @ np.linalg.inv(full)
            self.to_first[number] = self.to_first[before] @ np.linalg.inv(moved)
        self.previous = number, gray
        self.camera_ms.append(1000 * (time.perf_counter() - start))

    def look(self, number, picture):
        """Find the players in this picture and add them to their paths."""
        start = time.perf_counter()
        field, area = find_field(picture)
        people = []
        for box in self.detect(picture):
            foot_x, foot_y = np.clip((box[0] + box[2]) / 2, 0, WIDTH - 1), np.clip(box[3], 0, HEIGHT - 1)
            sure = self.on_field(number, foot_x, foot_y, box[3] - box[1]) if self.on_field else None  # None: no map for this picture
            if not (area[int(foot_y) // 4, int(foot_x) // 4] if sure is None else sure):
                continue  # in the stands or behind the field
            shirt = shirt_color(picture, box, field, sure is None)
            if shirt is not None and SHORTEST < box[3] - box[1] < (900 if self.steady else TALLEST):
                people.append(((box[0] + box[2]) / 2, box[3], box[3] - box[1], shirt))
        if self.shirts is None and len(people) >= 8:
            self.shirts = two_shirts([p[3][:3] for p in people])
        with self.lock:
            self._link(number, people)
        self.look_ms.append(1000 * (time.perf_counter() - start))

    def _team(self, shirt):
        return None if self.shirts is None else int(np.argmin(np.linalg.norm(self.shirts - shirt[:3], axis=1)))

    def _link(self, number, people):
        to_first = self.to_first[number]
        from_first = np.linalg.inv(to_first)
        look = len(self.looked)
        active = [p for p in self.paths if look - p.last_look <= self.max_missed]
        pairs = []
        for i, path in enumerate(active):
            last = max(path.places)
            expected = move(from_first, *(path.places[last][:2] + path.speed * (number - last)))
            for j, (x, y, height, shirt) in enumerate(people):
                distance = np.linalg.norm(expected - (x, y)) / height
                if distance < MAX_JUMP:
                    other_team = abs(path.vote) > 1 and (path.vote > 0) != (self._team(shirt) == 1)
                    other_shirt = unlike(shirt, path.usual) if self.steady else 0
                    pairs.append((distance + WRONG_TEAM * other_team + other_shirt, i, j))
        used_paths, used_people = set(), set()
        for _, i, j in sorted(pairs):  # closest first
            if i not in used_paths and j not in used_people:
                used_paths.add(i)
                used_people.add(j)
                self._add(active[i], number, people[j], to_first, look)
        for j, person in enumerate(people):
            if j not in used_people:
                self.paths.append(Path(look, .75 if self.steady else .5))
                self._add(self.paths[-1], number, person, to_first, look)
        self.looked.append(number)
        self.paths = [p for p in self.paths if look - p.last_look <= FORGET_AFTER]

    def _add(self, path, number, person, to_first, look):
        x, y, height, shirt = person
        path.add(number, np.array([*move(to_first, x, y), height]), shirt, look)
        team = self._team(shirt)
        if team is not None:
            path.vote = int(np.clip(path.vote + (1 if team else -1), -6, 6))

    def rings(self, number):
        """What is known right now about a picture: a list of (team, x, y, height)."""
        found = []
        with self.lock:
            if not self.looked:
                return found
            later_known = self.looked[-1] > number
            from_first = np.linalg.inv(self.to_first[number])
            for path in self.paths:
                if len(path.places) < 2 and later_known and len(self.looked) > 3:
                    continue  # seen only once: not trusted yet
                before = max((k for k in path.places if k <= number), default=None)
                after = min((k for k in path.places if k > number), default=None)
                if before is not None and after is not None:
                    part = (number - before) / (after - before)
                    place = (1 - part) * path.places[before] + part * path.places[after]
                elif before is not None:
                    if number - before > (6 if later_known else 14):
                        continue
                    if len(path.places) < 2 and not later_known and len(self.looked) >= 3:
                        continue
                    place = path.places[before].copy()
                    place[:2] += path.speed * (number - before)
                elif after - number <= 3:
                    place = path.places[after]
                else:
                    continue
                x, y = move(from_first, *place[:2])
                found.append((int(path.vote > 0), float(x), float(y), float(place[2])))
        return found


def draw(picture, rings, note=""):
    picture = picture.copy()
    for team, x, y, height in rings:
        if not (-20 < x < WIDTH + 20 and 30 < y < HEIGHT):
            continue
        size = int(np.clip(height * .22, 14, 75)), int(np.clip(height * .075, 5, 24))
        for color, thickness in (((0, 0, 0), 8), (RING_COLORS[team], 4)):
            cv2.ellipse(picture, (int(x), int(y - 3)), size, 0, 0, 360, color, thickness, cv2.LINE_AA)
    if note:
        for color, thickness in (((0, 0, 0), 5), ((90, 255, 60), 2)):
            cv2.putText(picture, note, (20, HEIGHT - 20), 0, .8, color, thickness, cv2.LINE_AA)
    return picture
