"""Prototype: find the football field in one picture, with nothing marked by hand.

python fieldlines.py play.mp4 play.json
python firstdown.py play.mp4 --points play.json --check check.jpg   (to look at the result)
Yard lines meet in one point and are 5 yards apart: that gives the camera's angle and zoom. The sidelines and hash marks
give the place across the field. Which yard line is which is not known, so "along" may be off by a multiple of 5 yards.
"""
import argparse
import json
from pathlib import Path as File

import cv2
import numpy as np

from tagger import HEIGHT, WIDTH, find_field, is_field, open_video, read

ACROSS = 53.33
HASHES = {"college": (20., 33.33), "NFL": (23.58, 29.75), "high school": (17.78, 35.55)}
CENTER = np.array([WIDTH / 2, HEIGHT / 2])
STEP = .4  # yards between the places looked at across the field


SAME_PLACE = 6    # yards; solutions of one play that put a sideline further apart than this disagree
CAMERA = 3, 70  # yards above the grass


def paint(picture):
    """Thin bright lines on the grass, and the grass itself."""
    colors = cv2.cvtColor(picture, cv2.COLOR_BGR2LAB)
    field, area = find_field(picture)
    light = colors[..., 0]
    thin = np.zeros(light.shape, bool)
    for width in (9, 17):
        thin |= cv2.morphologyEx(light, cv2.MORPH_TOPHAT, np.ones((width, width), np.uint8)) > 14
    grass = is_field(colors.reshape(-1, 3).astype(np.float32), field).reshape(light.shape)
    area = cv2.resize(area, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST) > 0
    around = cv2.blur(grass.astype(np.float32), (31, 31)) > .45
    return thin & area & around, grass & area


def segments(lines):
    soft = cv2.GaussianBlur(lines.astype(np.uint8) * 255, (3, 3), 0)
    found = cv2.createLineSegmentDetector().detect(soft)[0]
    found = np.zeros((0, 4)) if found is None else found.reshape(-1, 4)
    return found[np.hypot(*(found[:, 2:] - found[:, :2]).T) > 28]


def meeting_points(found, most=3, tries=1500):
    """Points where many of the lines meet: (point, which segments). The yard lines are normally the first."""
    ends = np.stack([np.c_[(found[:, i:i + 2] - CENTER) / WIDTH, np.ones(len(found))] for i in (0, 2)], 1)
    lines = np.cross(ends[:, 0], ends[:, 1])
    middle = ends.mean(1)
    size = np.hypot(*(ends[:, 1] - ends[:, 0])[:, :2].T)
    way = (ends[:, 1] - ends[:, 0])[:, :2] / size[:, None]
    rng, left, out = np.random.default_rng(1), np.ones(len(found), bool), []

    def agree(point, slack=.022):
        to = point[:2] - middle[:, :2] * point[2]
        return abs(to[:, 0] * way[:, 1] - to[:, 1] * way[:, 0]) < slack * np.hypot(*to.T)

    for _ in range(most):
        if left.sum() < 4:
            break
        ids, best = np.flatnonzero(left), (0, None)
        for a, b in rng.choice(ids, (tries, 2), p=size[ids] ** 2 / (size[ids] ** 2).sum()):
            point = np.cross(lines[a], lines[b])
            if np.linalg.norm(point) < 1e-9:
                continue
            on = agree(point) & left
            normal = lines[on][:, :2] / np.hypot(*lines[on][:, :2].T)[:, None]
            apart = len(np.unique(np.round((normal[:, 0] * middle[on, 0] + normal[:, 1] * middle[on, 1]) * np.sign(normal[:, 0] + 1e-9) / .02)))
            score = (size[on] ** 1.5).sum() * min(apart, 8)
            if score > best[0]:
                best = score, on
        on = best[1]
        if on is None:
            break
        for _ in range(4):
            unit = lines[on] / np.hypot(*lines[on][:, :2].T)[:, None] * size[on, None]
            point = np.linalg.svd(unit)[2][-1]
            on = agree(point, .015) & left
            if on.sum() < 3:
                break
        if on.sum() >= 3:
            out.append((point, on))
        left &= ~on
    return out


def ground(point, zoom, roll):
    """Picture to a flat ground seen from height 1: across runs along the yard lines, along runs over them."""
    lens = np.diag([zoom, zoom, 1.])
    far = np.linalg.solve(lens, point)
    far /= np.linalg.norm(far)
    # The ground's normal is square to the yard lines, and close to straight up in the picture apart from the roll.
    side = np.array([np.cos(roll), np.sin(roll), 0])
    up = np.cross(side, far) if abs(side @ far) < .9999 else None
    if up is None:
        return None
    up /= np.linalg.norm(up)
    up = up if up[1] < 0 else -up
    if up[1] > -.03:
        return None
    if far[2] < 0 or (abs(far[2]) < .2 and far[0] < 0):
        far = -far
    along = np.cross(far, up)
    along /= np.linalg.norm(along)
    # ray p = K^-1 x meets the ground where up . p = -1 (up is minus the picture's y)
    return np.stack([along, far, -up]) @ np.linalg.inv(lens)


def spacing(places, weights):
    """Equal steps through the yard lines' places: the best few (step, start, share of the lines that fit)."""
    order = np.argsort(places)  # pieces of one line first become one place
    places, weights = places[order], weights[order]
    core = np.percentile(places, [2, 98])
    group = np.r_[0, np.cumsum(np.diff(places) > .006 * (core[1] - core[0]))]
    total = np.bincount(group, weights)
    places, weights = np.bincount(group, weights * places) / total, total
    big = np.argsort(-weights)[:24]
    places, weights = places[big], weights[big]
    if len(places) < 3:
        return []
    gaps = abs(places[:, None] - places[None])
    options = np.unique(np.round(np.concatenate([gaps[gaps > 1e-6] / n for n in (1, 2, 3)]), 5))
    wide = places.max() - places.min()
    options = options[(options > wide / 22) & (options < wide / 1.8)]
    turn = np.exp(2j * np.pi * places[None] / options[:, None]) @ weights / weights.sum()
    options = options[np.argsort(-abs(turn))[:25]]  # the steps that line up best
    out = []
    for step in options:
        turn = np.exp(2j * np.pi * places / step)
        start = np.angle((turn * weights).sum()) / (2 * np.pi) * step
        for _ in range(2):
            n = np.round((places - start) / step)
            off = places - start - n * step
            good = abs(off) < .09 * step
            if len(np.unique(n[good])) < 3:
                break
            step, start = np.polyfit(n[good], places[good], 1, w=np.sqrt(weights[good]))
        else:
            off = abs((places - start) / step - np.round((places - start) / step))
            fit = (weights * np.maximum(0, 1 - (off / .06) ** 2)).sum() / weights.sum()
            slots = n[good].max() - n[good].min() + 1
            out.append((fit * (.5 + .5 * len(np.unique(n[good])) / slots), step, start))
    out.sort(reverse=True)
    kept = []
    for o in out:
        if all(abs(o[1] / k[1] - 1) > .03 for k in kept):
            kept.append(o)
    return kept[:3]


def yard_line_pixels(back, start, step, lines, grass):
    """Every third pixel along each expected yard line: how far across it is, and whether it is paint, grass or something else."""
    out = []
    for n in range(-30, 31):
        # The yard line in the picture: all points with this "along". Two of them give the line.
        ends = np.array([[start + n * step, c, 1.] for c in (2., 60.)]) @ back.T
        if (ends[:, 2] <= 1e-9).any():
            continue
        a, b = ends[:, :2] / ends[:, 2:] + CENTER
        way = (a - b) / max(np.hypot(*(a - b)), 1e-9)
        places = b + np.arange(-2500, 2500, 3)[:, None] * way
        ok = (places > 2).all(1) & (places[:, 0] < WIDTH - 2) & (places[:, 1] < HEIGHT - 2)
        if ok.sum() < 8:
            continue
        ground_places = np.c_[places[ok] - CENTER, np.ones(ok.sum())] @ np.linalg.inv(back).T
        x, y = places[ok].astype(int).T
        under = ground_places[:, 2] > 1e-6
        kind = np.where(lines[y, x], 0, np.where(grass[y, x], 1, 2))[under]
        out.append(np.c_[ground_places[under, 1] / ground_places[under, 2], kind])
    return np.concatenate(out) if len(out) > 2 else None


def votes(points, weights, flat, unit, edges, slack):
    """For every place across the field: how much of these picture points lies within a few pixels of a line there."""
    def place(q):
        g = q @ flat.T
        return np.where(g[:, 2] > 1e-6, g[:, 1] / np.maximum(g[:, 2], 1e-6), np.nan) / unit

    here = place(points)
    slope = np.hypot(place(points + [1, 0, 0]) - here, place(points + [0, 1, 0]) - here) * slack
    slope = np.maximum(slope, STEP)
    ok = np.isfinite(here) & np.isfinite(slope) & (slope < 4)
    low, high = (np.clip(np.searchsorted(edges, v), 0, len(edges) - 1) for v in (here[ok] - slope[ok], here[ok] + slope[ok]))
    change = np.bincount(low, weights[ok], len(edges)) - np.bincount(high, weights[ok], len(edges))
    return np.cumsum(change)


def best_across(pixels, unit, flat, start, step, clues):
    """The best place for the near sideline for this zoom: (score, start across in yards, kind of hash marks)."""
    marks, meadow, tops, pieces, piece_size = clues
    across = pixels[:, 0] / unit
    first = max(0, np.percentile(across, 1) - 40)
    edges = np.arange(first, first + 300, STEP)
    inside, outside = np.array([1., -.3, -.1]), np.array([-2., -.5, .1])  # paint, grass, something else
    kind = pixels[:, 1].astype(int)
    known = max(1, (kind < 2).sum())
    gain = np.histogram(across, edges, weights=(inside - outside)[kind])[0]
    gain = np.r_[0, np.cumsum(gain)] / known
    base = outside[kind].sum() / known

    def shares(points):
        g = points @ flat.T
        g = g[g[:, 2] > 1e-6]
        a, c = g[:, 0] / g[:, 2], g[:, 1] / g[:, 2]
        between = abs((a - start + step / 2) % step - step / 2) > .09 * step
        return np.histogram(c[between] / unit, edges)[0].astype(float)

    painted, green = shares(marks), shares(meadow) * MEADOW ** 2
    three, wide = np.ones(3), np.ones(21)
    here, seen = np.convolve(painted, three, "same"), np.convolve(green + painted, three, "same")
    usual = np.convolve(painted, wide, "same") / np.maximum(1, np.convolve(green + painted, wide, "same"))
    rows = np.clip((here - usual * seen) / np.sqrt(20 * usual * seen + 200) / 3, 0, 1)  # specks come in clumps
    rows = np.maximum(rows, np.maximum(np.roll(rows, 1), np.roll(rows, -1)))
    grass_ends = votes(tops, np.full(len(tops), 1 / max(len(tops), 1)), flat, unit, edges, 5)
    # A piece of a sideline has both ends at the same place across the field.
    both = np.minimum(*(votes(pieces[:, i], piece_size, flat, unit, edges, 4) for i in (0, 1)))
    border = np.clip(both / 250, 0, 1)
    n = round(ACROSS / STEP)
    i = np.arange(len(edges) - n - 1)
    score = 2.5 * (base + gain[i + n] - gain[i]) + .8 * grass_ends[i + n] + .4 * border[i] + .4 * border[i + n]
    kinds = np.stack([.3 * rows[i + round(a / STEP)] + .3 * rows[i + round(b / STEP)] for a, b in HASHES.values()])
    score = score + kinds.max(0)
    j = int(score.argmax())
    return float(score[j]), float(edges[j]), list(HASHES)[int(kinds[:, j].argmax())]


MEADOW = 6  # look at every sixth grass pixel


def solve(picture, detail=False):
    """The map as firstdown.first_map wants it: rows of (picture x, y, along, across), and how good it is. None when nothing fits."""
    lines, grass = paint(picture)
    found = segments(lines)
    if len(found) < 6:
        return None
    y, x = np.nonzero(lines)
    marks = np.c_[x - CENTER[0], y - CENTER[1], np.ones(len(x))]
    y, x = np.nonzero(grass[::MEADOW, ::MEADOW])
    meadow = np.c_[x * MEADOW - CENTER[0], y * MEADOW - CENTER[1], np.ones(len(x))]
    fat = cv2.dilate(lines.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    columns = np.arange(30, WIDTH - 30, 20)  # where the grass ends at the top, in each column
    solid = cv2.morphologyEx(grass.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))[:, columns] > 0
    tops = np.c_[columns - CENTER[0], solid.argmax(0) - CENTER[1], np.ones(len(columns))][solid.any(0)]
    middles = np.c_[(found[:, :2] + found[:, 2:]) / 2 - CENTER, np.ones(len(found))]
    size = np.hypot(*(found[:, 2:] - found[:, :2]).T) ** 2  # long pieces are yard lines, scraps are shirts and numbers

    def horizon(point, on, roll):
        """The yard lines' spacing for this tilt of the horizon. The zoom makes no difference to it."""
        flat = ground(point, 2000., roll)
        if flat is None:
            return []
        p = middles[on] @ flat.T
        under = p[:, 2] > 1e-6
        if size[on][under].sum() < .8 * size[on].sum() or under.sum() < 4:
            return []
        return [(fit, roll, point, on) for fit, _, _ in spacing(p[under, 0] / p[under, 2], size[on][under])[:2]]

    def attempt(fit, roll, point, on, zoom, which):
        flat = ground(point, zoom, roll)
        if flat is None:
            return
        p = middles[on] @ flat.T
        under = p[:, 2] > 1e-6
        options = spacing(p[under, 0] / p[under, 2], size[on][under])
        if len(options) <= which:
            return
        fit, step, start = options[which]
        if not CAMERA[0] < 5 / step < CAMERA[1]:
            return
        pixels = yard_line_pixels(np.linalg.inv(flat), start, step, fat, grass)
        if pixels is None:
            return
        score, across, kind = best_across(pixels, step / 5, flat, start, step, (marks, meadow, tops, pieces, piece_size))
        tries.append((score + 1.5 * fit, zoom, roll, step, start, across, kind, fit, point, on, flat, which))

    tries = []
    for point, on in meeting_points(found)[:1]:
        ends = np.stack([np.c_[found[~on, i:i + 2] - CENTER, np.ones((~on).sum())] for i in (0, 2)], 1)
        piece_size = np.hypot(*(ends[:, 1] - ends[:, 0])[:, :2].T)
        pieces, piece_size = ends[piece_size > 45], piece_size[piece_size > 45]
        point = np.array([point[0] * WIDTH, point[1] * WIDTH, point[2]])
        tilts = []
        for roll in np.radians(np.arange(-4, 4.1, .5)):
            tilts += [(*h, n) for n, h in enumerate(horizon(point, on, roll))]
        tilts.sort(key=lambda t: -t[0])
        for fit, roll, point, on, which in tilts[:8]:
            for zoom in np.geomspace(900, 9000, 14):
                attempt(fit, roll, point, on, zoom, which)
    if not tries:
        return None
    for wide_zoom, wide_roll in ((1.08, .25), (1.025, .1)):  # look closer around the best few
        tries.sort(key=lambda t: -t[0])
        for t in tries[:3]:
            for zoom in t[1] * wide_zoom ** np.array([-1, 0, 1]):
                for roll in t[2] + np.radians(wide_roll) * np.array([-1, 0, 1]):
                    attempt(t[7], roll, t[8], t[9], zoom, t[11])
    tries.sort(key=lambda t: -t[0])
    best = tries[0]
    unit, back = best[3] / 5, np.linalg.inv(best[10])
    seen = meadow @ best[10].T
    seen = seen[seen[:, 2] > 1e-6]
    zero = best[4] + np.round((np.median(seen[:, 0] / seen[:, 2]) - best[4]) / best[3]) * best[3]  # call the middle of the picture the 50
    points = []
    for along in range(-60, 65, 5):
        for across in (0, 19.67, 33.66, ACROSS):
            p = back @ [zero + along * unit, (best[5] + across) * unit, 1]
            if p[2] > 1e-9:
                xy = p[:2] / p[2] + CENTER
                if -200 < xy[0] < WIDTH + 200 and -200 < xy[1] < HEIGHT + 200:
                    points.append([float(round(v, 1)) for v in xy] + [along + 50, across])
    return {"points": points, "score": round(best[0], 3), "zoom": round(best[1]), "roll": round(float(np.degrees(best[2])), 2),
            "camera height": round(float(1 / unit), 1), "hashes": best[6], "lines fit": round(float(best[7]), 2),
            "tries": tries if detail else len(tries)}


def sidelines(h, points):
    """Where another solution of the same picture puts the two sidelines, in yards across on map h, and how badly its
    yard lines miss those of h. None when they can't be compared."""
    from firstdown import first_map, in_picture, norm, project
    if h is None:
        return None
    other = first_map(points)
    out, misses = [], []
    for across in (0, ACROSS):
        line = np.array([[a, across] for a in range(0, 101, 5)], float)
        here = in_picture(other, line, -400)
        if here.sum() < 2:
            return None
        there = np.c_[project(other, line[here]), np.ones(here.sum())] @ np.linalg.inv(h).T
        there = (there[:, :2] / there[:, 2:] + 1) * [50, ACROSS / 2]
        inside = in_picture(h, there, -100)
        if not inside.any():
            return None
        out.append(float(np.median(there[inside, 1])))
        off = (there - line[here])[inside, 0]
        misses.append(np.median(abs(off - 5 * np.round(off / 5))))
    return out[0], out[1], float(max(misses))


def find(video_path, pictures=9):
    """Solve a few pictures of the play on their own, follow one of them through the play and take the middle answer.

    Returns points and the map for every picture, or None when fewer than half of the pictures agree: no map is better than a
    wrong one."""
    from firstdown import first_map, follow, norm, project
    video = open_video(video_path)
    count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted, solved, k = {int(count * (i + .5) / pictures) for i in range(pictures)}, {}, 0
    while True:
        ok, picture = read(video)
        if not ok:
            break
        if k in wanted:
            found = solve(picture)
            if found and len(found["points"]) >= 6:
                solved[k] = found
        k += 1
    if len(solved) < max(3, pictures / 2):
        print(f"field: only {len(solved)} of {pictures} pictures could be solved")
        return None
    start = max(solved, key=lambda k: solved[k]["score"])
    for again in (True, False):
        maps, _ = follow(video_path, {"picture": start, "points": solved[start]["points"]})
        seen = {k: sidelines(maps.get(k), s["points"]) for k, s in solved.items()}
        print(f"field: sidelines seen from picture {start}", {k: s and tuple(round(v, 1) for v in s) for k, s in seen.items()}, flush=True)
        seen = {k: np.array(s[:2]) for k, s in seen.items() if s and s[2] < 1.2}
        if len(seen) < 3:
            return None
        near, far = np.median(list(seen.values()), 0)
        scale = (far - near) / ACROSS
        if not again or .8 < scale < 1.25:
            break
        # The others say this map is stretched, so following it was no good. Once more, from the most usual picture.
        start = min(seen, key=lambda k: abs(seen[k] - [near, far]).max())
    close = sum(abs(s - [near, far]).max() / max(scale, .01) < SAME_PLACE for s in seen.values())
    if not .8 < scale < 1.25 or close < max(3, pictures / 2):
        return None
    # The same map with the sidelines moved to the middle answer.
    shift = np.array([[1, 0, 0], [0, scale, near / (ACROSS / 2) + scale - 1], [0, 0, 1.]])
    maps = {k: None if h is None else h @ shift for k, h in maps.items()}
    spots = np.array([[a, c] for a in range(0, 101, 5) for c in (0, 19.67, 33.66, ACROSS)], float)
    places = project(maps[start], spots)
    good = (abs(places - CENTER) < CENTER + 200).all(1) & ((norm(spots) @ maps[start].T)[:, 2] * np.sign(maps[start][2, 2]) > 0)
    return {"picture": start, "points": np.c_[places, spots][good].round(2).tolist()}, maps


def main():
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("video")
    options.add_argument("out", help="points file for graphics.py and firstdown.py")
    options = options.parse_args()
    found = find(options.video)
    if found is None:
        raise SystemExit("Not sure where the field is. Mark the points by hand; see firstdown.py")
    File(options.out).write_text(json.dumps(found[0]))
    print(f"saved {options.out}")


if __name__ == "__main__":
    main()
