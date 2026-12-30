"""Fill in the model: find a depth for nearly every pixel, not just SIFT's spots.

combine.py has already worked out where the cameras were. So for each photo:

1. Guess a depth for every pixel, and use it to line a neighbouring photo up
   with this one. Where the guess is right, the two look the same. Try 100 or
   more depths.
2. Plain areas look the same at any depth, so prefer depths that agree with
   the pixels around them.
3. Keep a pixel only if other photos, solved separately, put it in the same place.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

WIDTH = 800            # photos are shrunk to this many pixels across
MOST_DEPTHS = 224
MOST_NEIGHBOURS = 4
WINDOW = 7             # compare patches this many pixels wide
SMALL_CHANGE, BIG_CHANGE = 0.06, 0.6  # the price of a depth step, and of a jump
LEAST_LIKENESS = 0.35  # patches less alike than this are thrown away
SMALLEST_PATCH = 150   # pixels. Smaller surfaces than this are probably noise
SAME_PLACE = 0.01      # two photos agree if their depths are within 1%


def shrink(photo, K):
    """Make the photo smaller, and change K to match."""
    scale = min(1, WIDTH / max(photo.shape[:2]))
    size = (round(photo.shape[1] * scale), round(photo.shape[0] * scale))
    small = cv2.resize(photo, size, interpolation=cv2.INTER_AREA)
    K = K.copy()
    K[:2, 2] += 0.5  # OpenCV calls the middle of the first pixel 0, not 0.5
    K[0] *= size[0] / photo.shape[1]
    K[1] *= size[1] / photo.shape[0]
    K[:2, 2] -= 0.5
    return small, K


def choose_neighbours(r, i):
    """The photos that share the most points with photo i, from a useful angle."""
    centres = -np.einsum("nji,nj->ni", r["Rs"], r["ts"])
    mine = set(r["point"][r["photo"] == i].tolist())
    scores = {}
    for j in np.flatnonzero(r["placed"]):
        shared = np.array([p for p in r["point"][r["photo"] == j] if p in mine], dtype=int)
        if j == i or len(shared) < 20:
            continue
        a, b = centres[i] - r["X"][shared], centres[j] - r["X"][shared]
        cosine = (a * b).sum(axis=1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        angle = np.median(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
        # Too close together and depth is vague. Too far apart and things look different.
        if 2 < angle < 40:
            scores[j] = len(shared) * min(1, angle / 6) * min(1, 15 / angle)
    return sorted(scores, key=scores.get, reverse=True)[:MOST_NEIGHBOURS]


def depth_guesses(r, i, neighbours, K):
    """The depths to try for photo i, from far to near.

    Equal steps in 1/depth move a point by equal steps in the other photo, so
    they're spaced that way, about a pixel apart.
    """
    X = r["X"][r["point"][r["photo"] == i]]
    depth = X @ r["Rs"][i][2] + r["ts"][i][2]
    # Plain things have no points yet, and may be closer than anything that has.
    near, far = np.percentile(depth, [1, 99]) * [0.6, 1.2]
    centres = -np.einsum("nji,nj->ni", r["Rs"], r["ts"])
    step = max(np.linalg.norm(centres[j] - centres[i]) for j in neighbours)
    pixels = K[0, 0] * step * (1 / near - 1 / far)
    return 1 / np.linspace(1 / far, 1 / near, int(np.clip(pixels, 48, MOST_DEPTHS)))


def blur(image):
    """The average of the patch around each pixel."""
    return cv2.boxFilter(image, -1, (WINDOW, WINDOW))


def average_and_spread(image):
    average = blur(image)
    return average, np.maximum(blur(image * image) - average * average, 0)


def likeness(a, b, about_a):
    """How alike two photos are around each pixel, from -1 to 1.

    Each patch has its average taken away and is divided by its contrast, so
    one photo being brighter doesn't matter. about_a is average_and_spread(a),
    which is the same for every depth, so it's only worked out once.
    """
    average_a, spread_a = about_a
    average_b, spread_b = average_and_spread(b)
    together = blur(a * b) - average_a * average_b
    return together / np.sqrt(spread_a * spread_b + 4)


def compare_depths(grey, others, trusted, K, moves, depths):
    """Likeness of every pixel at every depth (height × width × depths).

    moves holds R and t from this photo to each of the others. trusted is 1
    where the lens was measured, and 0 near the edges where it wasn't.
    """
    height, width = grey.shape
    K_inv = np.linalg.inv(K)
    volume = np.empty((len(depths), height, width), np.float32)
    about_grey = average_and_spread(grey)
    for d, depth in enumerate(depths):
        scores = []
        for other, (R, t) in zip(others, moves):
            # Where each pixel would be in the other photo, if it were this deep.
            H = K @ (R + np.outer(t, [0, 0, 1]) / depth) @ K_inv
            flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            lined_up = cv2.warpPerspective(other, H, (width, height), flags=flags)
            inside = cv2.warpPerspective(trusted, H, (width, height), flags=flags)
            scores.append(np.where(inside > 0.99, likeness(grey, lined_up, about_grey), 0))
        # Something may hide the spot in some photos, so only the best two count.
        if len(scores) > 2:
            scores = np.partition(scores, -2, axis=0)[-2:]
        volume[d] = np.mean(scores, axis=0)
    return np.ascontiguousarray(volume.transpose(1, 2, 0))


def smooth_costs(cost, grey):
    """Make neighbouring pixels prefer similar depths (semi-global matching).

    Walk across the photo in 8 directions. At each pixel, add the cheapest way
    to arrive from the pixel before: at the same depth for free, one step away
    for a small price, or any jump for a big one. Jumps are cheaper across
    edges in the photo, because that's where one object ends and another starts.
    """
    total = np.zeros_like(cost)
    for down, across in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
        sideways = down == 0
        # Always walk along the first axis, turning the photo if needed.
        c = cost.transpose(1, 0, 2) if sideways else cost
        g = grey.T if sideways else grey
        out = total.transpose(1, 0, 2) if sideways else total
        step, shift = (across, 0) if sideways else (down, across)
        rows = range(len(c)) if step > 0 else range(len(c) - 1, -1, -1)
        before = None
        for y in rows:
            now = c[y].copy()
            if before is not None:
                came_from, g_before = before, g[y - step]
                if shift:
                    came_from, g_before = np.roll(before, shift, axis=0), np.roll(g_before, shift)
                cheapest = came_from.min(axis=1, keepdims=True)
                edge = np.abs(g[y] - g_before)[:, None]
                jump = cheapest + np.maximum(BIG_CHANGE / (1 + edge / 10), 1.5 * SMALL_CHANGE)
                arrive = np.minimum(came_from, jump)
                arrive[:, 1:] = np.minimum(arrive[:, 1:], came_from[:, :-1] + SMALL_CHANGE)
                arrive[:, :-1] = np.minimum(arrive[:, :-1], came_from[:, 1:] + SMALL_CHANGE)
                arrive -= cheapest
                if shift:  # these came from outside the photo
                    arrive[0 if shift > 0 else -1] = 0
                now += arrive
            out[y] += now
            before = now
    return total


def beside_nothing(empty):
    """True for pixels at the edge of a large empty area, such as the sky.

    A patch there is part roof and part sky, so it gives sky the roof's depth.
    """
    empty = empty.astype(np.uint8)
    large = cv2.morphologyEx(empty, cv2.MORPH_OPEN, np.ones((2 * WINDOW + 1, 2 * WINDOW + 1), np.uint8))
    return cv2.dilate(large, np.ones((WINDOW + 2, WINDOW + 2), np.uint8)) > 0


def depth_map(grey, others, trusted, K, moves, depths):
    """The depth of every pixel in one photo. 0 where the photos aren't alike."""
    cv2.setNumThreads(1)  # several photos are worked on at once
    volume = compare_depths(grey, others, trusted, K, moves, depths)
    total = smooth_costs(1 - np.maximum(volume, 0), grey)
    best = total.argmin(axis=2)

    # The lowest point of a curve through the best cost and its two neighbours
    # gives an answer finer than the steps between guesses.
    middle = np.clip(best, 1, len(depths) - 2)
    before, at, after = [np.take_along_axis(total, (middle + k)[:, :, None], axis=2)[:, :, 0]
                         for k in (-1, 0, 1)]
    bend = before - 2 * at + after
    shift = np.where(bend > 1e-6, (before - after) / np.maximum(2 * bend, 1e-6), 0)
    position = middle + np.clip(shift, -1, 1)
    depth = 1 / np.interp(position, np.arange(len(depths)), 1 / depths)

    alike = np.take_along_axis(volume, best[:, :, None], axis=2)[:, :, 0]
    on_the_end = (best == 0) | (best == len(depths) - 1)  # the real depth may be outside
    good = (alike > LEAST_LIKENESS) & ~on_the_end & (trusted > 0)

    # Real surfaces make large patches of similar depth, and noise makes specks.
    steps = np.where(good, np.round(16 * position), -1).astype(np.int16)
    cv2.filterSpeckles(steps, -1, SMALLEST_PATCH, 16)
    return np.where((steps >= 0) & ~beside_nothing(steps < 0), depth, 0).astype(np.float32)


def fuse(maps, photos, K, Rs, ts, neighbours):
    """Keep the pixels that photos agree on. Returns the points and their colours."""
    K_inv = np.linalg.inv(K)
    height, width = next(iter(maps.values())).shape
    v, u = np.mgrid[:height, :width]
    rays = np.stack([u, v, np.ones_like(u)], axis=-1) @ K_inv.T
    used = {i: np.zeros((height, width), dtype=bool) for i in maps}
    points, colours = [], []
    for i, depth in maps.items():
        keep = (depth > 0) & ~used[i]
        X = (rays[keep] * depth[keep][:, None] - ts[i]) @ Rs[i]
        total, count = X.copy(), np.ones(len(X))
        seen_at = []
        for j in neighbours[i]:
            if j not in maps:
                continue
            there = X @ Rs[j].T + ts[j]
            z = there[:, 2]
            pixels = there @ K.T
            with np.errstate(divide="ignore", invalid="ignore"):
                a, b = np.nan_to_num(np.round(pixels[:, :2] / pixels[:, 2:]), nan=-1, posinf=-1, neginf=-1).T
            ok = (z > 0) & (a >= 0) & (a < width) & (b >= 0) & (b < height)
            a, b = np.where(ok, a, 0).astype(int), np.where(ok, b, 0).astype(int)
            z_there = maps[j][b, a]
            ok &= (z_there > 0) & (np.abs(z_there - z) < SAME_PLACE * z)
            total[ok] += (rays[b, a][ok] * z_there[ok][:, None] - ts[j]) @ Rs[j]
            count += ok
            seen_at.append((j, a, b, ok))
        # Two other photos must agree, or one if that's all there is.
        good = count > min(2, len(seen_at))
        good &= count > 1
        for j, a, b, ok in seen_at:  # don't add the same spot again from photo j
            used[j][b[ok & good], a[ok & good]] = True
        points.append((total[good] / count[good][:, None]))
        colours.append(photos[i][keep][good][:, ::-1])  # OpenCV stores blue, green, red
    return np.vstack(points), np.vstack(colours)


def fill_in(r, photos, K, reach=np.inf):
    """Turn combine.py's result into a dense cloud. photos have their lens corrected,
    and it's trusted up to `reach` pixels from the centre, as in photos.py.

    Returns the points, their colours, and the gap between neighbouring points.
    """
    placed = np.flatnonzero(r["placed"])
    small = {i: shrink(photos[i], K)[0] for i in placed}
    K = shrink(photos[placed[0]], K)[1]
    grey = {i: cv2.cvtColor(small[i], cv2.COLOR_BGR2GRAY).astype(np.float32) for i in placed}
    height, width = grey[placed[0]].shape
    v, u = np.mgrid[:height, :width]
    from_centre = np.hypot(u - K[0, 2], v - K[1, 2])
    trusted = (from_centre < reach * width / photos[placed[0]].shape[1]).astype(np.float32)
    neighbours = {i: choose_neighbours(r, i) for i in placed}

    jobs = {}
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        for i in placed:
            if neighbours[i]:
                moves = []
                for j in neighbours[i]:
                    R = r["Rs"][j] @ r["Rs"][i].T
                    moves.append((R, r["ts"][j] - R @ r["ts"][i]))
                jobs[i] = pool.submit(depth_map, grey[i], [grey[j] for j in neighbours[i]],
                                      trusted, K, moves, depth_guesses(r, i, neighbours[i], K))
        maps = {i: job.result() for i, job in jobs.items()}
    if not maps:
        return np.empty((0, 3)), np.empty((0, 3), np.uint8), 0.0
    points, colours = fuse(maps, small, K, r["Rs"], r["ts"], neighbours)
    gap = np.median([np.median(d[d > 0]) for d in maps.values() if (d > 0).any()] or [0]) / K[0, 0]
    return points, colours, gap
