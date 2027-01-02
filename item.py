"""Cut away the floor, so that only the item standing on it is left.

1. When you walk round an item, every photo looks at the same spot. Find it.
2. Find the floor (or table): the flat surface near that spot with the most
   points on it. This is RANSAC again, with a plane instead of a camera movement.
3. Keep the large pieces that stand on it, near that spot.

Photos of a building or a garden have no single item, so those are left alone.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROUNDS = 1000
SAMPLE = 20_000       # enough points to find the floor with, out of millions
THICKNESS = 0.01      # points this close to a flat surface are on it
MOST_ASTRAY = 0.2     # how far past the spot the photos may look
TALL = 0.03           # bumps lower than this are the floor not being quite flat
LEAST_FLOOR = 0.2     # the share of the points that must be on the floor
CELL = 0.01           # points in touching boxes of this size are in one piece
SMALL_PIECE = 0.1     # drop pieces under a tenth the size of the largest
MIDDLE = 0.5          # the item is within this distance of the spot
SIDES, LEAST_SIDES = 12, 9  # the floor must show on 9 of 12 sides of the item
# Distances here are shares of the distance from the cameras to the spot, because
# photos alone can't show real size.


def looked_at(centres, directions):
    """The spot closest to where every camera was pointing.

    Each camera looks along a line. Taking away the part of a step that runs
    along the line leaves how far it is from the line, and least squares makes
    that as small as possible for all the lines at once.
    """
    across = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    spot = np.linalg.lstsq(across.sum(axis=0), np.einsum("nij,nj->i", across, centres), rcond=None)[0]
    return spot, np.linalg.norm(np.einsum("nij,nj->ni", across, spot - centres), axis=1)


def find_floor(X, centres, seed=0):
    """The flat surface with the most points on it, and every camera above it.

    Returns the direction that's up and the floor's height, so that
    X @ up - height is each point's height above the floor. None if there isn't one.
    """
    rng = np.random.default_rng(seed)
    best, most = None, 0
    for _ in range(ROUNDS):
        a, b, c = X[rng.choice(len(X), 3, replace=False)]  # three points make a plane
        up = np.cross(b - a, c - a)
        if np.linalg.norm(up) < 1e-12:
            continue  # they were in a line
        up /= np.linalg.norm(up)
        cameras = (centres - a) @ up
        if cameras[0] < 0:
            up, cameras = -up, -cameras
        on_it = np.abs((X - a) @ up) < THICKNESS
        if cameras.min() > THICKNESS and on_it.sum() > most:
            best, most = on_it, on_it.sum()
    if best is None:
        return None
    for _ in range(5):  # refit to all the points on it, which averages out the noise
        middle = X[best].mean(axis=0)
        up = np.linalg.svd(X[best] - middle, full_matrices=False)[2][2]  # the thinnest direction
        up *= np.sign((centres - middle).mean(axis=0) @ up)
        best = np.abs((X - middle) @ up) < THICKNESS
    return up, middle @ up


def pieces(X):
    """Which piece each point is in. Points in touching boxes are in the same one."""
    boxes, box = np.unique(np.floor(X / CELL).astype(np.int64), axis=0, return_inverse=True)
    box = box.ravel()
    boxes -= boxes.min(axis=0) - 1
    _, wide, deep = boxes.max(axis=0) + 2
    counting = np.array([wide * deep, deep, 1])
    number = boxes @ counting  # one number for each box. np.unique sorted them, so this goes up
    a, b = [], []
    for step in np.ndindex(3, 3, 3):  # the 26 boxes around each one, and itself
        beside = number + (np.array(step) - 1) @ counting
        place = np.minimum(np.searchsorted(number, beside), len(number) - 1)
        there = number[place] == beside
        a.append(np.flatnonzero(there))
        b.append(place[there])
    a, b = np.concatenate(a), np.concatenate(b)
    links = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(number), len(number)))
    return connected_components(links, directed=False)[1][box]


def where_tall(seen_from_above, height):
    """True for points with something tall at the same spot, or right beside it.

    This drops low bumps in the floor, but keeps the bottom edge of the item.
    """
    square = np.floor(seen_from_above / CELL).astype(int)
    square -= square.min(axis=0) - 1  # leave an empty edge all the way round
    tall = np.zeros(square.max(axis=0) + 2, dtype=bool)
    tall[tuple(square[height > TALL].T)] = True
    beside = [np.roll(tall, (down, across), axis=(0, 1)) for down in (-1, 0, 1) for across in (-1, 0, 1)]
    return np.any(beside, axis=0)[tuple(square.T)]


def sides_with_floor(item, floor):
    """On how many sides the floor carries on past the item. Both are seen from above."""
    middle = np.median(item, axis=0)
    size = np.percentile(np.linalg.norm(item - middle, axis=1), 90)
    past = (floor - middle)[np.linalg.norm(floor - middle, axis=1) > size]
    turn = np.arctan2(past[:, 1], past[:, 0]) / (2 * np.pi) % 1
    return np.sum(np.bincount((turn * SIDES).astype(int) % SIDES, minlength=SIDES) > 0.001 * len(floor))


def find_item(X, Rs, ts):
    """True for each point that's on the item, or None if there's no clear item."""
    count = len(X)
    centres = -np.einsum("nji,nj->ni", Rs, ts)
    spot, astray = looked_at(centres, Rs[:, 2])
    far = np.median(np.linalg.norm(centres - spot, axis=1))
    in_front = np.sum((spot - centres) * Rs[:, 2], axis=1) > 0
    if not in_front.all() or np.median(astray) > MOST_ASTRAY * far:
        return None  # the photos don't all look at one thing

    # From here on, the spot is at 0 and the cameras are about 1 away from it.
    X, centres = (X - spot) / far, (centres - spot) / far
    near = np.flatnonzero(np.linalg.norm(X, axis=1) < 1)
    if len(near) < 1000:
        return None
    X = X[near]
    some = np.random.default_rng(0).choice(len(X), min(SAMPLE, len(X)), replace=False)
    floor = find_floor(X[some], centres)
    if floor is None:
        return None
    up, level = floor
    height = X @ up - level
    on_floor = np.abs(height) < THICKNESS
    if on_floor.mean() < LEAST_FLOOR:
        return None

    right = np.cross(up, Rs[0, 2])
    right /= np.linalg.norm(right)
    from_above = X @ np.array([right, np.cross(up, right)]).T
    maybe = np.flatnonzero((height > THICKNESS) & (np.linalg.norm(from_above, axis=1) < MIDDLE))
    if not len(maybe):
        return None
    maybe = maybe[where_tall(from_above[maybe], height[maybe])]
    if not len(maybe):
        return None
    piece = pieces(X[maybe])
    sizes = np.bincount(piece)
    kept = maybe[sizes[piece] > SMALL_PIECE * sizes.max()]
    if sides_with_floor(from_above[kept], from_above[on_floor]) < LEAST_SIDES:
        return None  # a wall, or the ground in front of a building
    item = np.zeros(count, dtype=bool)
    item[near[kept]] = True
    return item
