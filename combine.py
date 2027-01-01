"""Combine many photos into one 3D model.

    python combine.py          # all 11 castle photos, compared with COLMAP
    python combine.py --mine   # all of my own photos

Start from the best pair, as in reconstruct.py. Then add the other photos one
at a time: the 3D points we already have show where each new camera was.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from adjust import adjust_all, many_errors
from bundle import average_miss, refine
from calibrate import list_photos
from camera import project
from epipolar import essential, pixels_to_rays
from photos import (MY_PHOTO_DIR, PHOTO_DIR, blurry, lens_settings, load_and_find, match_features,
                    two_nearest, warn_blurry)
from pose import recover_pose
from ransac import line_distances, ransac
from reconstruct import colmap_movement, direction_error, rotation_error, typical_angle

NEIGHBOURS = 5    # match each photo with the next five, so a blurry one can be skipped
LOOKALIKES = 6    # and with up to six others that seem to show the same things
LEAST_SHARED = 0.08  # which means at least 8% of its spots look familiar
FEWEST = 30       # fewer agreeing matches or points than this could be luck
STRONG = 100      # agreeing matches that make a pair of photos safe to rely on
FEW = 10          # known points that must agree on how long a step was
MOST_MISS = 4.0   # pixels, as in bundle.py
ROUGHLY = 1e-3    # while adding photos, stop fine-tuning when a step gains under 0.1%
LEAST_ANGLE = 1.5  # degrees between a point's cameras, or its depth is a guess


def match_pair(x1, d1, x2, d2, K):
    """Match two photos. Returns all the matches, and which agree in RANSAC."""
    cv2.setNumThreads(2)
    i1, i2 = match_features(d1, d2)
    if len(i1) < FEWEST:
        return i1, i2, None, np.zeros(len(i1), dtype=bool)
    E, agree = ransac(x1[i1], x2[i2], K, max_rounds=5000)
    return i1, i2, E, agree


def quick_look(some, descriptors):
    """For each photo's few spots, the share with a clear match in another photo."""
    if len(descriptors) < 2:
        return np.zeros(len(some))
    _, best, second, _ = two_nearest(np.vstack(some), descriptors)
    owner = np.repeat(np.arange(len(some)), [len(s) for s in some])
    clear = np.bincount(owner, best < 0.8 * second, minlength=len(some))
    return clear / np.maximum(1, [len(s) for s in some])


def choose_pairs(features):
    """Which pairs of photos to match.

    Matching every pair properly would take too long. So look for 500 spots
    from each photo in all the others, and pick the photos where the most turn
    up. This finds the way back to the start after walking all the way round,
    and it doesn't matter what order the photos are in.

    Photos taken one after another are always matched, even if few spots turn
    up. The last few count as next to the first few, in case it was a circle.
    """
    count = len(features)
    rng = np.random.default_rng(0)
    some = [d[rng.permutation(len(d))[:500]] for _, d in features]
    pairs = {(a, b) for a, b in combinations(range(count), 2)
             if min(b - a, count - (b - a)) <= NEIGHBOURS}
    with ThreadPoolExecutor(4) as pool:
        looks = list(pool.map(lambda photo: quick_look(some, photo[1]), features))
    for b, shared in enumerate(looks):
        shared[b] = 0
        for a in np.argsort(-shared)[:LOOKALIKES]:
            if shared[a] >= LEAST_SHARED:
                pairs.add((min(a, b), max(a, b)))
    return sorted((int(a), int(b)) for a, b in pairs)


def match_all(features, K):
    """Match the photos that overlap. Returns {(a, b): match_pair's answer}."""
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        pairs = choose_pairs(features)
        jobs = [pool.submit(match_pair, *features[a], *features[b], K) for a, b in pairs]
        found = [job.result() for job in jobs]
    return {pair: f for pair, f in zip(pairs, found) if f[3].sum() >= FEWEST}


def link_tracks(links, sizes):
    """Join matches into tracks: one real spot, seen in several photos.

    links is {(a, b): (indices in a, indices in b)}, and sizes is how many
    features each photo has. If 1 matches 2 and 2 matches 3, all three are the
    same spot. Returns the photo, feature and track number of every sighting.
    """
    starts = np.concatenate([[0], np.cumsum(sizes)])  # give every feature its own number
    parent = np.arange(starts[-1])

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (a, b), (i1, i2) in links.items():
        for i, j in zip(i1 + starts[a], i2 + starts[b]):
            parent[root(i)] = root(j)

    roots = np.array([root(i) for i in range(len(parent))])
    _, track, size = np.unique(roots, return_inverse=True, return_counts=True)
    photo = np.repeat(np.arange(len(sizes)), sizes)
    feature = np.arange(len(parent)) - starts[photo]

    # One spot can't be in two places in the same photo, so a track that says
    # so contains a wrong match. Drop it, and features that matched nothing.
    _, where, count = np.unique(np.column_stack([track, photo]), axis=0,
                                return_inverse=True, return_counts=True)
    bad = np.zeros(len(size), dtype=bool)
    bad[track[count[where.ravel()] > 1]] = True
    keep = (size[track] > 1) & ~bad[track]
    return photo[keep], feature[keep], np.unique(track[keep], return_inverse=True)[1]


def triangulate_many(Rs, ts, rays, photo, point, count):
    """triangulate from pose.py, for points seen by any number of cameras."""
    P = np.concatenate([Rs, ts[:, :, None]], axis=2)[photo]
    a, b = rays[:, 0, None], rays[:, 1, None]
    rows = np.stack([a * P[:, 2] - P[:, 0], b * P[:, 2] - P[:, 1]], axis=1)
    # The last row of Vt for A is the first eigenvector of AᵀA, and AᵀA can be
    # added up one sighting at a time.
    AtA = np.zeros((count, 4, 4))
    np.add.at(AtA, point, rows.transpose(0, 2, 1) @ rows)
    X = np.linalg.eigh(AtA)[1][:, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        return X[:, :3] / X[:, 3:]


def widest_angle(X, Rs, ts, photo, point):
    """For each point, the widest angle between two cameras' lines to it."""
    centres = -np.einsum("nji,nj->ni", Rs, ts)
    lines = centres[photo] - X[point]
    lines /= np.linalg.norm(lines, axis=1, keepdims=True)
    lines = lines[np.argsort(point, kind="stable")]  # so each point's lines are together
    count = np.bincount(point, minlength=len(X))
    starts = np.cumsum(count) - count
    smallest = np.ones(len(X))  # the cosine, which is smallest for the widest angle
    for k in np.unique(count[count > 1]):  # all the points that k cameras saw
        these = np.flatnonzero(count == k)
        a = lines[starts[these, None] + np.arange(k)]
        smallest[these] = (a @ a.transpose(0, 2, 1)).min(axis=(1, 2))
    return np.degrees(np.arccos(np.clip(smallest, -1, 1)))


def place_camera(X, x, K, R, seed=0):
    """Find a camera from 3D points X and the pixels x where it saw them.

    R is a first guess at its turn. That leaves only its position t, and each
    point gives two equations for it. So try 2 random points at a time, keep
    the t that most points agree with, then fine-tune R and t together.
    Returns R, t and which points agree.
    """
    a, b, _ = pixels_to_rays(x, K).T
    turned = X @ R.T
    # (turned + t) must point along (a, b, 1): tx - a*tz = a*turned_z - turned_x.
    one, zero = np.ones(len(a)), np.zeros(len(a))
    A = np.stack([np.column_stack([one, zero, -a]), np.column_stack([zero, one, -b])], axis=1)
    goal = np.column_stack([a * turned[:, 2] - turned[:, 0], b * turned[:, 2] - turned[:, 1]])

    def misses(R, t):
        depth = (X @ R.T + t)[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            miss = np.linalg.norm(project(K, R, t, X) - x, axis=1)
        return np.where(depth > 0, miss, np.inf)

    rng = np.random.default_rng(seed)
    loose = 5 * MOST_MISS  # the first guess at R is rough
    best_score, best_t = 0, None
    for _ in range(300):
        i = rng.choice(len(X), 2, replace=False)
        t = np.linalg.lstsq(A[i].reshape(4, 3), goal[i].ravel(), rcond=None)[0]
        score = np.maximum(0, 1 - misses(R, t) / loose).sum()
        if score > best_score:
            best_score, best_t = score, t
    if best_t is None:
        return R, np.zeros(3), np.zeros(len(X), dtype=bool)

    t = best_t
    for limit in (loose, 2 * MOST_MISS, MOST_MISS, MOST_MISS):
        agree = misses(R, t) < limit
        if agree.sum() < FEWEST:
            break

        def errors(step):
            turn = Rotation.from_rotvec(step[:3]).as_matrix()
            return (project(K, turn @ R, step[3:], X[agree]) - x[agree]).ravel()

        step = least_squares(errors, [0, 0, 0, *t], loss="soft_l1", x_scale="jac").x
        R, t = Rotation.from_rotvec(step[:3]).as_matrix() @ R, step[3:]
    return R, t, misses(R, t) < MOST_MISS


def step_length(X, x, K, R, t, direction):
    """How far to go along `direction` from t, so 3D points X land on the pixels x.

    Each point gives its own answer. Keep the one that most points agree with.
    Returns the length and which points agree.
    """
    a, b, _ = pixels_to_rays(x, K).T
    seen = X @ R.T + t
    # (seen + length * direction) must point along (a, b, 1), as in place_camera.
    along = np.column_stack([direction[0] - a * direction[2], direction[1] - b * direction[2]])
    goal = np.column_stack([a * seen[:, 2] - seen[:, 0], b * seen[:, 2] - seen[:, 1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        lengths = (along * goal).sum(axis=1) / (along**2).sum(axis=1)
    best_length, best_agree = 0.0, np.zeros(len(X), dtype=bool)
    for length in lengths[np.isfinite(lengths) & (lengths > 0)]:
        moved = t + length * direction
        with np.errstate(divide="ignore", invalid="ignore"):
            miss = np.linalg.norm(project(K, R, moved, X) - x, axis=1)
        agree = (miss < MOST_MISS) & ((X @ R.T + moved)[:, 2] > 0)
        if agree.sum() > best_agree.sum():
            best_length, best_agree = length, agree
    return best_length, best_agree


class Model:
    """The cameras placed so far, and the 3D points they give."""

    def __init__(self, features, K, matches):
        self.K, self.matches = K, matches
        self.pixels = [x for x, _ in features]
        self.M = len(features)
        self.Rs, self.ts = np.tile(np.eye(3), (self.M, 1, 1)), np.zeros((self.M, 3))
        self.placed = np.zeros(self.M, dtype=bool)
        self.dropped = np.zeros(self.M, dtype=bool)
        self.moves = {}  # the movement between two photos, once worked out
        self.use_tracks({pair: (i1[ok], i2[ok]) for pair, (i1, i2, _, ok) in matches.items()})

    def use_tracks(self, links):
        self.photo, self.feature, self.track = link_tracks(links, [len(x) for x in self.pixels])
        self.x = np.array([self.pixels[p][f] for p, f in zip(self.photo, self.feature)])
        self.rays = pixels_to_rays(self.x, self.K)
        self.X = np.full((self.track.max() + 1, 3), np.nan)

    def movement(self, a, b):
        """R and t from photo a to photo b, from their matches alone."""
        if (a, b) not in self.moves:
            i1, i2, E, ok = self.matches[a, b]
            some = np.flatnonzero(ok)[::max(1, ok.sum() // 500)]  # 500 are plenty
            R, t, X = recover_pose(E, self.pixels[a][i1[some]], self.pixels[b][i2[some]], self.K)
            self.moves[a, b] = R, t, typical_angle(X, R, t)
        return self.moves[a, b]

    def start(self):
        """Place the first two cameras: many matches, and not too close together."""
        def quality(pair):
            return self.matches[pair][3].sum() * min(1, self.movement(*pair)[2] / 8)
        a, b = max(self.matches, key=quality)
        i1, i2, _, ok = self.matches[a, b]
        R, t, _ = self.movement(a, b)
        R, t, _, _ = refine(self.pixels[a][i1], self.pixels[b][i2], self.K, R, t, ok)
        self.first, self.second = a, b
        self.Rs[b], self.ts[b] = R, t
        self.placed[[a, b]] = True
        self.adjust()

    def good_sightings(self):
        """Sightings by a placed camera that agree with their 3D point."""
        good = self.placed[self.photo] & np.isfinite(self.X[self.track]).all(axis=1)
        errors, seen = many_errors(self.Rs, self.ts, self.X, self.K, self.photo, self.track, self.x)
        good &= (seen[:, 2] > 0) & (np.linalg.norm(errors, axis=1) < MOST_MISS)
        # A point needs two cameras, seen from different enough directions.
        good &= (np.bincount(self.track[good], minlength=len(self.X)) >= 2)[self.track]
        angle = widest_angle(self.X, self.Rs, self.ts, self.photo[good], self.track[good])
        return good & (angle >= LEAST_ANGLE)[self.track]

    def adjust(self, enough=1e-6):
        """Find the points, fine-tune everything, and repeat once without the bad ones."""
        for _ in range(2):
            use = self.placed[self.photo]
            fresh = triangulate_many(self.Rs, self.ts, self.rays[use], self.photo[use],
                                     self.track[use], len(self.X))
            fresh[np.bincount(self.track[use], minlength=len(self.X)) < 2] = np.nan
            # Keep points that already work: a new wrong sighting could spoil them.
            missing = ~np.isfinite(self.X).all(axis=1)
            self.X[missing] = fresh[missing]
            good = self.good_sightings()
            # A camera that hardly any points agree with must be in the wrong place.
            lost = self.placed & (np.bincount(self.photo[good], minlength=self.M) < FEWEST)
            if lost[[self.first, self.second]].any():
                raise ValueError("Too few 3D points. Step further sideways between photos.")
            if lost.any():
                self.placed &= ~lost
                self.dropped |= lost
                good = self.good_sightings()
            used, point = np.unique(self.track[good], return_inverse=True)
            cameras = np.flatnonzero(self.placed)
            number = np.cumsum(self.placed) - 1
            Rs, ts, X = adjust_all(self.Rs[cameras], self.ts[cameras], self.X[used], self.K,
                                   number[self.photo[good]], point, self.x[good],
                                   fixed=number[self.first], enough=enough)
            size = np.linalg.norm(ts[number[self.second]])  # photos can't show the true size
            self.Rs[cameras], self.ts[cameras] = Rs, ts / size
            self.X[:] = np.nan
            self.X[used] = X / size

    def add_photo(self):
        """Place the photo that sees the most known points. False if none fit."""
        good = self.good_sightings()
        known = np.zeros(len(self.X), dtype=bool)
        known[self.track[good]] = True
        sees = np.bincount(self.photo[known[self.track]], minlength=self.M)
        sees[self.placed | self.dropped] = 0
        for new in np.argsort(-sees):
            if sees[new] < FEWEST:
                break
            here = (self.photo == new) & known[self.track]
            X, x = self.X[self.track[here]], self.x[here]
            best = None
            for old in np.flatnonzero(self.placed):
                # The matches with a placed photo give a first guess at the turn.
                if (old, new) in self.matches:
                    guess = self.movement(old, new)[0] @ self.Rs[old]
                elif (new, old) in self.matches:
                    guess = self.movement(new, old)[0].T @ self.Rs[old]
                else:
                    continue
                R, t, agree = place_camera(X, x, self.K, guess)
                if best is None or agree.sum() > best[2].sum():
                    best = R, t, agree
            if best is not None and best[2].sum() >= FEWEST:
                self.Rs[new], self.ts[new] = best[:2]
                self.placed[new] = True
                return True
        return self.add_from_one_photo(known, sees)

    def add_from_one_photo(self, known, sees):
        """Place a photo that sees few known points, but matches a placed one well.

        This happens after a big turn. The matches between the two photos give
        the turn and the direction moved. Only the length of the step is left,
        and that's one number, so a few known points are enough to find it.
        """
        for a, b in sorted(self.matches, key=lambda pair: -self.matches[pair][3].sum()):
            i1, i2, _, ok = self.matches[a, b]
            if ok.sum() < STRONG:
                return False
            old, new = (a, b) if self.placed[a] else (b, a)
            if self.placed[new] or not self.placed[old] or self.dropped[new] or sees[new] < FEW:
                continue
            R, t, _ = self.movement(a, b)
            R, t, _, _ = refine(self.pixels[a][i1], self.pixels[b][i2], self.K, R, t, ok)
            if old == b:  # that was the movement from new to old, so turn it round
                R, t = R.T, -R.T @ t
            here = (self.photo == new) & known[self.track]
            turn, start = R @ self.Rs[old], R @ self.ts[old]
            length, agree = step_length(self.X[self.track[here]], self.x[here], self.K, turn, start, t)
            if agree.sum() >= max(FEW, len(agree) / 2):
                self.Rs[new], self.ts[new] = turn, start + length * t
                self.placed[new] = True
                return True
        return False

    def choose_matches_again(self):
        """The finished cameras judge matches better than RANSAC's rough guess."""
        links = {}
        for (a, b), (i1, i2, _, _) in self.matches.items():
            if self.placed[a] and self.placed[b]:
                R = self.Rs[b] @ self.Rs[a].T
                E = essential(R, self.ts[b] - R @ self.ts[a])
                ok = line_distances(E, self.pixels[a][i1], self.pixels[b][i2], self.K) < 1
                links[a, b] = i1[ok], i2[ok]
        self.use_tracks(links)


def combine(features, K):
    """Build one model from several photos' features (pixels, descriptors)."""
    matches = match_all(features, K)
    if not matches:
        raise ValueError("Too few matches. Choose photos that share more of the scene.")
    model = Model(features, K, matches)
    model.start()
    while model.add_photo():
        model.adjust(enough=ROUGHLY)  # the careful ones at the end put this right
    model.choose_matches_again()
    model.adjust()

    good = model.good_sightings()
    used, point = np.unique(model.track[good], return_inverse=True)
    photo, x = model.photo[good], model.x[good]
    errors, _ = many_errors(model.Rs, model.ts, model.X[used], K, photo, point, x)
    return {"Rs": model.Rs, "ts": model.ts, "placed": model.placed, "X": model.X[used],
            "photo": photo, "point": point, "x": x, "miss": average_miss(errors),
            "first": model.first}


def main():
    mine = "--mine" in sys.argv[1:]
    names = list_photos(MY_PHOTO_DIR if mine else PHOTO_DIR)
    if len(names) < 2:
        raise ValueError("Need at least two photos.")
    K, _ = lens_settings(mine)
    found = [load_and_find(name, mine) for name in names]
    warn_blurry(names, blurry([photo for photo, *_ in found]))
    r = combine([features for _, *features in found], K)
    print(f"{r['placed'].sum()} of {len(names)} photos, {len(r['X'])} 3D points, "
          f"average miss {r['miss']:.2f} pixels")
    for name in np.array(names)[~r["placed"]]:
        print(f"Left out {name}: it doesn't share enough with the others")
    if mine:
        return
    print("\n| Photos | Rotation error | Direction error |\n|---|---|---|")
    for a in range(len(names) - 1):
        if r["placed"][a] and r["placed"][a + 1]:
            R = r["Rs"][a + 1] @ r["Rs"][a].T
            t = r["ts"][a + 1] - R @ r["ts"][a]
            R_colmap, t_colmap = colmap_movement(names[a], names[a + 1])
            print(f"| {names[a][4:8]} and {names[a + 1][4:8]} | {rotation_error(R, R_colmap):.2f}° "
                  f"| {direction_error(t, t_colmap):.2f}° |")


if __name__ == "__main__":
    try:
        main()
    except ValueError as problem:
        sys.exit(str(problem))
