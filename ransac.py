"""RANSAC: find E even when many of the matches are wrong."""

import numpy as np

from epipolar import eight_point


def line_distances(E, x1, x2, K):
    """How far, in pixels, each match is from agreeing with E.

    A pixel in photo 1 gives a line in photo 2 that its match must lie on.
    This is the distance from the matching pixel to that line.
    """
    ones = np.ones(len(x1))
    pixels1, pixels2 = np.column_stack([x1, ones]), np.column_stack([x2, ones])
    K_inv = np.linalg.inv(K)
    F = K_inv.T @ E @ K_inv  # the same rule as E, but for pixels instead of rays
    lines = pixels1 @ F.T    # one line per match: p*u + q*v + r = 0
    p, q = lines[:, 0], lines[:, 1]
    return np.abs(np.sum(pixels2 * lines, axis=1)) / np.sqrt(p**2 + q**2)


def ransac(x1, x2, K, rounds=500, threshold=1.0, seed=0):
    """Return the E that the most matches agree with, and which ones agree.

    Each round fits E to 8 random matches, then counts how many of all the
    matches are within `threshold` pixels of agreeing with it.
    """
    rng = np.random.default_rng(seed)
    best_E, best_agree = None, np.zeros(len(x1), dtype=bool)
    for _ in range(rounds):
        sample = rng.choice(len(x1), size=8, replace=False)
        E = eight_point(x1[sample], x2[sample], K)
        agree = line_distances(E, x1, x2, K) < threshold
        if agree.sum() > best_agree.sum():
            best_E, best_agree = E, agree
    return best_E, best_agree
