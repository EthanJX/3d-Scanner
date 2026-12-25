"""RANSAC: find E even when many of the matches are wrong."""

import numpy as np

from epipolar import clean_up, eight_point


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
    """Return the E that the matches agree with best, and which ones agree.

    Each round fits E to 8 random matches, then scores it on all of them. A
    perfect match scores 1, falling to 0 at `threshold` pixels away. Just
    counting them would let an E that bends to suit a few wrong matches beat
    the true one. The winner is then refitted to every match that agrees,
    which averages out the noise.

    E is only cleaned up at the very end. With 8 noisy matches the clean-up
    moves E so far that even correct matches stop agreeing with it.
    """
    rng = np.random.default_rng(seed)
    best_E, best_score = None, -1.0
    for _ in range(rounds):
        sample = rng.choice(len(x1), size=8, replace=False)
        E = eight_point(x1[sample], x2[sample], K, clean=False)
        distances = line_distances(E, x1, x2, K)
        score = np.maximum(0, 1 - distances / threshold).sum()
        if score > best_score:
            best_E, best_score = E, score

    # Refit to all the matches that agree, for as long as more of them agree.
    best_agree = line_distances(best_E, x1, x2, K) < threshold
    while True:
        E = eight_point(x1[best_agree], x2[best_agree], K, clean=False)
        agree = line_distances(E, x1, x2, K) < threshold
        if agree.sum() <= best_agree.sum():
            break
        best_E, best_agree = E, agree
    return clean_up(best_E), best_agree
