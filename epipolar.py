"""The eight-point algorithm: how did the camera move between two photos?

A matching pair of rays x1 and x2 always satisfies x2ᵀ E x1 = 0. E is the 3×3
essential matrix, which holds the rotation and the direction of movement.
"""

import numpy as np


def pixels_to_rays(x, K):
    """Undo K: turn N×2 pixels into N×3 rays (a, b, 1)."""
    pixels = np.column_stack([x, np.ones(len(x))])
    return pixels @ np.linalg.inv(K).T


def normalise(rays):
    """Centre the points on 0 and scale them to an average distance of √2.

    Returns the new points and the 3×3 matrix T that made them.
    """
    centre = rays[:, :2].mean(axis=0)
    distances = np.linalg.norm(rays[:, :2] - centre, axis=1)
    s = np.sqrt(2) / distances.mean()
    T = np.array([[s, 0, -s * centre[0]],
                  [0, s, -s * centre[1]],
                  [0, 0, 1]])
    return rays @ T.T, T


def clean_up(E):
    """Give E the singular values 1, 1, 0, the pattern every true E has."""
    U, _, Vt = np.linalg.svd(E)
    return U @ np.diag([1.0, 1.0, 0.0]) @ Vt


def essential(R, t):
    """Build E from a known camera: E = [t]ₓ R, with t scaled to length 1."""
    tx, ty, tz = t / np.linalg.norm(t)
    return np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]]) @ R


def eight_point(x1, x2, K, clean=True):
    """Find E from at least 8 matching pixels (N×2 from each photo).

    Noise breaks the pattern of a true E, and clean=True puts it back. RANSAC
    uses clean=False while it is still comparing guesses.
    """
    if len(x1) < 8:
        raise ValueError("the eight-point algorithm needs at least 8 matches")

    p1, T1 = normalise(pixels_to_rays(x1, K))
    p2, T2 = normalise(pixels_to_rays(x2, K))

    # One row per match: [ca, cb, c, da, db, d, a, b, 1],
    # where p1 = (a, b, 1) and p2 = (c, d, 1).
    a, b = p1[:, 0], p1[:, 1]
    c, d = p2[:, 0], p2[:, 1]
    A = np.column_stack([c * a, c * b, c, d * a, d * b, d, a, b, np.ones(len(a))])

    # Solve A e = 0: the last row of Vt goes with the smallest singular value.
    # U isn't needed, and full_matrices would make it N×N: 4 GB for 24,000 matches.
    Vt = np.linalg.svd(A, full_matrices=len(A) < 9)[2]
    E = Vt[-1].reshape(3, 3)

    # Undo the normalising: p2ᵀ E p1 is the same as x2ᵀ (T2ᵀ E T1) x1.
    E = T2.T @ E @ T1
    return clean_up(E) if clean else E
