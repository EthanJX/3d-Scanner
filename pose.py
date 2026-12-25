"""Find how the camera moved from E, and the 3D points from two photos.

Camera 1 is at the origin and not turned. Camera 2 is given by R and t.
"""

import numpy as np

from epipolar import pixels_to_rays


def triangulate(x1, x2, K, R, t):
    """Turn matching pixels (N×2 from each photo) into N×3 points.

    Each photo gives a line from the camera towards the point. The point is
    where the two lines cross, or as near as possible if they just miss.
    """
    rays1, rays2 = pixels_to_rays(x1, K), pixels_to_rays(x2, K)

    # P @ (x, y, z, 1) is the point as that camera sees it: R @ (x, y, z) + t.
    P1 = np.column_stack([np.eye(3), np.zeros(3)])
    P2 = np.column_stack([R, t])

    X = np.zeros((len(x1), 3))
    for i, ((a, b, _), (c, d, _)) in enumerate(zip(rays1, rays2)):
        # A ray (a, b, 1) means a = x/z and b = y/z in that camera's view.
        # So a*z - x = 0 and b*z - y = 0: two equations from each photo.
        A = np.array([a * P1[2] - P1[0],
                      b * P1[2] - P1[1],
                      c * P2[2] - P2[0],
                      d * P2[2] - P2[1]])
        x, y, z, w = np.linalg.svd(A)[2][-1]  # solve A X = 0, as in epipolar.py
        X[i] = x / w, y / w, z / w            # scale so the last number is 1
    return X


def four_cameras(E):
    """Return the four (R, t) pairs that fit E. Each t has length 1."""
    U, _, Vt = np.linalg.svd(E)
    # A rotation has determinant +1. If one of these has -1 it includes a
    # mirror flip, so change its sign. That's fine: E and -E mean the same.
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt

    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])  # a 90° turn
    Ra = U @ W @ Vt
    Rb = U @ W.T @ Vt
    t = U[:, 2]
    return [(Ra, t), (Ra, -t), (Rb, t), (Rb, -t)]


def in_front(X, R, t):
    """True for each point that has positive depth in both cameras."""
    depth1 = X[:, 2]
    depth2 = (X @ R.T + t)[:, 2]
    return (depth1 > 0) & (depth2 > 0)


def recover_pose(E, x1, x2, K):
    """Pick the camera with the most points in front. Returns R, t and the points.

    t has length 1, because photos alone can't show the true size of the scene.
    """
    best_count = -1
    for R, t in four_cameras(E):
        X = triangulate(x1, x2, K, R, t)
        count = in_front(X, R, t).sum()
        if count > best_count:
            best_count, best = count, (R, t, X)
    return best
