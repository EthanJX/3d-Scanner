"""Find 3D points from two photos, once we know how the camera moved.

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
