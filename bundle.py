"""Bundle adjustment: fine-tune the camera and all the 3D points together."""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from camera import project
from epipolar import essential
from pose import in_front, triangulate
from ransac import line_distances


def pixel_errors(X, x1, x2, K, R, t):
    """How far each 3D point lands from where the photos saw it.

    Returns N×4: across and down in photo 1, then across and down in photo 2.
    """
    miss1 = project(K, np.eye(3), np.zeros(3), X) - x1
    miss2 = project(K, R, t, X) - x2
    return np.hstack([miss1, miss2])


def average_miss(errors):
    """The RMS distance in pixels: square, take the mean, then square root."""
    distances_squared = (errors.reshape(-1, 2) ** 2).sum(axis=1)
    return np.sqrt(distances_squared.mean())


def bundle_adjust(X, x1, x2, K, R, t):
    """Move camera 2 and the points to shrink the errors. Returns R, t and X.

    Camera 1 stays still and t keeps length 1. Otherwise the whole scene could
    move or grow without changing the photos.

    Drop any points behind a camera first (see in_front in pose.py). They come
    from wrong matches, and the solver can't move them through the camera.
    """
    if not in_front(X, R, t).all():
        raise ValueError("every point must be in front of both cameras")
    n = len(X)

    # SciPy wants one long list of numbers: 3 for the rotation (a rotation
    # vector), 3 for t, then x, y, z for every point.
    def pack(R, t, X):
        return np.concatenate([Rotation.from_matrix(R).as_rotvec(), t, X.ravel()])

    def unpack(numbers):
        R = Rotation.from_rotvec(numbers[:3]).as_matrix()
        t = numbers[3:6] / np.linalg.norm(numbers[3:6])
        return R, t, numbers[6:].reshape(n, 3)

    def errors(numbers):
        R, t, X = unpack(numbers)
        return pixel_errors(X, x1, x2, K, R, t).ravel()

    # Tell SciPy which numbers affect which errors, so it can skip the rest:
    # a point only affects its own 4 errors, and camera 2 only affects photo 2.
    affects = lil_matrix((4 * n, 6 + 3 * n), dtype=int)
    for i in range(n):
        affects[4 * i:4 * i + 4, 6 + 3 * i:9 + 3 * i] = 1
        affects[4 * i + 2:4 * i + 4, :6] = 1

    # Squaring makes one big miss count more than hundreds of small ones, so a
    # few wrong matches could drag the camera away. "soft_l1" squares misses
    # under about a pixel, but counts bigger ones by their plain size.
    result = least_squares(errors, pack(R, t, X), jac_sparsity=affects,
                           x_scale="jac", loss="soft_l1", max_nfev=50)
    return unpack(result.x)


def refine(x1, x2, K, R, t, agree, threshold=1.0):
    """Bundle adjust, choose the matches again, and repeat while more agree.

    RANSAC chose the matches using a rough camera, so it threw away some good
    ones. The adjusted camera is a better judge. x1 and x2 are all the matches,
    and agree marks the ones RANSAC kept.

    It also let in a few wrong ones, which can pull the camera off. No 3D point
    fits those in both photos, so any that still miss by over 4 pixels after
    adjusting are dropped, and the rest are adjusted again.

    Returns R, t, the 3D points, and which match each point came from.
    """
    while True:
        used = np.flatnonzero(agree)
        X = triangulate(x1[used], x2[used], K, R, t)
        ok = in_front(X, R, t)
        while True:
            used = used[ok]
            R, t, X = bundle_adjust(X[ok], x1[used], x2[used], K, R, t)
            miss = np.abs(pixel_errors(X, x1[used], x2[used], K, R, t)).max(axis=1)
            ok = in_front(X, R, t) & (miss < 4 * threshold)
            if ok.all():
                break
        agree_now = line_distances(essential(R, t), x1, x2, K) < threshold
        if agree_now.sum() <= agree.sum():
            return R, t, X, used
        agree = agree_now
