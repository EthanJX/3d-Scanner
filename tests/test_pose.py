import numpy as np
import pytest

from camera import project
from epipolar import eight_point
from pose import four_cameras, in_front, recover_pose, triangulate
from scene import K, R1, R2, make_points, t1, t2
from test_epipolar import CAMERAS


def test_one_point_worked_out_by_hand():
    # The point (1, 1, 4) lands at these pixels in the two scene.py cameras.
    X = triangulate(np.array([[520.0, 440.0]]), np.array([[420.0, 440.0]]), K, R2, t2)
    np.testing.assert_allclose(X, [[1, 1, 4]], atol=1e-8)


@pytest.mark.parametrize("R, t", CAMERAS)
def test_made_up_points_come_back(R, t):
    X = make_points()
    x1, x2 = project(K, R1, t1, X), project(K, R, t, X)
    np.testing.assert_allclose(triangulate(x1, x2, K, R, t), X, atol=1e-8)


@pytest.mark.parametrize("sign", [1, -1])  # E and -E mean the same camera
@pytest.mark.parametrize("R, t", CAMERAS)
def test_recovers_the_camera_and_points_apart_from_scale(R, t, sign):
    X = make_points()
    x1, x2 = project(K, R1, t1, X), project(K, R, t, X)
    E = sign * eight_point(x1, x2, K)
    R_found, t_found, X_found = recover_pose(E, x1, x2, K)

    size = np.linalg.norm(t)  # the true distance moved; ours is always 1
    np.testing.assert_allclose(R_found, R, atol=1e-8)
    np.testing.assert_allclose(t_found * size, t, atol=1e-8)
    np.testing.assert_allclose(X_found * size, X, atol=1e-8)


@pytest.mark.parametrize("R, t", CAMERAS)
def test_only_one_of_the_four_has_every_point_in_front(R, t):
    X = make_points()
    x1, x2 = project(K, R1, t1, X), project(K, R, t, X)
    cameras = four_cameras(eight_point(x1, x2, K))
    counts = [in_front(triangulate(x1, x2, K, R, t), R, t).sum() for R, t in cameras]
    assert sorted(counts) == [0, 0, 0, 100]
