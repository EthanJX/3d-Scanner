import numpy as np

from camera import project
from scene import K, R1, R2, make_points, t1, t2


def test_points_are_in_range():
    X = make_points()
    assert X.shape == (100, 3)
    assert np.all(X >= [-1, -1, 4]) and np.all(X <= [1, 1, 8])


def test_near_points_shift_left_more_than_far_ones():
    X = np.array([[0.3, -0.2, 4.0], [0.3, -0.2, 8.0]])  # same x and y, depths 4 and 8
    shift = project(K, R2, t2, X) - project(K, R1, t1, X)
    np.testing.assert_allclose(shift, [[-100, 0], [-50, 0]], atol=1e-9)
