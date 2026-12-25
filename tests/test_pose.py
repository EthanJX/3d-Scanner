import numpy as np
import pytest

from camera import project
from pose import triangulate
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
