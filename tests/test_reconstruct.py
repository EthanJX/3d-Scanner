import numpy as np
import pytest

from reconstruct import colmap_movement, direction_error, rotation_error


def turn(degrees):
    a = np.radians(degrees)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def test_rotation_error():
    assert rotation_error(turn(10), turn(13)) == pytest.approx(3)
    assert rotation_error(turn(180), turn(0)) == pytest.approx(180)


def test_direction_error_ignores_length_but_not_sign():
    right, down = np.array([1.0, 0, 0]), np.array([0, 5.0, 0])
    assert direction_error(right, 3 * right) == pytest.approx(0)
    assert direction_error(right, down) == pytest.approx(90)
    assert direction_error(right, -right) == pytest.approx(180)


def test_colmap_movement_there_and_back_cancels_out():
    R, t = colmap_movement("100_7100.JPG", "100_7101.JPG")
    R_back, t_back = colmap_movement("100_7101.JPG", "100_7100.JPG")
    np.testing.assert_allclose(R_back @ R, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(R_back @ t + t_back, 0, atol=1e-12)
