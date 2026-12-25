import numpy as np
import pytest

from camera import project
from epipolar import eight_point, pixels_to_rays
from scene import K, R1, R2, make_points, t1, t2

# A second camera that turns 10° to the side as well as moving.
ANGLE = np.radians(10)
R_TURNED = np.array([[np.cos(ANGLE), 0, np.sin(ANGLE)],
                     [0, 1, 0],
                     [-np.sin(ANGLE), 0, np.cos(ANGLE)]])
T_TURNED = -R_TURNED @ np.array([0.8, 0.1, -0.2])

CAMERAS = [(R2, t2), (R_TURNED, T_TURNED)]


@pytest.mark.parametrize("R, t", CAMERAS)
def test_every_match_fits_E(R, t):
    X = make_points()
    x1, x2 = project(K, R1, t1, X), project(K, R, t, X)
    E = eight_point(x1, x2, K)
    rays1, rays2 = pixels_to_rays(x1, K), pixels_to_rays(x2, K)
    errors = np.sum(rays2 * (rays1 @ E.T), axis=1)  # x2ᵀ E x1 for each match
    assert np.abs(errors).max() < 1e-8


@pytest.mark.parametrize("R, t", CAMERAS)
def test_E_is_the_true_one(R, t):
    X = make_points()
    E = eight_point(project(K, R1, t1, X), project(K, R, t, X), K)
    tx, ty, tz = t / np.linalg.norm(t)
    true_E = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]]) @ R
    # E and -E mean the same thing, so accept either sign.
    error = min(np.abs(E - true_E).max(), np.abs(E + true_E).max())
    assert error < 1e-8


def test_too_few_matches_is_an_error():
    with pytest.raises(ValueError):
        eight_point(np.zeros((7, 2)), np.zeros((7, 2)), K)
