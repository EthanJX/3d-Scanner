import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from bundle import average_miss, bundle_adjust, pixel_errors, refine
from camera import project
from epipolar import eight_point
from pose import in_front, recover_pose
from ransac import ransac
from scene import HEIGHT, K, R1, WIDTH, make_points, t1
from test_epipolar import CAMERAS


def noisy_views(R, t, seed):
    """Pixels of 500 made-up points: 0.3 px of noise, and 30% wrong matches."""
    rng = np.random.default_rng(seed + 100)
    X = make_points(500, seed=seed)
    x1 = project(K, R1, t1, X) + rng.normal(0, 0.3, size=(500, 2))
    x2 = project(K, R, t, X) + rng.normal(0, 0.3, size=(500, 2))
    x2[:150] = rng.uniform([0, 0], [WIDTH, HEIGHT], size=(150, 2))
    return x1, x2


def test_average_miss_is_a_distance_in_pixels():
    R, t = CAMERAS[1]
    X = make_points()
    x1, x2 = project(K, R1, t1, X), project(K, R, t, X)
    assert average_miss(pixel_errors(X, x1, x2, K, R, t)) < 1e-9
    # 3 pixels across and 4 down is a distance of 5.
    errors = pixel_errors(X, x1 + [3, 4], x2 + [3, 4], K, R, t)
    assert average_miss(errors) == pytest.approx(5)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("R, t", CAMERAS)
def test_shrinks_the_miss_and_stays_near_the_true_camera(R, t, seed):
    x1, x2 = noisy_views(R, t, seed)
    E, agree = ransac(x1, x2, K, seed=seed)
    x1, x2 = x1[agree], x2[agree]
    R0, t0, X0 = recover_pose(E, x1, x2, K)
    ok = in_front(X0, R0, t0)
    x1, x2, X0 = x1[ok], x2[ok], X0[ok]
    R_new, t_new, X_new = bundle_adjust(X0, x1, x2, K, R0, t0)

    before = average_miss(pixel_errors(X0, x1, x2, K, R0, t0))
    after = average_miss(pixel_errors(X_new, x1, x2, K, R_new, t_new))
    assert after < before
    assert after < 0.5

    assert np.linalg.norm(t_new) == pytest.approx(1)
    turn = np.degrees(np.arccos((np.trace(R_new @ R.T) - 1) / 2))
    direction = np.degrees(np.arccos(t_new @ t / np.linalg.norm(t)))
    assert turn < 0.5
    assert direction < 2


def test_points_behind_the_camera_are_refused():
    R, t = CAMERAS[0]
    X = make_points()
    x1, x2 = project(K, R1, t1, X), project(K, R, t, X)
    X[0, 2] = -5
    with pytest.raises(ValueError):
        bundle_adjust(X, x1, x2, K, R, t)


def test_refine_brings_back_good_matches_that_were_left_out():
    R, t = CAMERAS[1]
    x1, x2 = noisy_views(R, t, seed=0)
    agree = np.zeros(500, dtype=bool)
    agree[150:190] = True  # start with only 40 of the 350 correct matches
    E = eight_point(x1[agree], x2[agree], K)
    R0, t0, _ = recover_pose(E, x1[agree], x2[agree], K)

    R_new, t_new, X, used = refine(x1, x2, K, R0, t0, agree)
    assert len(X) == len(used)
    assert (used >= 150).sum() > 0.9 * 350
    assert np.degrees(np.arccos((np.trace(R_new @ R.T) - 1) / 2)) < 0.5
    assert np.degrees(np.arccos(t_new @ t / np.linalg.norm(t))) < 2


@pytest.mark.parametrize("R, t", CAMERAS)
def test_refine_drops_wrong_matches_that_were_let_in(R, t):
    x1, x2 = noisy_views(R, t, seed=0)
    agree = np.ones(500, dtype=bool)
    agree[10:150] = False  # all 350 correct matches, and 10 wrong ones
    # Start with the camera turned the wrong way a little, as RANSAC's would be.
    R0 = Rotation.from_euler("xy", [1.5, -1.5], degrees=True).as_matrix() @ R
    R_new, t_new, X, used = refine(x1, x2, K, R0, t / np.linalg.norm(t), agree)

    assert in_front(X, R_new, t_new).all()
    errors = pixel_errors(X, x1[used], x2[used], K, R_new, t_new)
    assert np.abs(errors).max() < 4
    assert (used >= 150).sum() > 0.95 * 350
    assert np.degrees(np.arccos((np.trace(R_new @ R.T) - 1) / 2)) < 0.5
    assert np.degrees(np.arccos(t_new @ t / np.linalg.norm(t))) < 2
