import numpy as np
import pytest

from camera import project
from epipolar import eight_point
from pose import recover_pose
from ransac import line_distances, ransac, rounds_needed
from scene import HEIGHT, K, R1, R2, WIDTH, make_points, t1, t2
from test_epipolar import CAMERAS


def test_distance_is_measured_in_pixels():
    X = make_points()
    x1, x2 = project(K, R1, t1, X), project(K, R2, t2, X)
    E = eight_point(x1, x2, K)
    # The scene.py cameras only shift points sideways, so moving a match down
    # by 3 pixels puts it 3 pixels away from its line.
    np.testing.assert_allclose(line_distances(E, x1, x2 + [0, 3], K), 3, atol=1e-8)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("R, t", CAMERAS)
def test_recovers_the_camera_with_30_percent_wrong_matches(R, t, seed):
    X = make_points(seed=seed)
    x1, x2 = project(K, R1, t1, X), project(K, R, t, X)
    rng = np.random.default_rng(seed + 100)
    wrong = rng.choice(100, size=30, replace=False)
    x2[wrong] = rng.uniform([0, 0], [WIDTH, HEIGHT], size=(30, 2))

    E, agree = ransac(x1, x2, K, seed=seed)
    assert np.delete(agree, wrong).all()  # every correct match was kept
    # A random match can land near its line by luck, so allow a few.
    assert agree[wrong].sum() <= 3

    R_found, t_found, _ = recover_pose(E, x1[agree], x2[agree], K)
    np.testing.assert_allclose(R_found, R, atol=1e-8)
    np.testing.assert_allclose(t_found, t / np.linalg.norm(t), atol=1e-8)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("R, t", CAMERAS)
def test_copes_with_noise_as_well_as_wrong_matches(R, t, seed):
    rng = np.random.default_rng(seed + 100)
    X = make_points(500, seed=seed)
    x1 = project(K, R1, t1, X) + rng.normal(0, 0.3, size=(500, 2))
    x2 = project(K, R, t, X) + rng.normal(0, 0.3, size=(500, 2))
    wrong = rng.choice(500, size=150, replace=False)
    x2[wrong] = rng.uniform([0, 0], [WIDTH, HEIGHT], size=(150, 2))

    E, agree = ransac(x1, x2, K, seed=seed)
    assert np.delete(agree, wrong).mean() > 0.9  # kept nearly all correct matches
    R_found, t_found, _ = recover_pose(E, x1[agree], x2[agree], K)
    turn = np.degrees(np.arccos((np.trace(R_found @ R.T) - 1) / 2))
    direction = np.degrees(np.arccos(t_found @ t / np.linalg.norm(t)))
    assert turn < 1
    assert direction < 5


def test_rounds_needed():
    # Half the matches correct: a sample is all correct 1 time in 256.
    assert 1700 < rounds_needed(0.5) < 1800
    assert rounds_needed(1.0) < 2
    assert rounds_needed(0.0) == np.inf


@pytest.mark.parametrize("seed", range(3))
def test_keeps_going_when_most_matches_are_wrong(seed):
    R, t = CAMERAS[1]
    rng = np.random.default_rng(seed + 100)
    X = make_points(200, seed=seed)
    x1, x2 = project(K, R1, t1, X), project(K, R, t, X)
    x2[:120] = rng.uniform([0, 0], [WIDTH, HEIGHT], size=(120, 2))  # 60% wrong

    E, agree = ransac(x1, x2, K, seed=seed)
    assert agree[120:].all()
    R_found, _, _ = recover_pose(E, x1[agree], x2[agree], K)
    # Not exact: a wrong match within a pixel of its line can't be told apart.
    turn = np.degrees(np.arccos(np.clip((np.trace(R_found @ R.T) - 1) / 2, -1, 1)))
    assert turn < 0.5
