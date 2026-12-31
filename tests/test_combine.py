import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import combine as combine_py
from adjust import adjust_all, many_errors
from camera import project
from combine import combine, link_tracks, place_camera, step_length, triangulate_many, widest_angle
from epipolar import pixels_to_rays
from pose import triangulate
from reconstruct import direction_error, rotation_error
from scene import K, R1, R2, make_points, t1, t2


def walk(count):
    """Cameras that step sideways while turning to keep facing the scene."""
    Rs, ts = [], []
    for i in range(count):
        R = Rotation.from_euler("y", 4 * i, degrees=True).as_matrix()
        Rs.append(R)
        ts.append(-R @ np.array([0.45 * i, 0.05 * (i % 2), 0]))
    return np.array(Rs), np.array(ts)


def sightings(count, n, noise, seed=0):
    """n points seen by every camera: the truth, and the sightings."""
    rng = np.random.default_rng(seed)
    Rs, ts = walk(count)
    X = make_points(n, seed=seed)
    x = np.concatenate([project(K, R, t, X) for R, t in zip(Rs, ts)])
    return Rs, ts, X, np.repeat(np.arange(count), n), np.tile(np.arange(n), count), x + rng.normal(0, noise, x.shape)


def nudge(Rs, ts, X, seed=0):
    """Move every camera but the first, and every point, a bit off."""
    rng = np.random.default_rng(seed)
    turn = Rotation.from_rotvec(np.vstack([np.zeros(3), rng.normal(0, 0.01, (len(Rs) - 1, 3))]))
    shift = np.vstack([np.zeros(3), rng.normal(0, 0.03, (len(Rs) - 1, 3))])
    return turn.as_matrix() @ Rs, ts + shift, X + rng.normal(0, 0.05, X.shape)


def test_adjust_all_finds_an_exact_fit_when_there_is_no_noise():
    Rs, ts, X, photo, point, x = sightings(5, 80, noise=0)
    answer = adjust_all(*nudge(Rs, ts, X), K, photo, point, x)
    errors, _ = many_errors(*answer, K, photo, point, x)
    assert np.abs(errors).max() < 0.01


def test_adjust_all_is_not_dragged_away_by_wrong_sightings():
    Rs, ts, X, photo, point, x = sightings(5, 200, noise=0.3)
    x[::50] += 40  # 2% are 40 pixels off, both across and down
    Rs_new, ts_new, _ = adjust_all(*nudge(Rs, ts, X), K, photo, point, x)
    for R, t, R_true, t_true in zip(Rs_new[1:], ts_new[1:], Rs[1:], ts[1:]):
        assert rotation_error(R, R_true) < 0.2
        assert direction_error(-R.T @ t, -R_true.T @ t_true) < 1


def test_tracks_join_matches_and_drop_contradictions():
    matches = {
        (0, 1): (np.array([0, 2]), np.array([5, 1])),
        (1, 2): (np.array([5, 1]), np.array([7, 3])),
        (0, 2): (np.array([4]), np.array([3])),  # but 3 already leads back to 0's feature 2
    }
    photo, feature, track = link_tracks(matches, [6, 6, 8])
    assert sorted(zip(photo.tolist(), feature.tolist())) == [(0, 0), (1, 5), (2, 7)]
    assert set(track) == {0}


def test_triangulating_two_photos_agrees_with_pose_py():
    X = make_points(50)
    x1, x2 = project(K, R1, t1, X), project(K, R2, t2, X)
    Rs, ts = np.array([R1, R2]), np.array([t1, t2])
    photo, point = np.repeat([0, 1], 50), np.tile(np.arange(50), 2)
    found = triangulate_many(Rs, ts, pixels_to_rays(np.vstack([x1, x2]), K), photo, point, 50)
    np.testing.assert_allclose(found, triangulate(x1, x2, K, R2, t2), atol=1e-6)


def test_widest_angle():
    # From 1 left, straight on, and 1 right of a point 1 away: 90° at most.
    ts = np.array([[1, 0, 0], [0, 0, 0], [-1, 0, 0]], dtype=float)
    angle = widest_angle(np.array([[0, 0, 1.0]]), np.tile(np.eye(3), (3, 1, 1)), ts,
                         np.arange(3), np.zeros(3, dtype=int))
    assert angle[0] == pytest.approx(90)


@pytest.mark.parametrize("flat", [False, True])
def test_places_a_camera_from_known_points(flat):
    rng = np.random.default_rng(0)
    X = make_points(200)
    if flat:
        X[:, 2] = 6  # like a wall
    Rs, ts = walk(3)
    x = project(K, Rs[2], ts[2], X) + rng.normal(0, 0.3, (200, 2))
    x[:60] = rng.uniform([0, 0], [640, 480], (60, 2))  # 30% wrong
    guess = Rotation.from_euler("xyz", [1, -1, 1], degrees=True).as_matrix() @ Rs[2]
    R, t, agree = place_camera(X, x, K, guess)
    assert agree[60:].all() and agree[:60].sum() < 3
    assert rotation_error(R, Rs[2]) < 0.3
    assert np.linalg.norm(R.T @ t - Rs[2].T @ ts[2]) < 0.05


def test_combines_photos_and_leaves_out_one_that_does_not_belong():
    rng = np.random.default_rng(0)
    Rs, ts = walk(5)
    X = make_points(400)
    looks = rng.uniform(0, 100, (400, 128)).astype(np.float32)
    features = []
    for R, t in zip(Rs, ts):
        seen = rng.permutation(400)[:320]  # each photo misses a fifth of them
        x = project(K, R, t, X[seen]) + rng.normal(0, 0.3, (320, 2))
        x[:30] = rng.uniform([0, 0], [640, 480], (30, 2))  # these will match wrongly
        features.append((x, looks[seen] + rng.normal(0, 2, (320, 128)).astype(np.float32)))
    features.append((rng.uniform([0, 0], [640, 480], (300, 2)),
                     rng.uniform(0, 100, (300, 128)).astype(np.float32)))

    r = combine(features, K)
    assert r["placed"].tolist() == [True] * 5 + [False]
    assert r["miss"] < 0.6
    assert len(r["X"]) > 350
    # Compare every camera with camera 0, and the whole shape after rescaling.
    centres = np.array([-R.T @ t for R, t in zip(r["Rs"][:5], r["ts"][:5])]) @ r["Rs"][0].T
    true_centres = np.array([-R.T @ t for R, t in zip(Rs, ts)])
    centres, true_centres = centres - centres[0], true_centres - true_centres[0]
    centres *= np.linalg.norm(true_centres[4]) / np.linalg.norm(centres[4])
    assert np.linalg.norm(centres - true_centres, axis=1).max() < 0.05
    for i in range(5):
        assert rotation_error(r["Rs"][i] @ r["Rs"][0].T, Rs[i]) < 0.3


def after_a_turn(shared):
    """Four photos. The last sees 300 new points, which only the third also saw,
    but just `shared` of the points that the first three have in common."""
    rng = np.random.default_rng(0)
    Rs, ts = walk(4)
    X = make_points(600)
    looks = rng.uniform(0, 100, (600, 128)).astype(np.float32)
    start = np.arange(300)
    see = [start, start, np.arange(600), np.concatenate([start[:shared], np.arange(300, 600)])]
    features = [(project(K, R, t, X[i]) + rng.normal(0, 0.3, (len(i), 2)),
                 looks[i] + rng.normal(0, 2, (len(i), 128)).astype(np.float32))
                for R, t, i in zip(Rs, ts, see)]
    return features, Rs, ts


@pytest.fixture
def only_neighbours(monkeypatch):
    monkeypatch.setattr(combine_py, "choose_pairs", lambda f: [(i, i + 1) for i in range(len(f) - 1)])


def test_places_a_photo_after_a_big_turn_from_one_strong_match(only_neighbours, monkeypatch):
    features, Rs, ts = after_a_turn(shared=20)  # fewer than the 30 it normally needs
    # Start from the first two, so the new points aren't known yet.
    monkeypatch.setattr(combine_py.Model, "movement", first_pair_first(combine_py.Model.movement))
    r = combine(features, K)
    assert r["placed"].all()
    centres = np.array([-R.T @ t for R, t in zip(r["Rs"], r["ts"])])
    true_centres = np.array([-R.T @ t for R, t in zip(Rs, ts)])
    steps, true_steps = (np.linalg.norm(np.diff(c, axis=0), axis=1) for c in (centres, true_centres))
    np.testing.assert_allclose(steps / steps[0], true_steps / true_steps[0], rtol=0.05)
    assert rotation_error(r["Rs"][3] @ r["Rs"][0].T, Rs[3]) < 0.3

    monkeypatch.setattr(combine_py.Model, "add_from_one_photo", lambda *_: False)
    assert combine(features, K)["placed"].tolist() == [True, True, True, False]


def first_pair_first(movement):
    """Make every other pair look too close together to start from."""
    def changed(model, a, b):
        R, t, angle = movement(model, a, b)
        return R, t, angle if (a, b) == (0, 1) else 0.0
    return changed


def test_a_photo_with_too_few_known_points_is_still_left_out(only_neighbours, monkeypatch):
    monkeypatch.setattr(combine_py.Model, "movement", first_pair_first(combine_py.Model.movement))
    features, _, _ = after_a_turn(shared=5)
    assert combine(features, K)["placed"].tolist() == [True, True, True, False]


def test_step_length_ignores_wrong_points():
    rng = np.random.default_rng(0)
    X = make_points(20)
    direction = t2 / np.linalg.norm(t2)
    x = project(K, R2, 1.7 * direction, X)
    x[:6] = rng.uniform([0, 0], [640, 480], (6, 2))
    length, agree = step_length(X, x, K, R2, np.zeros(3), direction)
    assert length == pytest.approx(1.7)
    assert agree[6:].all() and agree.sum() <= 15
    x = rng.uniform([0, 0], [640, 480], (20, 2))  # nothing right: hardly any agree
    assert step_length(X, x, K, R2, np.zeros(3), direction)[1].sum() < 5
