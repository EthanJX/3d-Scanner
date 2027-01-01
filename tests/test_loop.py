"""Walk all the way round an object: do the two ends meet?"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import combine
from camera import project
from reconstruct import rotation_error
from scene import K
from temple import camera_errors, line_up

COUNT = 24


@pytest.fixture(scope="module")
def ring():
    """24 photos in a circle round a bumpy ball. Points only show from in front."""
    rng = np.random.default_rng(0)
    out = rng.normal(size=(900, 3)) * [1, 0.6, 1]
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    X = out * rng.uniform(0.8, 1.2, (900, 1))
    looks = rng.uniform(0, 100, (900, 128)).astype(np.float32)
    features, Rs, ts = [], [], []
    for i in range(COUNT):
        R = Rotation.from_euler("y", 360 * i / COUNT, degrees=True).as_matrix()
        centre = -4 * R[2]
        towards = centre - X
        facing = (towards * out).sum(axis=1) / np.linalg.norm(towards, axis=1)
        seen = np.flatnonzero(facing > np.cos(np.radians(50)))
        x = project(K, R, -R @ centre, X[seen]) + rng.normal(0, 0.5, (len(seen), 2))
        features.append((x, looks[seen] + rng.normal(0, 3, (len(seen), 128)).astype(np.float32)))
        Rs.append(R)
        ts.append(-R @ centre)
    return features, np.array(Rs), np.array(ts)


def next_three(features):
    return [(a, b) for a in range(COUNT) for b in range(a + 1, min(a + 4, COUNT))]


def ends_apart(r, Rs):
    """The first and last photos are 15° apart. How wrong did we get that?"""
    return rotation_error(r["Rs"][-1] @ r["Rs"][0].T, Rs[-1] @ Rs[0].T)


def test_looks_find_the_way_back_to_the_start(ring):
    pairs = combine.choose_pairs(ring[0])
    assert (0, COUNT - 1) in pairs and (1, COUNT - 1) in pairs
    assert all((i, i + 5) in pairs for i in range(COUNT - 5))  # so 4 in a row can be blurry
    assert (0, COUNT // 2) not in pairs  # opposite sides share nothing


def test_closing_the_loop_removes_the_drift(ring, monkeypatch):
    features, Rs, ts = ring
    wrong_lens = K * [[0.94, 1, 1], [1, 0.94, 1], [1, 1, 1]]  # so that errors build up
    closed = combine.combine(features, wrong_lens)
    monkeypatch.setattr(combine, "choose_pairs", next_three)
    left_open = combine.combine(features, wrong_lens)

    assert closed["placed"].all() and left_open["placed"].all()
    assert ends_apart(left_open, Rs) > 2
    assert ends_apart(closed, Rs) < 0.3
    distances, _ = camera_errors(closed["Rs"], closed["ts"], Rs, ts)
    assert distances.max() < 0.05  # the circle's radius is 4


def test_photos_can_be_in_any_order(ring):
    features, Rs, ts = ring
    order = np.random.default_rng(1).permutation(COUNT)
    r = combine.combine([features[i] for i in order], K)
    assert r["placed"].all()
    distances, turns = camera_errors(r["Rs"], r["ts"], Rs[order], ts[order])
    assert distances.max() < 0.05 and turns.max() < 0.5


def test_line_up_undoes_a_change_of_size_turn_and_position():
    rng = np.random.default_rng(0)
    true = rng.normal(size=(10, 3))
    turn = Rotation.random(random_state=0).as_matrix()
    s, R, shift = line_up((true - [1, 2, 3]) @ turn * 5, true)
    np.testing.assert_allclose(R, turn, atol=1e-9)
    assert s == pytest.approx(0.2)
    np.testing.assert_allclose(shift, [1, 2, 3], atol=1e-9)
