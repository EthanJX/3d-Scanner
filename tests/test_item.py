import numpy as np
import pytest

import viewer
from item import find_item, looked_at, pieces

rng = np.random.default_rng(0)
TURN = np.linalg.qr(rng.normal(size=(3, 3)))[0]  # so that up isn't along x, y or z


def ring_of_cameras(photos=20, part=1.0, target=(0, 0, 0.1)):
    """Cameras 1 m from an item, walking part of the way round and looking at it."""
    Rs, ts = [], []
    for angle in 2 * np.pi * part * np.arange(photos) / photos:
        centre = np.array([0.8 * np.cos(angle), 0.8 * np.sin(angle), 0.7])
        forward = np.array(target) - centre
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        Rs.append([right, np.cross(forward, right), forward])
        ts.append(-np.array(Rs[-1]) @ centre)
    return np.array(Rs), np.array(ts)


def block(low, high, count):
    """Points on the sides and top of a block, where a camera would see them."""
    X = rng.uniform(size=(count, 3))
    side = rng.integers(0, 5, count)
    X[side < 4, side[side < 4] // 2] = side[side < 4] % 2
    X[side == 4, 2] = 1
    return np.array(low) + X * (np.array(high) - low)


def floor(count=40_000, noise=0.002):
    X = rng.uniform(-0.7, 0.7, size=(count, 3))
    X[:, 2] = rng.normal(0, noise, count)
    return X


def check(parts, Rs, ts):
    """Run find_item on a scene that has been turned, moved and made 5 times bigger."""
    X = 5 * np.vstack(parts) @ TURN.T + [1, 2, 3]
    Rs = Rs @ TURN.T
    return find_item(X, Rs, 5 * ts - Rs @ [1, 2, 3])


BOX = ([-0.1, -0.15, 0], [0.1, 0.1, 0.2])


def test_every_camera_line_meets_at_the_spot():
    Rs, ts = ring_of_cameras(target=(0.1, 0, 0.2))
    spot, astray = looked_at(-np.einsum("nji,nj->ni", Rs, ts), Rs[:, 2])
    np.testing.assert_allclose(spot, [0.1, 0, 0.2], atol=1e-12)
    np.testing.assert_allclose(astray, 0, atol=1e-12)


def test_keeps_the_item_and_cuts_away_the_floor():
    ground, box = floor(), block(*BOX, 20_000)
    item = check([ground, box], *ring_of_cameras())
    assert not item[:len(ground)][np.abs(ground[:, :2]).max(axis=1) > 0.2].any()
    assert item[len(ground):][box[:, 2] > 0.015].all()  # down to 1.5 cm from the floor


def test_bumps_in_the_floor_are_not_part_of_the_item():
    ground, box = floor(), block(*BOX, 20_000)
    bump = ground[:, 0] > 0.11  # a step up beside the box, as if some photos disagree
    ground[bump, 2] += 0.015
    item = check([ground, box], *ring_of_cameras())
    assert not item[:len(ground)][ground[:, 0] > 0.15].any()
    assert item[len(ground):][box[:, 2] > 0.04].all()


def test_two_shoes_are_both_kept_but_specks_and_furniture_are_not():
    shoes = [block([-0.2, -0.1, 0], [-0.1, 0.1, 0.1], 10_000), block([0.1, -0.1, 0], [0.2, 0.1, 0.1], 10_000)]
    speck = block([0, 0, 0.2], [0.01, 0.01, 0.21], 200)
    chair = block([0.55, -0.1, 0], [0.65, 0.1, 0.4], 30_000)
    item = check([*shoes, speck, chair, floor()], *ring_of_cameras())
    assert item[:20_000][np.vstack(shoes)[:, 2] > 0.02].all()
    assert not item[20_000:50_200].any()


def test_half_a_circle_of_photos_is_enough_if_the_floor_shows():
    assert check([floor(), block(*BOX, 20_000)], *ring_of_cameras(part=0.5)) is not None


def test_no_item_when_the_photos_look_at_different_things():
    Rs, ts = ring_of_cameras()
    outwards = Rs * np.array([-1, 1, -1])[:, None]
    centres = -np.einsum("nji,nj->ni", Rs, ts)
    assert check([floor(), block(*BOX, 20_000)], outwards, -np.einsum("nij,nj->ni", outwards, centres)) is None


def test_no_item_for_a_building_with_ground_only_in_front():
    ground = floor()
    ground = ground[ground[:, 1] < -0.1]
    building = block([-0.45, -0.1, 0], [0.45, 0.1, 0.5], 30_000)
    assert check([ground, building], *ring_of_cameras(part=-0.5)) is None


def test_no_item_on_an_empty_floor_or_with_no_floor():
    assert check([floor()], *ring_of_cameras()) is None
    ball = rng.normal(size=(20_000, 3))
    ball *= 0.1 / np.linalg.norm(ball, axis=1, keepdims=True)
    assert check([ball], *ring_of_cameras()) is None
    assert check([ball[:50]], *ring_of_cameras()) is None


def test_touching_boxes_make_one_piece():
    line = np.column_stack([np.arange(0, 0.5, 0.008)] * 3)  # corner to corner
    piece = pieces(np.vstack([line, line + [0.1, 0, 0]]))
    assert len(set(piece[:len(line)])) == len(set(piece[len(line):])) == 1
    assert piece[0] != piece[-1]


@pytest.mark.parametrize("found, shown", [(np.array([False, True, False, True]), 2), (None, 0)])
def test_page_puts_the_item_first(monkeypatch, found, shown):
    """The page hides the floor by drawing only the first points."""
    made = {}
    monkeypatch.setattr(viewer, "fill_in", lambda *_: (np.array([[2.0, 0, 5], [3, 0, 5]]), np.array([[2] * 3, [3] * 3]), 0.1))
    monkeypatch.setattr(viewer, "find_item", lambda *_: found)
    monkeypatch.setattr(viewer, "make_page", lambda X, colours, cameras, numbers, gap, item=0:
                        made.update(X=X[:, 0].tolist(), colours=colours[:, 0].tolist(), item=item, numbers=numbers))
    r = {"first": 0, "placed": np.array([True]), "Rs": np.eye(3)[None], "ts": np.zeros((1, 3)), "miss": 0.5,
         "X": np.array([[0.0, 0, 5], [1, 0, 5]]), "photo": np.array([0, 0]), "point": np.array([0, 1]),
         "x": np.array([[0.0, 0], [1, 0]])}
    photo = np.repeat(np.arange(4, dtype=np.uint8), 3).reshape(1, 4, 3)
    viewer.combined_page(r, [photo], np.eye(3), [])
    assert made["item"] == shown
    assert made["X"] == made["colours"] == ([1, 3, 0, 2] if shown else [0, 1, 2, 3])
    assert (["On the item", "2"] in made["numbers"]) == bool(shown)
