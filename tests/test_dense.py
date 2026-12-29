import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from camera import project
from dense import beside_nothing, choose_neighbours, fill_in, fuse, shrink
from scene import K

SIZE = (640, 480)


def scene_depth(R, t):
    """The depth of every pixel in one camera: a sloping wall, with a box in front.

    Also returns the 3D point it sees, and whether that's on the box.
    """
    u, v = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
    rays = np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(K).T
    centre, towards = -R.T @ t, rays @ R  # points on a ray: centre + depth * towards
    wall = (6 - centre[2] + 0.3 * centre[0]) / (towards[..., 2] - 0.3 * towards[..., 0])  # z = 6 + 0.3x
    box = (4.5 - centre[2]) / towards[..., 2]                                            # z = 4.5
    X_box = centre + box[..., None] * towards
    on_box = (np.abs(X_box[..., 0]) < 0.5) & (np.abs(X_box[..., 1]) < 0.4)
    depth = np.where(on_box, box, wall)
    return depth, centre + depth[..., None] * towards, on_box


@pytest.fixture(scope="module")
def model():
    """Five photos of the scene, and what combine.py would have said about it."""
    rng = np.random.default_rng(0)
    paint = [cv2.GaussianBlur(rng.integers(0, 256, (900, 900, 3), np.uint8), (0, 0), 2.5) for _ in range(2)]
    paint = [cv2.normalize(p, None, 0, 255, cv2.NORM_MINMAX) for p in paint]
    paint[0][..., 2] //= 4  # the wall has little red and the box has little blue
    paint[1][..., 0] //= 4
    Rs = np.array([Rotation.from_euler("y", 3 * i, degrees=True).as_matrix() for i in range(-2, 3)])
    ts = np.array([-R @ [0.35 * i, 0, 0] for i, R in zip(range(-2, 3), Rs)])
    photos, depths = [], []
    for R, t in zip(Rs, ts):
        depth, X, on_box = scene_depth(R, t)
        where = (100 * X[..., :2] + 450).astype(np.float32)
        views = [cv2.remap(p, where[..., 0], where[..., 1], cv2.INTER_LINEAR) for p in paint]
        photos.append(np.where(on_box[..., None], views[1], views[0]))
        depths.append(depth)
    X = scene_depth(Rs[2], ts[2])[1][40:-40:40, 80:-80:40].reshape(-1, 3)  # a few known points
    n = len(X)
    r = {"Rs": Rs, "ts": ts, "placed": np.ones(5, dtype=bool), "X": X,
         "photo": np.repeat(np.arange(5), n), "point": np.tile(np.arange(n), 5)}
    return r, photos, depths


def test_fills_in_the_surfaces_at_the_right_place(model):
    r, photos, _ = model
    X, colours, gap = fill_in(r, photos, K)
    assert len(X) > 100_000  # from 5 photos of 307,200 pixels that mostly overlap

    to_wall = np.abs(X[:, 2] - 0.3 * X[:, 0] - 6) / np.hypot(1, 0.3)
    outside = np.maximum(np.abs(X[:, :2]) - [0.5, 0.4], 0)
    to_box = np.hypot(np.abs(X[:, 2] - 4.5), np.hypot(*outside.T))
    miss = np.minimum(to_wall, to_box)
    assert np.median(miss) < 0.01
    assert (miss < 0.05).mean() > 0.97

    # The colours belong to the right surface: red is the box, blue is the wall.
    box, wall = to_box < 0.02, to_wall < 0.02
    assert colours[box, 0].mean() > 2 * colours[box, 2].mean()
    assert colours[wall, 2].mean() > 2 * colours[wall, 0].mean()
    assert gap == pytest.approx(6 / 800, rel=0.2)


def test_untrusted_edges_are_left_out(model):
    r, photos, _ = model
    X, _, _ = fill_in(r, photos, K, reach=150)
    nearest = np.min([np.linalg.norm(project(K, R, t, X) - K[:2, 2], axis=1)
                      for R, t in zip(r["Rs"], r["ts"])], axis=0)
    assert len(X) > 1000 and nearest.max() < 152


def test_blank_photos_give_no_points(model):
    r, photos, _ = model
    X, colours, _ = fill_in(r, [np.full_like(photo, 128) for photo in photos], K)
    assert len(X) == len(colours) == 0


def test_a_depth_only_one_photo_believes_is_dropped(model):
    r, photos, depths = model
    maps = {i: depth.astype(np.float32) for i, depth in enumerate(depths)}
    maps[2] = maps[2].copy()
    maps[2][200:280, 100:180] = 3.0  # a made-up lump in mid-air
    X, _ = fuse(maps, photos, K, r["Rs"], r["ts"], {i: [j for j in range(5) if j != i] for i in range(5)})
    in_photo_2 = X @ r["Rs"][2].T + r["ts"][2]
    assert len(X) > 100_000
    assert (in_photo_2[:, 2] > 4).all()


def test_neighbours_are_at_a_useful_angle(model):
    r, _, _ = model
    assert set(choose_neighbours(r, 2)) <= {0, 1, 3, 4} and len(choose_neighbours(r, 2)) >= 2
    same_place = {**r, "Rs": np.tile(np.eye(3), (5, 1, 1)), "ts": np.zeros((5, 3))}
    assert choose_neighbours(same_place, 2) == []


def test_shrinking_keeps_points_in_the_same_place():
    photo = np.zeros((1200, 1600, 3), np.uint8)
    photo[600:640, 800:840] = 255
    big = np.array([[2000, 0, 800], [0, 2000, 600], [0, 0, 1.0]])
    small, K_small = shrink(photo, big)
    assert small.shape == (600, 800, 3)
    middle = np.linalg.inv(big) @ [819.5, 619.5, 1]  # the middle of the white square
    v, u = np.nonzero(small[..., 0])
    np.testing.assert_allclose((K_small @ middle)[:2], [u.mean(), v.mean()], atol=1e-9)


def test_only_large_empty_areas_are_trimmed():
    empty = np.zeros((100, 100), dtype=bool)
    empty[:40] = True       # the sky
    empty[70:73, 50:53] = True  # a small hole
    trimmed = beside_nothing(empty)
    assert trimmed[41].all()
    assert not trimmed[60:].any()
