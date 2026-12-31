"""The courtyard test: are the answers read correctly, and the photos resized correctly?"""

import numpy as np

from courtyard import K, SIZE, read_answers, same_lens


def test_reads_the_true_cameras(tmp_path):
    (tmp_path / "cameras.txt").write_text("# a comment\n3 PINHOLE 6208 4134 3408 3409 3114.5 2070.5\n")
    # Two cameras, out of order, each followed by its line of 2D points.
    (tmp_path / "images.txt").write_text(
        "# a comment\n"
        "2 1 0 0 0 4 5 6 3 b.JPG\n10 20 -1\n"
        "1 0.70710678 0 0 0.70710678 1 2 3 3 a.JPG\n10 20 -1\n")
    names, lenses, Rs, ts = read_answers(tmp_path)
    assert names == ["a.JPG", "b.JPG"]
    np.testing.assert_allclose(lenses[0], [[3408, 0, 3114], [0, 3409, 2070], [0, 0, 1]])
    np.testing.assert_allclose(Rs[0], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-7)  # 90° about z
    np.testing.assert_allclose(Rs[1], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(ts, [[1, 2, 3], [4, 5, 6]])


def test_same_lens_moves_a_spot_to_where_the_shared_lens_sees_it():
    photo_K = np.array([[3411.4, 0, 3116.2], [0, 3410.0, 2062.0], [0, 0, 1]])
    photo = np.zeros((4129, 6198, 3), np.uint8)
    y, x = np.mgrid[1100:1301, 4400:4601]
    spot = 255 * np.exp(-((x - 4501.3) ** 2 + (y - 1203.7) ** 2) / (2 * 12**2))
    photo[1100:1301, 4400:4601] = spot[:, :, None]

    small = same_lens(photo, photo_K)
    assert small.shape == (SIZE[1], SIZE[0], 3)
    light = small[:, :, 0].astype(float)
    y, x = np.mgrid[:light.shape[0], :light.shape[1]]
    found = np.array([(x * light).sum(), (y * light).sum()]) / light.sum()
    expected = K @ np.linalg.inv(photo_K) @ [4501.3, 1203.7, 1]
    np.testing.assert_allclose(found, expected[:2], atol=0.1)
