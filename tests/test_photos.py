import json

import cv2
import numpy as np
import pytest

import photos
from camera import project
from photos import blurry, correct_lens, lens_settings, match_features, two_nearest


def made_up_descriptors():
    """300 and 350 descriptors, where 200 of them are noisy copies."""
    rng = np.random.default_rng(0)
    d1 = rng.uniform(0, 100, size=(300, 128))
    d2 = np.vstack([d1[:200] + rng.normal(0, 15, size=(200, 128)),
                    rng.uniform(0, 100, size=(150, 128))])
    return d1.astype(np.float32), rng.permutation(d2).astype(np.float32)


def test_matcher_agrees_with_opencv():
    d1, d2 = made_up_descriptors()
    matcher = cv2.BFMatcher()
    back = {m.queryIdx: m.trainIdx for m in matcher.match(d2, d1)}
    expected = {(m.queryIdx, m.trainIdx) for m, second in matcher.knnMatch(d1, d2, k=2)
                if m.distance < 0.8 * second.distance and back[m.trainIdx] == m.queryIdx}
    i1, i2 = match_features(d1, d2)
    assert len(expected) >= 190
    assert set(zip(i1.tolist(), i2.tolist())) == expected


def test_two_nearest_agrees_with_checking_every_distance():
    d1, d2 = made_up_descriptors()
    every = np.linalg.norm(d1[:, None].astype(float) - d2, axis=2)
    best, second = np.sort(every, axis=1)[:, :2].T
    for block, across in ((250, 1000), (70, 30), (7, 111)):  # tiles mustn't change the answer
        found = two_nearest(d1, d2, block, across)
        np.testing.assert_array_equal(found[0], every.argmin(axis=1))
        np.testing.assert_allclose(found[1], best, rtol=1e-3)
        np.testing.assert_allclose(found[2], second, rtol=1e-3)
        np.testing.assert_array_equal(found[3], every.argmin(axis=0))


def test_repeated_things_are_not_matched():
    d1, _ = made_up_descriptors()
    twins = np.vstack([d1, d1])  # everything appears twice, like identical windows
    assert len(match_features(d1, twins)[0]) == 0


def test_correcting_the_lens_puts_a_bent_point_back():
    K, curve = lens_settings()
    k = curve[0]  # the castle's camera only uses the first number
    point = np.array([[0.35, 0.25, 1.0]])
    u, v = project(K, np.eye(3), np.zeros(3), point)[0]  # where it should be
    bend = 1 + k * (0.35**2 + 0.25**2)
    bent = project(K, np.eye(3), np.zeros(3), point * [bend, bend, 1])[0]
    assert np.hypot(*(bent - [u, v])) > 30  # the lens moves it a long way

    photo = np.zeros((2128, 2832, 3), np.uint8)
    cv2.circle(photo, np.round(bent).astype(int).tolist(), 12, (255, 255, 255), -1)
    fixed = correct_lens(photo, K, curve)[:, :, 0]
    rows, columns = np.nonzero(fixed > 128)
    assert abs(columns.mean() - u) < 1 and abs(rows.mean() - v) < 1


def test_my_photos_must_match_the_checkerboard_photos(tmp_path, monkeypatch):
    monkeypatch.setattr(photos, "MY_PHOTO_DIR", tmp_path)
    monkeypatch.setattr(photos, "LENS_FILE", tmp_path / "lens.json")
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((30, 40, 3), np.uint8))
    with pytest.raises(ValueError, match="calibrate.py"):  # no lens settings yet
        photos.load_photo("a.png", mine=True)

    lens = {"f": 35.0, "cx": 20.0, "cy": 15.0, "curve": [0.01, 0.0, 0.0], "width": 40, "height": 30}
    (tmp_path / "lens.json").write_text(json.dumps(lens))
    assert photos.load_photo("a.png", mine=True).shape == (30, 40, 3)
    K, curve = lens_settings(mine=True)
    assert K.tolist() == [[35, 0, 20], [0, 35, 15], [0, 0, 1]] and curve == [0.01, 0.0, 0.0]

    (tmp_path / "lens.json").write_text(json.dumps(lens | {"width": 30, "height": 40}))
    with pytest.raises(ValueError, match="same way"):  # phone held upright instead
        photos.load_photo("a.png", mine=True)


def test_unmeasured_edges_of_my_photos_are_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(photos, "MY_PHOTO_DIR", tmp_path)
    monkeypatch.setattr(photos, "LENS_FILE", tmp_path / "lens.json")
    blobs = np.random.default_rng(0).integers(0, 256, size=(30, 40, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "a.png"), cv2.resize(blobs, (400, 300), interpolation=cv2.INTER_CUBIC))
    lens = {"f": 350.0, "cx": 200.0, "cy": 150.0, "curve": [0.0, 0.0, 0.0],
            "width": 400, "height": 300, "reach": 100.0}
    (tmp_path / "lens.json").write_text(json.dumps(lens))
    _, x, descriptors = photos.load_and_find("a.png", mine=True)
    assert len(x) == len(descriptors) > 20
    assert np.linalg.norm(x - [200, 150], axis=1).max() < 100


def test_finds_blurry_photos_but_not_plain_ones():
    rng = np.random.default_rng(0)
    photos = []
    for i in range(8):
        noise = rng.normal(size=(600, 800, 3)).astype(np.float32)
        layers = [cv2.GaussianBlur(noise, (0, 0), s) * s for s in (1, 2, 4, 8, 16)]  # detail of every size
        strength = 5 if i == 2 else 25  # photo 2 is sharp, but of something plain
        photos.append(np.clip(128 + strength * sum(layers), 0, 255).astype(np.uint8))
    assert blurry(photos) == []
    photos[4] = cv2.blur(photos[4], (12, 1))  # shaken sideways
    photos[6] = cv2.GaussianBlur(photos[6], (0, 0), 3)  # out of focus
    assert blurry(photos) == [4, 6]
    assert blurry(photos[4:7]) == []  # too few to compare
