import cv2
import numpy as np

from camera import project
from photos import correct_lens, lens_settings, match_features, two_nearest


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


def test_block_size_does_not_change_the_answer():
    d1, d2 = made_up_descriptors()
    for small, large in zip(two_nearest(d1, d2, block=70), two_nearest(d1, d2)):
        np.testing.assert_allclose(small, large, rtol=1e-4)


def test_repeated_things_are_not_matched():
    d1, _ = made_up_descriptors()
    twins = np.vstack([d1, d1])  # everything appears twice, like identical windows
    assert len(match_features(d1, twins)[0]) == 0


def test_correcting_the_lens_puts_a_bent_point_back():
    K, k = lens_settings()
    point = np.array([[0.35, 0.25, 1.0]])
    u, v = project(K, np.eye(3), np.zeros(3), point)[0]  # where it should be
    bend = 1 + k * (0.35**2 + 0.25**2)
    bent = project(K, np.eye(3), np.zeros(3), point * [bend, bend, 1])[0]
    assert np.hypot(*(bent - [u, v])) > 30  # the lens moves it a long way

    photo = np.zeros((2128, 2832, 3), np.uint8)
    cv2.circle(photo, np.round(bent).astype(int).tolist(), 12, (255, 255, 255), -1)
    fixed = correct_lens(photo, K, k)[:, :, 0]
    rows, columns = np.nonzero(fixed > 128)
    assert abs(columns.mean() - u) < 1 and abs(rows.mean() - v) < 1
