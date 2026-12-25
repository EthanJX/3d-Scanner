import numpy as np

from camera import project

# A 640×480 photo with a focal length of 800 pixels.
K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])


def test_unmoved_camera_lands_on_known_pixels():
    R, t = np.eye(3), np.zeros(3)  # not turned, not moved
    X = np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 5.0]])
    np.testing.assert_allclose(project(K, R, t, X), [[320, 240], [480, 240]])
