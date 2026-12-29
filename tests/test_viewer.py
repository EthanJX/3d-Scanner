import base64
import json
import re

import numpy as np

from camera import project
from scene import HEIGHT, K, WIDTH
from test_epipolar import CAMERAS
from viewer import camera_outline, make_page, point_colours


def test_colours_come_from_the_right_pixel_as_red_green_blue():
    photo = np.zeros((10, 20, 3), np.uint8)
    photo[3, 15] = [255, 100, 0]  # blue, green, red at row 3, column 15
    assert point_colours(photo, np.array([[15.2, 2.9]])).tolist() == [[0, 100, 255]]


def test_camera_outline_is_in_the_right_place():
    R, t = CAMERAS[1]
    outline = camera_outline(K, R, t, WIDTH, HEIGHT)
    np.testing.assert_allclose(outline[0], -R.T @ t, atol=1e-12)  # the camera's centre
    # Seen from that camera, the corners land on the corners of its photo.
    corners = [[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]]
    np.testing.assert_allclose(project(K, R, t, outline[1:]), corners, atol=1e-9)


def test_page_holds_the_data_and_cannot_be_broken_by_it():
    numbers = [["Photos", "</script><b>"]]
    page = make_page(np.array([[1.0, 2.0, 3.0]]), np.array([[255, 0, 9]]), [np.zeros((5, 3))], numbers)
    assert "__DATA__" not in page
    assert page.count("</script>") == 1
    data = json.loads(re.search(r"const data = (.*);", page).group(1))
    assert np.frombuffer(base64.b64decode(data["points"]), "<f4").tolist() == [1.0, 2.0, 3.0]
    assert list(base64.b64decode(data["colours"])) == [255, 0, 9]
    assert data["stats"] == numbers
