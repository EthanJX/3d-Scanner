import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibrate import CORNERS, calibrate, draw_board, find_corners, how_far_out, list_photos

WIDTH, HEIGHT = 1200, 900
F, CX, CY = 850.0, 610.0, 440.0  # the lens we pretend to have
CURVE = [0.2, -0.6, 0.4]         # bends one way in the middle and back at the edges


def photograph_board(turn, position):
    """A made-up photo of the board, taken through a lens that bends the picture."""
    K = np.array([[F, 0, CX], [0, F, CY], [0, 0, 1]])
    R = Rotation.from_euler("xyz", turn, degrees=True).as_matrix()
    board = draw_board(100)
    # Board pixels -> squares, with the middle of the board at 0 -> the photo.
    middle = np.array([(board.shape[1] - 1) / 2, (board.shape[0] - 1) / 2])
    to_squares = np.array([[0.01, 0, -0.01 * middle[0]], [0, 0.01, -0.01 * middle[1]], [0, 0, 1]])
    H = K @ np.column_stack([R[:, 0], R[:, 1], position]) @ to_squares

    # For each pixel of the bent photo, find where to read the board from.
    v, u = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)
    pixels = np.dstack([u, v]).reshape(-1, 1, 2)
    rays = cv2.undistortPoints(pixels, K, np.array([CURVE[0], CURVE[1], 0, 0, CURVE[2]])).reshape(-1, 2)
    straight = np.column_stack([rays, np.ones(len(rays))]) @ K.T
    source = straight @ np.linalg.inv(H).T
    source = (source[:, :2] / source[:, 2:]).astype(np.float32).reshape(HEIGHT, WIDTH, 2)
    photo = cv2.remap(board, source, None, cv2.INTER_AREA, borderValue=200)
    return cv2.cvtColor(cv2.GaussianBlur(photo, (0, 0), 0.8), cv2.COLOR_GRAY2BGR)


POSES = [([0, 0, 0], [0, 0, 13]), ([30, 0, 0], [0, 0, 14]), ([-30, 0, 5], [1, 0, 14]),
         ([0, 35, 0], [0, 1, 14]), ([0, -35, 0], [0, -1, 14]), ([20, 25, 10], [-3, -2, 15]),
         ([-20, 25, -10], [3, 2, 15]), ([25, -20, 0], [-3, 2, 15]), ([-15, -30, 15], [3, -2, 15]),
         ([15, 15, 90], [0, 0, 16])]


@pytest.fixture(scope="module")
def board_photos(tmp_path_factory):
    folder = tmp_path_factory.mktemp("board")
    for i, pose in enumerate(POSES):
        cv2.imwrite(str(folder / f"{i:02}.png"), photograph_board(*pose))
    return folder


def test_finds_every_corner_of_the_board():
    corners = find_corners(cv2.cvtColor(draw_board(100), cv2.COLOR_GRAY2BGR))
    assert corners.shape == (CORNERS[0] * CORNERS[1], 2)
    assert find_corners(np.full((300, 400, 3), 128, np.uint8)) is None


def test_recovers_a_known_lens(board_photos):
    lens = calibrate(board_photos)
    assert lens["photos"] == len(POSES)
    assert lens["f"] == pytest.approx(F, rel=0.003)
    assert lens["cx"] == pytest.approx(CX, abs=2)
    assert lens["cy"] == pytest.approx(CY, abs=2)
    # Different curve numbers can describe the same bend, so compare the bend
    # itself: how far a point moves, out to the edge of where the boards were.
    r = np.linspace(0, 0.6, 30)
    powers = np.array([r**3, r**5, r**7])
    assert np.abs(F * (np.array(lens["curve"]) - CURVE) @ powers).max() < 1
    assert lens["miss"] < 0.3
    assert 0 < lens["f_uncertainty"] < 5


def test_photos_of_different_sizes_are_refused(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((30, 40, 3), np.uint8))
    cv2.imwrite(str(tmp_path / "b.png"), np.zeros((40, 30, 3), np.uint8))
    with pytest.raises(ValueError, match="same way"):
        calibrate(tmp_path)


def test_heic_photos_get_a_helpful_message(tmp_path):
    (tmp_path / "IMG_1.HEIC").touch()
    with pytest.raises(ValueError, match="sips"):
        list_photos(tmp_path)


def test_how_far_out_the_boards_reached():
    views = [np.array([[100.0, 100.0], [103.0, 104.0]]), np.array([[100.0, 90.0]])]
    assert how_far_out(views, {"cx": 100.0, "cy": 100.0}) == pytest.approx(10)


def test_finds_the_board_on_a_screen_photographed_up_close():
    # Black gaps between a screen's dots, about as wide as in real photos.
    photo = cv2.resize(photograph_board(*POSES[7]), None, fx=3, fy=3)
    clean = find_corners(photo)
    photo[::6] //= 3
    photo[:, ::6] //= 3
    corners = find_corners(photo)
    assert corners is not None
    assert np.linalg.norm(corners - clean, axis=1).max() < 1.5
