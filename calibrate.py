"""Work out a camera's lens settings from photos of a checkerboard.

    python calibrate.py --board   # make a checkerboard to print
    python calibrate.py           # use the photos in data/my_photos/checkerboard
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
MY_PHOTOS = HERE / "data" / "my_photos"
LENS_FILE = MY_PHOTOS / "lens.json"

SQUARES = (10, 7)  # squares across and down
CORNERS = (9, 6)   # where four squares meet, which is what gets measured


def list_photos(folder):
    """The names of the photos in a folder, in order."""
    paths = sorted(folder.glob("*")) if folder.is_dir() else []
    names = [p.name for p in paths if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if not names and any(p.suffix.lower() == ".heic" for p in paths):
        raise ValueError(f"The photos in {folder} are HEIC. Convert them to JPG with:\n"
                         f"  cd {folder} && sips -s format jpeg *.[Hh][Ee][Ii][Cc] --out .")
    return names


def draw_board(square=100):
    """A checkerboard picture with a white border one square wide."""
    across, down = SQUARES
    rows, columns = np.indices((down, across))
    board = np.where((rows + columns) % 2 == 0, 0, 255).astype(np.uint8)
    board = board.repeat(square, axis=0).repeat(square, axis=1)
    return cv2.copyMakeBorder(board, *[square] * 4, cv2.BORDER_CONSTANT, value=255)


def save_board(folder):
    """Save the board as a Letter-size PDF for printing and a PNG for a screen."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(exist_ok=True)
    cv2.imwrite(str(folder / "checkerboard.png"), draw_board(200))
    page, square = (11, 8.5), 0.95  # inches
    fig = plt.figure(figsize=page)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, page[0]), ylim=(0, page[1]))
    ax.axis("off")
    left, bottom = (page[0] - SQUARES[0] * square) / 2, (page[1] - SQUARES[1] * square) / 2
    for i in range(SQUARES[0]):
        for j in range(SQUARES[1]):
            if (i + j) % 2 == 0:
                ax.add_patch(plt.Rectangle((left + i * square, bottom + j * square),
                                           square, square, color="black", linewidth=0))
    fig.savefig(folder / "checkerboard.pdf")
    plt.close(fig)


def find_corners(photo):
    """Find the board's 54 inside corners (54×2 pixels), or None if it isn't there."""
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    # Look in a small copy first. At full size, the dots that make up a screen
    # or a print can hide the board.
    shrink = max(1, grey.shape[1] / 1000)
    small = cv2.resize(grey, None, fx=1 / shrink, fy=1 / shrink, interpolation=cv2.INTER_AREA)
    found, corners = cv2.findChessboardCornersSB(small, CORNERS, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:  # a second method, which copes better with some angles
        found, corners = cv2.findChessboardCorners(small, CORNERS)
    if not found:
        return None
    size_ratio = np.array(grey.shape[::-1]) / small.shape[::-1]
    corners = (corners.reshape(-1, 2) + 0.5) * size_ratio - 0.5

    # Then pin each corner down in the full-size photo, smoothed a little.
    smooth = cv2.GaussianBlur(grey, (0, 0), max(0.5, shrink / 2))
    gaps = np.linalg.norm(np.diff(corners.reshape(CORNERS[1], CORNERS[0], 2), axis=1), axis=2)
    window = int(np.clip(gaps.min() / 4, 3, 15))
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.001)
    corners = cv2.cornerSubPix(smooth, corners.astype(np.float32).reshape(-1, 1, 2),
                               (window, window), (-1, -1), stop)
    return corners.reshape(-1, 2)


def solve_lens(views, width, height):
    """Work out the lens settings from the corners seen in each photo.

    We know the real board is a flat, even grid. OpenCV looks for the zoom f,
    the image centre (cx, cy), the lens curve and a board position for every
    photo that together put the grid's corners where the photos saw them. It's
    bundle adjustment again, but with known points and an unknown lens.
    """
    # The size of a square doesn't matter: a board twice as big and twice as
    # far away gives the same photo. So call each square 1 wide.
    grid = np.zeros((CORNERS[0] * CORNERS[1], 3), np.float32)
    grid[:, :2] = np.mgrid[:CORNERS[0], :CORNERS[1]].T.reshape(-1, 2)

    # One zoom number and three curve numbers. The castle's camera only needs
    # one, but a phone lens can bend one way in the middle and back at the edges.
    flags = cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST
    miss, K, curve, _, _, spread, _, _ = cv2.calibrateCameraExtended(
        [grid] * len(views), [v.astype(np.float32) for v in views],
        (width, height), np.eye(3), np.zeros(5), flags=flags)
    k1, k2, _, _, k3 = curve.ravel()[:5].tolist()  # the two gaps are for a tilted lens
    return {"f": K[0, 0], "cx": K[0, 2], "cy": K[1, 2], "curve": [k1, k2, k3],
            "width": width, "height": height,
            # OpenCV reports the zoom's uncertainty second when across = down.
            "miss": float(miss), "f_uncertainty": float(spread.ravel()[1])}


def how_far_out(views, lens):
    """How far from the image centre the boards reached, in pixels.

    The lens curve is only measured this far out. Beyond it, it's a guess that
    can be hundreds of pixels wrong, so photos.py ignores that part of a photo.
    """
    return float(np.linalg.norm(np.vstack(views) - [lens["cx"], lens["cy"]], axis=1).max())


def calibrate(folder):
    """Find the board in every photo in the folder, then solve for the lens."""
    names = list_photos(folder)
    if not names:
        raise ValueError(f"No JPG or PNG photos found in {folder}")
    views, size = [], None
    for name in names:
        photo = cv2.imread(str(folder / name))
        if photo is None:
            raise ValueError(f"Could not read {folder / name}")
        height, width = photo.shape[:2]
        size = size or (width, height)
        if (width, height) != size:
            raise ValueError(f"{name} is {width}×{height}, but the first photo is "
                             f"{size[0]}×{size[1]}. Use the same settings and hold the "
                             "phone the same way for every photo.")
        corners = find_corners(photo)
        print(f"  {name}: {'found the board' if corners is not None else 'NO BOARD FOUND, skipped'}")
        if corners is not None:
            views.append(corners)
    if len(views) < 5:
        raise ValueError(f"Only {len(views)} photos show the whole board. At least 5 are "
                         "needed, and 15 or more is better.")
    lens = solve_lens(views, *size)
    lens["photos"], lens["reach"] = len(views), how_far_out(views, lens)
    return lens


def main():
    if "--board" in sys.argv[1:]:
        save_board(HERE / "output")
        print(f"Saved {HERE / 'output' / 'checkerboard.pdf'} to print")
        print(f"Saved {HERE / 'output' / 'checkerboard.png'} to show on a screen")
        return
    try:
        lens = calibrate(MY_PHOTOS / "checkerboard")
    except ValueError as problem:
        sys.exit(str(problem))
    LENS_FILE.write_text(json.dumps(lens, indent=1) + "\n")

    print(f"Zoom (f):     {lens['f']:.1f} pixels, give or take {2 * lens['f_uncertainty']:.1f}")
    print(f"Image centre: ({lens['cx']:.1f}, {lens['cy']:.1f})")
    print(f"Lens curve:   {', '.join(f'{k:.3f}' for k in lens['curve'])}")
    print(f"Average miss: {lens['miss']:.2f} pixels, over {lens['photos']} photos")
    if lens["miss"] > 1:
        print("WARNING: the miss is over 1 pixel. Check the board is flat and the photos are sharp.")
    if lens["photos"] < 10:
        print("WARNING: fewer than 10 usable photos. More will make this more reliable.")
    to_corner = np.hypot(lens["width"], lens["height"]) / 2
    if lens["reach"] < 0.85 * to_corner:
        print(f"NOTE: the boards only reached {lens['reach'] / to_corner:.0%} of the way to the photo's "
              "corners, so\nthe rest is ignored. Photos with the board in the corners would fix that.")
    print(f"Saved {LENS_FILE}")


if __name__ == "__main__":
    main()
