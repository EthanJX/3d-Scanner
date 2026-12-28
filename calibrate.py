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
    found, corners = cv2.findChessboardCornersSB(grey, CORNERS, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    return corners.reshape(-1, 2) if found else None


def solve_lens(views, width, height):
    """Work out the lens settings from the corners seen in each photo.

    We know the real board is a flat, even grid. OpenCV looks for the zoom f,
    the image centre (cx, cy), the lens curve k and a board position for every
    photo that together put the grid's corners where the photos saw them. It's
    bundle adjustment again, but with known points and an unknown lens.
    """
    # The size of a square doesn't matter: a board twice as big and twice as
    # far away gives the same photo. So call each square 1 wide.
    grid = np.zeros((CORNERS[0] * CORNERS[1], 3), np.float32)
    grid[:, :2] = np.mgrid[:CORNERS[0], :CORNERS[1]].T.reshape(-1, 2)

    # Same model as the castle photos: one zoom number and one curve number.
    flags = (cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST
             | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    miss, K, curve, _, _, spread, _, _ = cv2.calibrateCameraExtended(
        [grid] * len(views), [v.astype(np.float32) for v in views],
        (width, height), np.eye(3), np.zeros(5), flags=flags)
    return {"f": K[0, 0], "cx": K[0, 2], "cy": K[1, 2], "k": float(curve.ravel()[0]),
            "width": width, "height": height,
            # OpenCV reports the zoom's uncertainty second when across = down.
            "miss": float(miss), "f_uncertainty": float(spread.ravel()[1])}


def coverage(views, width, height):
    """The share of the photo, split into 8×6 boxes, that has had a corner in it."""
    x = np.vstack(views)
    boxes = np.floor(x / [width / 8, height / 6]).astype(int)
    return len(np.unique(boxes, axis=0)) / 48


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
    lens["photos"], lens["coverage"] = len(views), coverage(views, *size)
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
    print(f"Lens curve:   {lens['k']:.4f}")
    print(f"Average miss: {lens['miss']:.2f} pixels, over {lens['photos']} photos")
    if lens["miss"] > 1:
        print("WARNING: the miss is over 1 pixel. Check the board is flat and the photos are sharp.")
    if lens["photos"] < 10:
        print("WARNING: fewer than 10 usable photos. More will make this more reliable.")
    if lens["coverage"] < 0.6:
        print(f"WARNING: the board only reached {lens['coverage']:.0%} of the photo area. Add photos "
              "with it near the edges and corners.")
    print(f"Saved {LENS_FILE}")


if __name__ == "__main__":
    main()
