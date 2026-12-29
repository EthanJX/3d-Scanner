"""Make a web page where you can spin the 3D points and see both cameras.

    python viewer.py                             # the first two photos
    python viewer.py 100_7104.JPG 100_7105.JPG   # another pair
    python viewer.py --mine IMG_1.JPG IMG_2.JPG  # two of my own photos
"""

import json
import sys
from pathlib import Path

import numpy as np

from photos import choose_photos, correct_lens, lens_settings, load_photo, photo_parser
from reconstruct import reconstruct

HERE = Path(__file__).parent


def point_colours(photo, x):
    """The red, green and blue of the photo at each pixel (N×3)."""
    columns, rows = np.round(x).astype(int).T
    return photo[rows, columns, ::-1]  # OpenCV stores blue, green, red


def camera_outline(K, R, t, width, height, depth=0.25):
    """Five 3D points to draw a camera with: its centre, then the photo's corners."""
    corners = np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]])
    in_camera = np.vstack([np.zeros(3), depth * corners @ np.linalg.inv(K).T])
    return (in_camera - t) @ R  # undo R @ x + t


def make_page(X, colours, cameras, numbers):
    """Put the data into the web page. Returns the finished HTML."""
    data = json.dumps({
        "points": np.round(X, 4).tolist(),
        "colours": colours.tolist(),
        "cameras": [np.round(camera, 4).tolist() for camera in cameras],
        "stats": numbers,
    })
    # Hide "<" so that nothing in the data can be read as an HTML tag.
    page = (HERE / "viewer_template.html").read_text(encoding="utf-8")
    return page.replace("__DATA__", data.replace("<", "\\u003c"))


def results_page(r, photo, K, numbers):
    """The web page for a finished reconstruction. photo is the first photo."""
    height, width = photo.shape[:2]
    cameras = [camera_outline(K, np.eye(3), np.zeros(3), width, height),
               camera_outline(K, r["R"], r["t"], width, height)]
    return make_page(r["X"], point_colours(photo, r["x1"]), cameras, numbers)


def main():
    parser = photo_parser("Make a web page showing the 3D points and both cameras.")
    args = parser.parse_args()
    names = choose_photos(parser, args)
    r = reconstruct(*names, mine=args.mine)

    K, curve = lens_settings(args.mine)
    photo = correct_lens(load_photo(names[0], args.mine), K, curve)
    numbers = [
        ["Photos", " and ".join(names)],
        ["3D points", f"{len(r['X']):,}"],
        ["Average miss", f"{r['miss']:.2f} pixels"],
    ]
    if not args.mine:
        numbers += [["Rotation error vs COLMAP", f"{r['rotation']:.2f}°"],
                    ["Direction error vs COLMAP", f"{r['direction']:.2f}°"]]

    path = HERE / "output" / "viewer.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(results_page(r, photo, K, numbers), encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as problem:
        sys.exit(str(problem))
