"""Make a web page where you can spin the 3D points and see both cameras.

    python viewer.py                             # the first two photos
    python viewer.py 100_7104.JPG 100_7105.JPG   # another pair
    python viewer.py --mine IMG_1.JPG IMG_2.JPG  # two of my own photos
    python viewer.py --all                       # every photo in one solid model
"""

import base64
import json
import sys
from pathlib import Path

import numpy as np

from calibrate import list_photos
from combine import combine
from dense import fill_in
from item import find_item
from photos import (MY_PHOTO_DIR, PHOTO_DIR, blurry, choose_photos, correct_lens, lens_settings,
                    load_and_find, load_photo, my_lens, photo_parser, warn_blurry)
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


def make_page(X, colours, cameras, numbers, gap=0, item=0):
    """Put the data into the web page. Returns the finished HTML.

    gap is how far apart neighbouring points are, if they cover surfaces. The
    page then draws them big enough to touch. If item isn't 0, that many points at
    the start are the item, and the page can hide the rest.
    """
    data = json.dumps({
        "points": base64.b64encode(X.astype("<f4").tobytes()).decode(),
        "colours": base64.b64encode(colours.astype(np.uint8).tobytes()).decode(),
        "gap": float(gap),
        "item": int(item),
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


def combined_page(r, photos, K, numbers, reach=np.inf):
    """The web page for a model that combine.py built, with its surfaces filled in."""
    height, width = photos[0].shape[:2]
    order = [r["first"]] + [i for i in np.flatnonzero(r["placed"]) if i != r["first"]]
    cameras = [camera_outline(K, r["Rs"][i], r["ts"][i], width, height, depth=0.15) for i in order]
    colours = np.zeros((len(r["X"]), 3), dtype=int)
    for i in order:  # a point takes its colour from one of the photos that saw it
        here = r["photo"] == i
        colours[r["point"][here]] = point_colours(photos[i], r["x"][here])
    X, more_colours, gap = fill_in(r, photos, K, reach)
    X, colours = np.vstack([r["X"], X]), np.vstack([colours, more_colours])
    numbers = numbers + [["Photos used", f"{len(order)} of {len(photos)}"],
                         ["3D points", f"{len(X):,}"],
                         ["Average miss", f"{r['miss']:.2f} pixels"]]
    item = find_item(X, r["Rs"][order], r["ts"][order])
    if item is None:
        return make_page(X, colours, cameras, numbers, gap)
    numbers.insert(-1, ["On the item", f"{item.sum():,}"])
    item_first = np.argsort(~item, kind="stable")
    return make_page(X[item_first], colours[item_first], cameras, numbers, gap, item.sum())


def save(page):
    path = HERE / "output" / "viewer.html"
    path.parent.mkdir(exist_ok=True)
    path.write_text(page, encoding="utf-8")
    print(f"Saved {path}")


def main():
    parser = photo_parser("Make a web page showing the 3D points and both cameras.")
    parser.add_argument("--all", action="store_true", help="combine every photo into one model")
    args = parser.parse_args()
    if args.all:
        names = list_photos(MY_PHOTO_DIR if args.mine else PHOTO_DIR)
        if len(names) < 2:
            raise ValueError("Need at least two photos.")
        K, _ = lens_settings(args.mine)
        found = [load_and_find(name, args.mine) for name in names]
        photos = [photo for photo, *_ in found]
        warn_blurry(names, blurry(photos))
        r = combine([features for _, *features in found], K)
        return save(combined_page(r, photos, K, [],
                                  my_lens()["reach"] if args.mine else np.inf))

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

    save(results_page(r, photo, K, numbers))


if __name__ == "__main__":
    try:
        main()
    except ValueError as problem:
        sys.exit(str(problem))
