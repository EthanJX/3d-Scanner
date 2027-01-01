"""Load real photos, correct the lens, and match points between them.

    python photos.py                                # match two castle photos
    python photos.py --mine IMG_0001.JPG IMG_0002.JPG   # match two of your own

Your own photos go in data/my_photos/object. Run calibrate.py first.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from calibrate import LENS_FILE, MY_PHOTOS, list_photos
from ransac import ransac

HERE = Path(__file__).parent
PHOTO_DIR = HERE / "data" / "sceaux" / "images"
COLMAP_FILE = HERE / "reference" / "sceaux_colmap.json"
MY_PHOTO_DIR = MY_PHOTOS / "object"
BLURRY = 0.65  # of the usual sharpness. My shaky photos got 0.4 to 0.64, and good sets 0.72 or more


def load_photo(name, mine=False):
    """Read one of the castle photos, or one of my own."""
    path = (MY_PHOTO_DIR if mine else PHOTO_DIR) / name
    photo = cv2.imread(str(path)) if path.exists() else None
    if photo is None:
        raise ValueError(f"Could not read {path}")
    if mine:
        lens = my_lens()
        height, width = photo.shape[:2]
        if (width, height) != (lens["width"], lens["height"]):
            raise ValueError(f"{name} is {width}×{height}, but the checkerboard photos were "
                             f"{lens['width']}×{lens['height']}. Both sets need the same camera "
                             "settings, with the phone held the same way.")
    return photo


def my_lens():
    """The lens settings that calibrate.py saved."""
    if not LENS_FILE.exists():
        raise ValueError("No lens settings yet. Run this first: python calibrate.py")
    return json.loads(LENS_FILE.read_text())


def lens_settings(mine=False):
    """Return K and the lens curve (three numbers).

    They come from COLMAP for the castle, and from calibrate.py for my phone.
    """
    if mine:
        lens = my_lens()
        return np.array([[lens["f"], 0, lens["cx"]], [0, lens["f"], lens["cy"]], [0, 0, 1]]), lens["curve"]
    camera = json.loads(COLMAP_FILE.read_text())["camera"]
    f = camera["f"]
    # COLMAP calls the middle of the first pixel 0.5 and OpenCV calls it 0.
    cx, cy = camera["cx"] - 0.5, camera["cy"] - 0.5
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]]), [camera["k"], 0.0, 0.0]


def correct_lens(photo, K, curve):
    """Straighten the photo, as if taken by a perfect camera with matrix K."""
    k1, k2, k3 = curve
    return cv2.undistort(photo, K, np.array([k1, k2, 0.0, 0.0, k3]))


def sharpness(photo):
    """How much fine detail a photo has, compared with its coarse detail.

    Comparing the two matters, because a sharp photo of a plain wall has little
    detail of either kind. A shaky hand blurs mostly in one direction, so this
    looks in eight directions and returns the worst.
    """
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    scale = 1500 / max(grey.shape)
    grey = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    detail = []
    for blur in (1, 4):  # fine, then coarse
        smooth = cv2.GaussianBlur(grey, (0, 0), blur)
        across, down = cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
        angles = np.arange(8) * np.pi / 8
        detail.append([np.mean((across * np.cos(a) + down * np.sin(a)) ** 2) for a in angles])
    fine, coarse = np.array(detail)
    return (fine / np.maximum(coarse, 1e-6)).min()


def blurry(photos):
    """Which photos are much blurrier than the rest, as a list of positions.

    It can only compare them with each other, so it can't tell if they all are.
    """
    if len(photos) < 4:
        return []
    values = np.array([sharpness(photo) for photo in photos])
    return np.flatnonzero(values < BLURRY * np.median(values)).tolist()


def warn_blurry(names, which):
    """Print the names of the blurry photos, if there are any."""
    if which:
        print("These look blurry, so they may be left out: " + ", ".join(names[i] for i in which))


def find_features(photo, most=60_000):
    """Find up to `most` distinctive spots with SIFT, keeping the strongest.

    Returns their pixels (N×2) and descriptors (N×128). A descriptor is a list
    of numbers describing what the photo looks like around that spot.
    """
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    spots, descriptors = cv2.SIFT_create(nfeatures=most).detectAndCompute(grey, None)
    return np.array([spot.pt for spot in spots]), descriptors


def load_and_find(name, mine=False):
    """Load a photo, correct its lens and find its features.

    Returns the corrected photo, the features' pixels and their descriptors.
    """
    K, curve = lens_settings(mine)
    return correct_and_find(load_photo(name, mine), K, curve, my_lens()["reach"] if mine else np.inf)


def correct_and_find(photo, K, curve, reach=np.inf):
    """The same, for a photo that's already loaded.

    Features more than `reach` pixels from the centre are left out, because the
    lens curve wasn't measured there.
    """
    photo = correct_lens(photo, K, curve)
    x, descriptors = find_features(photo)
    if len(x) == 0:  # a blank photo
        return photo, np.empty((0, 2)), np.empty((0, 128), np.float32)
    measured = np.linalg.norm(x - K[:2, 2], axis=1) < reach
    return photo, x[measured], descriptors[measured]


def two_nearest(d1, d2, block=250, across=1000):
    """For each row of d1, find the most similar row of d2.

    Returns its index, its distance, and the distance to the second best. Also
    returns the other way round: the most similar row of d1 for each row of d2.
    """
    # |a - b|² = |a|² + |b|² - 2 a·b, for every a against every b. Work out
    # -½ of that, so the nearest is the biggest.
    half1, half2 = (d1**2).sum(axis=1) / 2, (d2**2).sum(axis=1) / 2
    index, back = np.zeros(len(d1), dtype=int), np.zeros(len(d2), dtype=int)
    best, second = np.full((2, len(d1)), -np.inf, dtype=np.float32)
    back_best = np.full(len(d2), -np.inf, dtype=np.float32)
    # The full table is several GB. Small tiles of it are quicker, because they
    # fit in the processor's own memory.
    for i in range(0, len(d1), block):
        for j in range(0, len(d2), across):
            here, there = slice(i, i + block), slice(j, j + across)
            near = d1[here] @ d2[there].T
            near -= half2[there]
            near -= half1[here, None]

            closest = near.max(axis=0)
            better = np.flatnonzero(closest > back_best[there])
            back_best[j + better] = closest[better]
            back[j + better] = i + near[:, better].argmax(axis=0)

            rows = np.arange(len(near))
            nearest = near.argmax(axis=1)
            top = near[rows, nearest]
            near[rows, nearest] = -np.inf  # hide the best to find the second best
            # The loser of this tile's best and the best so far may be second.
            loser = np.minimum(top, best[here])
            second[here] = np.maximum(second[here], np.maximum(loser, near.max(axis=1)))
            better = np.flatnonzero(top > best[here])
            best[i + better] = top[better]
            index[i + better] = j + nearest[better]
    return index, np.sqrt(np.maximum(-2 * best, 0)), np.sqrt(np.maximum(-2 * second, 0)), back


def match_features(d1, d2, ratio=0.8):
    """Pair up descriptors. Returns the matching indices into d1 and d2.

    A pair must pass two tests:
    - ratio: the best choice is clearly better than the second best, which
      rejects repeated things such as identical windows;
    - mutual: each one is the other's best choice.
    """
    choice_in_2, best, second, choice_in_1 = two_nearest(d1, d2)
    clear = best < ratio * second
    mutual = choice_in_1[choice_in_2] == np.arange(len(d1))
    i1 = np.flatnonzero(clear & mutual)
    return i1, choice_in_2[i1]


def draw_matches(photo1, photo2, x1, x2, path, count=100):
    """Save the photos side by side, with lines joining some of the matches."""
    canvas = np.hstack([photo1, photo2])
    rng = np.random.default_rng(0)
    for i in rng.permutation(len(x1))[:count]:
        colour = rng.integers(80, 256, size=3).tolist()
        a = np.round(x1[i]).astype(int).tolist()
        b = np.round(x2[i] + [photo1.shape[1], 0]).astype(int).tolist()
        cv2.line(canvas, a, b, colour, 3, cv2.LINE_AA)
        cv2.circle(canvas, a, 9, colour, -1, cv2.LINE_AA)
        cv2.circle(canvas, b, 9, colour, -1, cv2.LINE_AA)
    path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(path), cv2.resize(canvas, None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA))


def choose_photos(parser, args):
    """The two photos named on the command line, or the first two there are."""
    if len(args.photos) not in (0, 2):
        parser.error("give exactly two photo names")
    if args.photos:
        return args.photos
    folder = MY_PHOTO_DIR if args.mine else PHOTO_DIR
    names = list_photos(folder)
    if len(names) < 2:
        raise ValueError(f"Need at least two JPG or PNG photos in {folder}")
    return names[:2]


def photo_parser(description):
    """The command line options that photos.py, reconstruct.py and viewer.py share."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("photos", nargs="*", help="two photo names")
    parser.add_argument("--mine", action="store_true",
                        help="use my own photos, from data/my_photos/object")
    return parser


def main():
    parser = photo_parser("Match two photos and draw the matches.")
    args = parser.parse_args()
    names = choose_photos(parser, args)
    K, _ = lens_settings(args.mine)
    photo1, x1, d1 = load_and_find(names[0], args.mine)
    photo2, x2, d2 = load_and_find(names[1], args.mine)
    print(f"Features: {len(x1)} and {len(x2)}")
    i1, i2 = match_features(d1, d2)
    x1, x2 = x1[i1], x2[i2]
    _, agree = ransac(x1, x2, K)
    print(f"Matches: {len(x1)}, of which {agree.sum()} survive RANSAC")

    path = HERE / "output" / "matches.jpg"
    draw_matches(photo1, photo2, x1[agree], x2[agree], path)
    print(f"Saved {path}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as problem:
        sys.exit(str(problem))
