"""Load real photos, correct the lens, and match points between them.

Run `python photos.py` to match two castle photos and draw the result.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from ransac import ransac

HERE = Path(__file__).parent
PHOTO_DIR = HERE / "data" / "sceaux" / "images"
COLMAP_FILE = HERE / "reference" / "sceaux_colmap.json"


def load_photo(name):
    """Read one of the castle photos."""
    photo = cv2.imread(str(PHOTO_DIR / name))
    if photo is None:
        raise FileNotFoundError(f"could not read {PHOTO_DIR / name}")
    return photo


def lens_settings():
    """Return K and the lens curve k, as worked out by COLMAP."""
    camera = json.loads(COLMAP_FILE.read_text())["camera"]
    f = camera["f"]
    # COLMAP calls the middle of the first pixel 0.5 and OpenCV calls it 0.
    cx, cy = camera["cx"] - 0.5, camera["cy"] - 0.5
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]]), camera["k"]


def correct_lens(photo, K, k):
    """Straighten the photo, as if taken by a perfect camera with matrix K."""
    return cv2.undistort(photo, K, np.array([k, 0.0, 0.0, 0.0]))


def find_features(photo):
    """Find distinctive spots with SIFT.

    Returns their pixels (N×2) and descriptors (N×128). A descriptor is a list
    of numbers describing what the photo looks like around that spot.
    """
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    spots, descriptors = cv2.SIFT_create().detectAndCompute(grey, None)
    return np.array([spot.pt for spot in spots]), descriptors


def two_nearest(d1, d2, block=1000):
    """For each row of d1, find the most similar row of d2.

    Returns its index, its distance, and the distance to the second best.
    """
    index = np.zeros(len(d1), dtype=int)
    best, second = np.zeros(len(d1)), np.zeros(len(d1))
    d2_squared = (d2**2).sum(axis=1)
    # A block at a time, because the full table of distances is several GB.
    for start in range(0, len(d1), block):
        a = d1[start:start + block]
        # |a - b|² = |a|² + |b|² - 2 a·b, for every a against every b.
        squared = (a**2).sum(axis=1)[:, None] + d2_squared - 2 * a @ d2.T
        rows = np.arange(len(a))
        nearest = squared.argmin(axis=1)
        index[start:start + block] = nearest
        best[start:start + block] = squared[rows, nearest]
        squared[rows, nearest] = np.inf  # hide the best to find the second best
        second[start:start + block] = squared.min(axis=1)
    return index, np.sqrt(np.maximum(best, 0)), np.sqrt(np.maximum(second, 0))


def match_features(d1, d2, ratio=0.8):
    """Pair up descriptors. Returns the matching indices into d1 and d2.

    A pair must pass two tests:
    - ratio: the best choice is clearly better than the second best, which
      rejects repeated things such as identical windows;
    - mutual: each one is the other's best choice.
    """
    choice_in_2, best, second = two_nearest(d1, d2)
    choice_in_1, _, _ = two_nearest(d2, d1)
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


def main():
    names = sys.argv[1:] or ["100_7100.JPG", "100_7101.JPG"]
    if len(names) != 2:
        sys.exit("Give two photo names, such as: python photos.py 100_7100.JPG 100_7101.JPG")
    K, k = lens_settings()
    photo1, photo2 = (correct_lens(load_photo(name), K, k) for name in names)

    x1, d1 = find_features(photo1)
    x2, d2 = find_features(photo2)
    print(f"Features: {len(x1)} and {len(x2)}")
    i1, i2 = match_features(d1, d2)
    x1, x2 = x1[i1], x2[i2]
    _, agree = ransac(x1, x2, K)
    print(f"Matches: {len(x1)}, of which {agree.sum()} survive RANSAC")

    path = HERE / "output" / "matches.jpg"
    draw_matches(photo1, photo2, x1[agree], x2[agree], path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
