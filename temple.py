"""Test on a full circle: 47 photos all the way round a small model temple.

    python temple.py          # compare with the true camera positions
    python temple.py --view   # also save the 3D model to output/viewer.html

A robot arm took these photos, so we know where the camera really was. Unlike
COLMAP's answer for the castle, that doesn't come from the photos themselves.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

from combine import combine
from photos import find_features
from reconstruct import rotation_error
from viewer import combined_page, save

FOLDER = Path(__file__).parent / "data" / "temple" / "templeRing"


def read_answers(path):
    """The photo names, K, and every camera's true R and t."""
    rows = [line.split() for line in path.read_text().splitlines()[1:] if line.strip()]
    numbers = np.array([row[1:] for row in rows], dtype=float)
    return ([row[0] for row in rows], numbers[0, :9].reshape(3, 3),
            numbers[:, 9:18].reshape(-1, 3, 3), numbers[:, 18:])


def line_up(ours, true):
    """The size s, turn R and shift that put our N×3 points on the true ones.

    Photos can't show size, or which way is north, so those have to be
    matched up before measuring the error. Returns s, R, shift.
    """
    a, b = ours - ours.mean(axis=0), true - true.mean(axis=0)
    U, stretch, Vt = np.linalg.svd(b.T @ a)
    flip = np.array([1, 1, np.sign(np.linalg.det(U @ Vt))])  # a turn, never a mirror image
    R = U @ np.diag(flip) @ Vt
    s = (stretch * flip).sum() / (a**2).sum()
    return s, R, true.mean(axis=0) - s * R @ ours.mean(axis=0)


def camera_errors(Rs, ts, true_Rs, true_ts):
    """How far each camera is from its true position, and its turn in degrees."""
    centres = -np.einsum("nji,nj->ni", Rs, ts)
    true_centres = -np.einsum("nji,nj->ni", true_Rs, true_ts)
    s, R, shift = line_up(centres, true_centres)
    distances = np.linalg.norm(s * centres @ R.T + shift - true_centres, axis=1)
    return distances, np.array([rotation_error(a @ R.T, b) for a, b in zip(Rs, true_Rs)])


def main():
    if not FOLDER.is_dir():
        raise ValueError(f"No photos in {FOLDER}. The README says how to download them.")
    names, K, true_Rs, true_ts = read_answers(FOLDER / "templeR_par.txt")
    photos = [cv2.imread(str(FOLDER / name)) for name in names]
    r = combine([find_features(photo) for photo in photos], K)
    placed = r["placed"]
    print(f"{placed.sum()} of {len(names)} photos, {len(r['X'])} 3D points, "
          f"average miss {r['miss']:.2f} pixels")
    distances, turns = camera_errors(r["Rs"][placed], r["ts"][placed], true_Rs[placed], true_ts[placed])
    print(f"Camera position error: {1000 * distances.mean():.1f} mm on average, {1000 * distances.max():.1f} mm at worst")
    print(f"Camera rotation error: {turns.mean():.2f}° on average, {turns.max():.2f}° at worst")
    if "--view" in sys.argv[1:]:
        save(combined_page(r, photos, K, []))


if __name__ == "__main__":
    try:
        main()
    except ValueError as problem:
        sys.exit(str(problem))
