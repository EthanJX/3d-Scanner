"""Two photos in; 3D points and the camera's movement out, with the error.

    python reconstruct.py                             # the first two photos
    python reconstruct.py 100_7104.JPG 100_7105.JPG   # another pair
    python reconstruct.py --all                       # a table of every pair
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from bundle import average_miss, pixel_errors, refine
from photos import (COLMAP_FILE, PHOTO_DIR, correct_lens, find_features, lens_settings,
                    load_photo, match_features)
from pose import recover_pose
from ransac import ransac


def colmap_movement(name1, name2):
    """How COLMAP says the camera moved between two photos: R and t."""
    poses = json.loads(COLMAP_FILE.read_text())["poses"]
    camera1, camera2 = np.array(poses[name1]), np.array(poses[name2])
    R = camera2[:, :3] @ camera1[:, :3].T
    return R, camera2[:, 3] - R @ camera1[:, 3]


def rotation_error(R_a, R_b):
    """The angle in degrees between two rotations."""
    half_sine = np.linalg.norm(R_a - R_b) / np.sqrt(8)
    return np.degrees(2 * np.arcsin(min(half_sine, 1)))


def direction_error(t_a, t_b):
    """The angle in degrees between two directions. Their lengths don't matter."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(t_a, t_b)), t_a @ t_b))


def reconstruct(name1, name2):
    """Run every step on two photos. Returns the results in a dictionary."""
    K, k = lens_settings()
    photo1 = correct_lens(load_photo(name1), K, k)
    photo2 = correct_lens(load_photo(name2), K, k)

    x1, d1 = find_features(photo1)
    x2, d2 = find_features(photo2)
    i1, i2 = match_features(d1, d2)
    x1, x2 = x1[i1], x2[i2]

    E, agree = ransac(x1, x2, K)
    R, t, _ = recover_pose(E, x1[agree], x2[agree], K)
    R, t, X, used = refine(x1, x2, K, R, t, agree)

    R_colmap, t_colmap = colmap_movement(name1, name2)
    return {
        "R": R, "t": t, "X": X,
        "x1": x1[used], "x2": x2[used],
        "matches": len(x1),
        "miss": average_miss(pixel_errors(X, x1[used], x2[used], K, R, t)),
        "rotation": rotation_error(R, R_colmap),
        "direction": direction_error(t, t_colmap),
    }


def table_row(names):
    cv2.setNumThreads(2)  # several pairs run at once, so share the processor
    r = reconstruct(*names)
    pair = " and ".join(name.removeprefix("100_").removesuffix(".JPG") for name in names)
    return (f"| {pair} | {r['matches']} | {len(r['X'])} | {r['miss']:.2f} px "
            f"| {r['rotation']:.2f}° | {r['direction']:.2f}° |")


def main():
    parser = argparse.ArgumentParser(description="Rebuild a scene in 3D from two photos.")
    parser.add_argument("photos", nargs="*", help="two photo names")
    parser.add_argument("--all", action="store_true", help="show a table of every neighbouring pair")
    args = parser.parse_args()

    if args.all:
        names = sorted(path.name for path in PHOTO_DIR.glob("*.JPG"))
        print("| Photos | Matches | 3D points | Average miss | Rotation error | Direction error |")
        print("|---|---|---|---|---|---|")
        with ProcessPoolExecutor(4) as pool:
            for row in pool.map(table_row, zip(names, names[1:])):
                print(row, flush=True)
        return

    names = args.photos or ["100_7100.JPG", "100_7101.JPG"]
    if len(names) != 2:
        parser.error("give exactly two photo names")
    r = reconstruct(*names)
    print(f"{names[0]} and {names[1]}: {r['matches']} matches, {len(r['X'])} 3D points")
    print(f"Average miss:    {r['miss']:.2f} pixels")
    print(f"Rotation error:  {r['rotation']:.2f}° compared with COLMAP")
    print(f"Direction error: {r['direction']:.2f}° compared with COLMAP")


if __name__ == "__main__":
    main()
