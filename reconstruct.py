"""Two photos in; 3D points and the camera's movement out, with the error.

    python reconstruct.py                             # the first two photos
    python reconstruct.py 100_7104.JPG 100_7105.JPG   # another pair
    python reconstruct.py --all                       # a table of every pair
    python reconstruct.py --mine IMG_1.JPG IMG_2.JPG  # two of my own photos
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from bundle import average_miss, pixel_errors, refine
from calibrate import list_photos
from photos import (COLMAP_FILE, MY_PHOTO_DIR, PHOTO_DIR, choose_photos, lens_settings,
                    load_and_find, match_features, photo_parser)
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


def typical_angle(X, R, t):
    """The middle angle, in degrees, between the two cameras' lines to a point.

    If it's tiny, the lines are nearly parallel and the depth is a guess.
    """
    to_camera1, to_camera2 = -X, -R.T @ t - X
    cosine = np.sum(to_camera1 * to_camera2, axis=1) / (
        np.linalg.norm(to_camera1, axis=1) * np.linalg.norm(to_camera2, axis=1))
    return np.median(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def reconstruct(name1, name2, mine=False):
    """Run every step on two photos. Returns the results in a dictionary.

    There's no COLMAP answer for my own photos, so those have no errors.
    """
    K, _ = lens_settings(mine)
    _, x1, d1 = load_and_find(name1, mine)
    _, x2, d2 = load_and_find(name2, mine)
    try:
        result = rebuild(K, x1, d1, x2, d2)
    except ValueError as problem:
        raise ValueError(f"{name1} and {name2}: {problem}") from None
    if not mine:
        R_colmap, t_colmap = colmap_movement(name1, name2)
        result["rotation"] = rotation_error(result["R"], R_colmap)
        result["direction"] = direction_error(result["t"], t_colmap)
    return result


def rebuild(K, x1, d1, x2, d2):
    """Turn two photos' features (pixels and descriptors) into 3D points."""
    too_few = ValueError("too few matches. Choose two photos that share more of the scene.")
    if min(len(x1), len(x2)) < 20:
        raise too_few
    i1, i2 = match_features(d1, d2)
    x1, x2 = x1[i1], x2[i2]
    if len(x1) < 20:
        raise too_few

    E, agree = ransac(x1, x2, K)
    if agree.sum() < 20:
        raise too_few
    R, t, _ = recover_pose(E, x1[agree], x2[agree], K)
    R, t, X, used = refine(x1, x2, K, R, t, agree)

    return {
        "R": R, "t": t, "X": X,
        "x1": x1[used], "x2": x2[used],
        "matches": len(x1),
        "miss": average_miss(pixel_errors(X, x1[used], x2[used], K, R, t)),
        "angle": typical_angle(X, R, t),
    }


def table_row(names):
    """One row of the --all table, for two castle photos."""
    cv2.setNumThreads(2)  # several pairs run at once, so share the processor
    r = reconstruct(*names)
    pair = " and ".join(name.removeprefix("100_").removesuffix(".JPG") for name in names)
    return (f"| {pair} | {r['matches']} | {len(r['X'])} | {r['miss']:.2f} px "
            f"| {r['rotation']:.2f}° | {r['direction']:.2f}° |")


def table_row_mine(names):
    """One row of the --all --mine table."""
    cv2.setNumThreads(2)
    pair = f"{names[0]} and {names[1]}"
    try:
        r = reconstruct(*names, mine=True)
    except ValueError:
        return f"| {pair} | too few matches | | | |"
    return f"| {pair} | {r['matches']} | {len(r['X'])} | {r['miss']:.2f} px | {r['angle']:.1f}° |"


def print_table(mine):
    names = list_photos(MY_PHOTO_DIR if mine else PHOTO_DIR)
    if mine:
        lens_settings(mine)  # stops here with a clear message if it's missing
        print("| Photos | Matches | 3D points | Average miss | Typical angle |")
        print("|---|---|---|---|---|")
    else:
        print("| Photos | Matches | 3D points | Average miss | Rotation error | Direction error |")
        print("|---|---|---|---|---|---|")
    with ProcessPoolExecutor(3 if mine else 4) as pool:
        for row in pool.map(table_row_mine if mine else table_row, zip(names, names[1:])):
            print(row, flush=True)


def main():
    parser = photo_parser("Rebuild a scene in 3D from two photos.")
    parser.add_argument("--all", action="store_true", help="show a table of every neighbouring pair")
    args = parser.parse_args()
    if args.all:
        return print_table(args.mine)

    names = choose_photos(parser, args)
    r = reconstruct(*names, mine=args.mine)
    print(f"{names[0]} and {names[1]}: {r['matches']} matches, {len(r['X'])} 3D points")
    print(f"Average miss:    {r['miss']:.2f} pixels")
    print(f"Typical angle:   {r['angle']:.1f}° between the two cameras' views of a point")
    if r["angle"] < 2:
        print("WARNING: that angle is small, so the depth is unreliable. Step further sideways.")
    if not args.mine:
        print(f"Rotation error:  {r['rotation']:.2f}° compared with COLMAP")
        print(f"Direction error: {r['direction']:.2f}° compared with COLMAP")


if __name__ == "__main__":
    try:
        main()
    except ValueError as problem:
        sys.exit(str(problem))
