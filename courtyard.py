"""Test on a real place: 38 photos of a courtyard, checked with a laser scanner.

    python courtyard.py            # compare with the true camera positions
    python courtyard.py --colmap   # run COLMAP on the same photos too
    python courtyard.py --view     # also save the 3D model to output/viewer.html

The photos are from ETH3D. Its authors lined the cameras up with a laser scan
of the courtyard, so the true positions are known in metres.
"""

import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from combine import combine
from photos import find_features
from temple import camera_errors
from viewer import combined_page, save

FOLDER = Path(__file__).parent / "data" / "eth3d" / "courtyard"
READY = FOLDER / "ready"  # the photos after same_lens
SIZE = 3104, 2067         # half size, which is about 6 megapixels like the castle
K = np.array([[1704.5, 0, 1552], [0, 1704.5, 1033], [0, 0, 1]])


def read_answers(folder):
    """The photo names, and each one's true K, R and t."""
    lenses = {}
    for line in (folder / "cameras.txt").read_text().splitlines():
        if line and line[0] != "#":
            number, _, _, _, fx, fy, cx, cy = line.split()
            # The middle of the first pixel is 0.5 here, and 0 in OpenCV.
            lenses[number] = np.array([[float(fx), 0, float(cx) - 0.5],
                                       [0, float(fy), float(cy) - 0.5], [0, 0, 1]])
    lines = [line for line in (folder / "images.txt").read_text().splitlines() if line[:1] != "#"]
    rows = sorted((line.split() for line in lines[::2] if line), key=lambda row: row[9])
    numbers = np.array([row[1:8] for row in rows], dtype=float)
    Rs = Rotation.from_quat(numbers[:, [1, 2, 3, 0]]).as_matrix()  # SciPy puts w last
    return [row[9] for row in rows], [lenses[row[8]] for row in rows], Rs, numbers[:, 4:]


def same_lens(photo, photo_K):
    """Halve a photo, and nudge it so it looks as if it was taken with K.

    The camera refocused as it went, so the zoom changes by about 0.1%. The
    lens curve is already gone, so a small stretch and shift is all it takes.
    """
    height, width = photo.shape[:2]
    half = cv2.resize(photo, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
    sx, sy = half.shape[1] / width, half.shape[0] / height
    # Pixel i covers i - 0.5 to i + 0.5, hence the halves.
    shrink = np.array([[sx, 0, sx / 2 - 0.5], [0, sy, sy / 2 - 0.5], [0, 0, 1]])
    move = K @ np.linalg.inv(shrink @ photo_K)
    return cv2.warpAffine(half, move[:2], SIZE, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def run_colmap(names):
    """COLMAP's own answer from the same photos and lens. Returns Rs, ts, placed."""
    import pycolmap
    pycolmap.logging.minloglevel = 2
    Rs, ts = np.tile(np.eye(3), (len(names), 1, 1)), np.zeros((len(names), 3))
    placed = np.zeros(len(names), dtype=bool)
    work = Path(tempfile.mkdtemp())
    try:
        lens = pycolmap.ImageReaderOptions()
        lens.camera_model = "PINHOLE"
        lens.camera_params = ",".join(str(v) for v in (K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5))
        pycolmap.extract_features(work / "all.db", READY, camera_mode=pycolmap.CameraMode.SINGLE,
                                  reader_options=lens)
        pycolmap.match_exhaustive(work / "all.db")
        options = pycolmap.IncrementalPipelineOptions()
        options.ba_refine_focal_length = False  # it gets the right lens, as we do
        options.ba_refine_extra_params = False
        models = pycolmap.incremental_mapping(work / "all.db", READY, work, options)
        if models:
            for image in max(models.values(), key=lambda m: m.num_reg_images()).images.values():
                if image.has_pose:
                    i, pose = names.index(image.name), image.cam_from_world()
                    Rs[i], ts[i], placed[i] = pose.rotation.matrix(), pose.translation, True
    finally:
        shutil.rmtree(work)
    return Rs, ts, placed


def report(name, Rs, ts, placed, true_Rs, true_ts, seconds):
    distances, turns = camera_errors(Rs[placed], ts[placed], true_Rs[placed], true_ts[placed])
    print(f"{name}: placed {placed.sum()} of {len(placed)} photos in {seconds:.0f} seconds")
    print(f"  Position error: {100 * distances.mean():.2f} cm on average, {100 * distances.max():.2f} cm at worst")
    print(f"  Rotation error: {turns.mean():.3f}° on average, {turns.max():.3f}° at worst")


def main():
    if not FOLDER.is_dir():
        raise ValueError(f"No photos in {FOLDER}. The README says how to download them.")
    paths, lenses, true_Rs, true_ts = read_answers(FOLDER / "dslr_calibration_undistorted")
    names = [Path(path).name for path in paths]
    READY.mkdir(exist_ok=True)
    for path, name, photo_K in zip(paths, names, lenses):
        if not (READY / name).exists():
            photo = cv2.imread(str(FOLDER / "images" / path))
            cv2.imwrite(str(READY / name), same_lens(photo, photo_K), [cv2.IMWRITE_JPEG_QUALITY, 98])

    start = time.perf_counter()
    photos = [cv2.imread(str(READY / name)) for name in names]
    r = combine([find_features(photo) for photo in photos], K)
    report("This scanner", r["Rs"], r["ts"], r["placed"], true_Rs, true_ts, time.perf_counter() - start)
    print(f"  {len(r['X'])} 3D points, average miss {r['miss']:.2f} pixels")
    for name in np.array(names)[~r["placed"]]:
        print(f"  Left out {name}")

    if "--colmap" in sys.argv[1:]:
        start = time.perf_counter()
        Rs, ts, placed = run_colmap(names)
        report("COLMAP", Rs, ts, placed, true_Rs, true_ts, time.perf_counter() - start)
    if "--view" in sys.argv[1:]:
        save(combined_page(r, photos, K, []))


if __name__ == "__main__":
    try:
        main()
    except ValueError as problem:
        sys.exit(str(problem))
