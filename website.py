"""A website where you upload photos and get a 3D model back.

    python website.py       # then open http://127.0.0.1:8000

It runs on this computer only, and doesn't keep the photos.
"""

from pathlib import Path

import numpy as np
from flask import Flask, render_template_string, request
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from calibrate import LENS_FILE, MY_PHOTOS, list_photos
from photos import correct_and_find, my_lens
from reconstruct import rebuild
from viewer import results_page

HERE = Path(__file__).parent
MOST_PHOTOS = 6
MOST_PIXELS = 50_000_000
LONGEST_SIDE = 4032  # bigger photos are shrunk to this, to keep it quick

register_heif_opener()  # lets Pillow open iPhone HEIC photos
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 150 * 1024 * 1024


def read_photo(file):
    """Open a photo. Returns its pixels, and which camera and zoom took it."""
    try:
        image = Image.open(file, formats=["JPEG", "PNG", "HEIF"])
        if image.width * image.height > MOST_PIXELS:
            raise ValueError("One of the photos is too big. The limit is 50 megapixels.")
        exif = image.getexif()
        zoom = exif.get_ifd(0x8769).get(0xA405)  # focal length, as if on 35 mm film
        camera = (exif.get(0x0110), zoom, max(image.size), min(image.size))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError):
        raise ValueError("Could not read one of the photos. Use JPG, PNG or HEIC.") from None
    image.thumbnail((LONGEST_SIDE, LONGEST_SIDE))
    return np.array(image)[:, :, ::-1].copy(), camera  # OpenCV wants blue, green, red


def my_camera():
    """The camera and zoom that calibrate.py measured, or None."""
    boards = MY_PHOTOS / "checkerboard"
    if not LENS_FILE.exists() or not boards.exists() or not list_photos(boards):
        return None
    return read_photo(boards / list_photos(boards)[0])[1]


def choose_lens(photo, camera):
    """Returns K, the lens curve, how far out to trust it, and where it came from."""
    height, width = photo.shape[:2]
    model, zoom, *_ = camera
    if model and zoom and camera == my_camera():
        lens = my_lens()
        scale = max(width, height) / max(lens["width"], lens["height"])
        cx, cy = lens["cx"] * scale, lens["cy"] * scale
        if (width > height) != (lens["width"] > lens["height"]):
            cx, cy = cy, cx  # the phone was held the other way round
        f, curve, reach, source = lens["f"] * scale, lens["curve"], lens["reach"] * scale, "measured"
    else:
        # A 35 mm film frame is 43.27 mm from corner to corner. Most phones'
        # main cameras are close to 26 mm, so that's the guess without a zoom.
        f = (zoom or 26) / 43.27 * np.hypot(width, height)
        cx, cy = (width - 1) / 2, (height - 1) / 2
        curve, reach = [0.0, 0.0, 0.0], np.inf
        source = "estimated from the photo" if zoom else "guessed"
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]]), curve, reach, source


def build(files):
    """Rebuild every neighbouring pair and return the best one's web page."""
    files = sorted(files, key=lambda file: file.filename)
    if not 2 <= len(files) <= MOST_PHOTOS:
        raise ValueError(f"Choose between 2 and {MOST_PHOTOS} photos.")
    photos, cameras = zip(*[read_photo(file) for file in files])
    if len(set(cameras)) > 1 or len({photo.shape for photo in photos}) > 1:
        raise ValueError("All the photos need the same camera, the same zoom, and the phone held the same way.")
    K, curve, reach, source = choose_lens(photos[0], cameras[0])
    found = [correct_and_find(photo, K, curve, reach) for photo in photos]

    results = []
    for i in range(len(found) - 1):
        try:
            results.append((rebuild(K, *found[i][1:], *found[i + 1][1:]), i))
        except ValueError:
            pass  # too few matches, so try the next pair
    if not results:
        raise ValueError("Too few matches. Choose photos that share more of the scene.")
    # The most points wins, unless the cameras were too close together to trust.
    r, i = max(results, key=lambda result: (result[0]["angle"] >= 2, len(result[0]["X"])))
    numbers = [
        ["Photos", f"{files[i].filename} and {files[i + 1].filename}"],
        ["3D points", f"{len(r['X']):,}"],
        ["Average miss", f"{r['miss']:.2f} pixels"],
        ["Lens", source],
    ]
    if r["angle"] < 2:
        numbers.append(["Warning", "depth is unreliable, step further sideways"])
    return results_page(r, found[i][0], K, numbers)


def upload_page(error=None):
    page = (HERE / "upload_template.html").read_text(encoding="utf-8")
    return render_template_string(page, error=error, most=MOST_PHOTOS)


@app.get("/")
def home():
    return upload_page()


@app.post("/")
def upload():
    try:
        return build([file for file in request.files.getlist("photos") if file.filename])
    except ValueError as problem:
        return upload_page(str(problem)), 400


@app.errorhandler(413)
def too_big(_):
    return upload_page("Those photos are too big. The limit is 150 MB in total."), 413


if __name__ == "__main__":
    # One upload at a time, because each one uses the whole processor.
    app.run(host="127.0.0.1", port=8000, threaded=False)
