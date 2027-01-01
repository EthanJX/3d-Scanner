"""A website where you upload photos and get a 3D model back.

    python website.py       # then open http://127.0.0.1:8000

It runs on this computer only, and doesn't keep the photos. The last model stays
in memory until the next one, or until you stop the website.
"""

import threading
import time
from pathlib import Path

import numpy as np
from flask import Flask, redirect, render_template_string, request
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from calibrate import LENS_FILE, MY_PHOTOS, list_photos
from combine import combine
from photos import blurry, correct_and_find, my_lens
from viewer import combined_page

HERE = Path(__file__).parent
MOST_PHOTOS = 40  # enough to walk all the way round something
MOST_MB = 500
MOST_PIXELS = 50_000_000
LONGEST_SIDE = 4032  # bigger photos are shrunk to this, to keep it quick

register_heif_opener()  # lets Pillow open iPhone HEIC photos
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MOST_MB * 1024 * 1024

# A big model takes minutes, which is too long to keep a browser waiting for an
# answer. So a thread builds it, and the page at /model checks how it's going.
# Photos that look blurry wait in "asking" until you say to proceed.
job = {"started": None, "page": None, "error": None, "blurry": "", "asking": None}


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


def read_photos(files):
    """Open the photos and check they go together.

    Returns them, their camera, and a list of the names of any blurry ones.
    """
    files = sorted(files, key=lambda file: file.filename)
    if not 2 <= len(files) <= MOST_PHOTOS:
        raise ValueError(f"Choose between 2 and {MOST_PHOTOS} photos.")
    photos, cameras = zip(*[read_photo(file) for file in files])
    if len(set(cameras)) > 1 or len({photo.shape for photo in photos}) > 1:
        raise ValueError("All the photos need the same camera, the same zoom, and the phone held the same way.")
    return list(photos), cameras[0], [Path(files[i].filename).stem for i in blurry(photos)]


def build(photos, camera, blurry_names=""):
    """Combine the photos into one model and return its web page."""
    K, curve, reach, source = choose_lens(photos[0], camera)
    features = []
    for i, photo in enumerate(photos):  # swap each photo for the corrected one, to save memory
        photos[i], *found = correct_and_find(photo, K, curve, reach)
        features.append(found)
    r = combine(features, K)
    numbers = [["Lens", source]] + ([["Look blurry", blurry_names]] if blurry_names else [])
    return combined_page(r, photos, K, numbers, reach)


def work(photos, camera, blurry_names):
    """Build the model in the background, and leave the answer in job."""
    page = error = None
    try:
        page = build(photos, camera, blurry_names)
    except ValueError as problem:
        error = str(problem)
    except Exception:
        app.logger.exception("Could not build the model")
        error = "Something went wrong. The terminal shows the details."
    job.update(started=None, page=page, error=error)


def start(photos, camera, blurry_names):
    """Start building, and send the browser to the page that waits for it."""
    job.update(started=time.monotonic(), page=None, error=None, blurry=blurry_names, asking=None)
    threading.Thread(target=work, args=(photos, camera, blurry_names), daemon=True).start()
    return redirect("/model", 303)


def upload_page(error=None, minutes=None, blurry_names="", ask=0):
    page = (HERE / "upload_template.html").read_text(encoding="utf-8")
    return render_template_string(page, error=error, minutes=minutes, most=MOST_PHOTOS,
                                  blurry=blurry_names, ask=ask)


@app.get("/")
def home():
    return upload_page()


@app.post("/")
def upload():
    if job["started"]:
        return upload_page("Still building the last model. Try again when it's done."), 409
    try:
        photos, camera, blurry_names = read_photos([file for file in request.files.getlist("photos") if file.filename])
    except ValueError as problem:
        return upload_page(str(problem)), 400
    if blurry_names:
        job["asking"] = photos, camera, ", ".join(blurry_names)
        return upload_page(blurry_names=", ".join(blurry_names), ask=len(blurry_names))
    return start(photos, camera, "")


@app.post("/proceed")
def proceed():
    """Build with the blurry photos after all."""
    if job["started"]:
        return redirect("/model", 303)  # the button was pressed twice
    if not job["asking"]:
        return redirect("/", 303)
    return start(*job["asking"])


@app.get("/model")
def model():
    started = job["started"]
    if started:
        return upload_page(minutes=int((time.monotonic() - started) / 60), blurry_names=job["blurry"])
    if job["error"]:
        return upload_page(job["error"], blurry_names=job["blurry"]), 400
    return job["page"] or redirect("/")


@app.errorhandler(413)
def too_big(_):
    return upload_page(f"Those photos are too big. The limit is {MOST_MB} MB in total."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, threaded=False)
