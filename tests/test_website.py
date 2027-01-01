import io
import time

import numpy as np
import pytest
from PIL import Image

import website


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(website, "job", {"started": None, "page": None, "error": None, "blurry": "", "asking": None})
    return website.app.test_client()


def picture(pixels, zoom=None, model=None, kind="JPEG"):
    """An image file in memory, with the camera details a phone would save."""
    exif = Image.Exif()
    if model:
        exif[0x0110] = model
    if zoom:
        exif.get_ifd(0x8769)[0xA405] = zoom
    file = io.BytesIO()
    Image.fromarray(pixels).save(file, kind, exif=exif)
    file.seek(0)
    return file


def send(client, *files):
    return client.post("/", data={"photos": [(file, f"{i}.jpg") for i, file in enumerate(files)]})


def wait_for_model(client):
    for _ in range(600):
        answer = client.get("/model")
        if b"Building your model" not in answer.data:
            return answer
        time.sleep(0.1)
    raise TimeoutError


BLANK = np.full((90, 120, 3), 128, np.uint8)


def test_home_page_has_an_upload_form(client):
    assert b'type="file"' in client.get("/").data


@pytest.mark.parametrize("files, message", [
    ([picture(BLANK)], b"Choose between 2 and 40"),
    ([picture(BLANK) for _ in range(41)], b"Choose between 2 and 40"),
    ([io.BytesIO(b"not a photo"), picture(BLANK)], b"Could not read"),
    ([picture(BLANK), picture(BLANK[:80])], b"same camera"),
    ([picture(BLANK, zoom=24), picture(BLANK, zoom=48)], b"same camera"),
])
def test_bad_uploads_get_a_clear_message(client, files, message):
    answer = send(client, *files)
    assert answer.status_code == 400
    assert message in answer.data


def test_photos_that_do_not_match_get_a_clear_message(client):
    assert send(client, picture(BLANK), picture(BLANK)).location == "/model"
    answer = wait_for_model(client)
    assert answer.status_code == 400
    assert b"Too few matches" in answer.data


def test_a_crash_is_reported_and_the_next_upload_still_works(client, monkeypatch):
    monkeypatch.setattr(website, "build", lambda *_: 1 / 0)
    for _ in range(2):
        assert send(client, picture(BLANK), picture(BLANK)).status_code == 303
        assert b"Something went wrong" in wait_for_model(client).data


def test_only_one_model_at_a_time(client):
    website.job["started"] = time.monotonic() - 130
    assert b"2 minutes so far" in client.get("/model").data
    answer = send(client, picture(BLANK), picture(BLANK))
    assert answer.status_code == 409
    assert b"Still building" in answer.data


def test_blurry_photos_wait_until_you_say_to_proceed(client, monkeypatch):
    built = []
    monkeypatch.setattr(website, "blurry", lambda photos: [0, 2])
    monkeypatch.setattr(website, "build", lambda photos, camera, names: built.append((len(photos), names)) or "the model")
    files = [(picture(BLANK), name) for name in ("a.jpg", "b.jpg", "<b>c.jpg", "d.jpg")]
    page = client.post("/", data={"photos": files}).data
    # In order of name, and a file name can't add anything to the page itself.
    assert b"These 2 photos look blurry: &lt;b&gt;c, b." in page
    assert b"Proceed anyway" in page
    assert not built and client.get("/model").location == "/"

    assert client.post("/proceed").location == "/model"
    assert wait_for_model(client).data == b"the model"
    assert built == [(4, "<b>c, b")]
    assert client.post("/proceed").location == "/"  # nothing left to proceed with
    assert len(built) == 1


def test_new_photos_replace_the_ones_that_were_waiting(client, monkeypatch):
    monkeypatch.setattr(website, "build", lambda photos, camera, names: f"{len(photos)} photos")
    monkeypatch.setattr(website, "blurry", lambda photos: [0])
    assert b"This photo looks blurry: 0." in send(client, *[picture(BLANK) for _ in range(4)]).data
    monkeypatch.setattr(website, "blurry", lambda photos: [])
    assert send(client, picture(BLANK), picture(BLANK)).status_code == 303
    assert wait_for_model(client).data == b"2 photos"
    assert client.post("/proceed").location == "/"


def test_no_model_yet_goes_to_the_upload_form(client):
    assert client.get("/model").location == "/"


def test_zoom_in_the_photo_sets_the_lens(monkeypatch):
    monkeypatch.setattr(website, "my_camera", lambda: None)
    photo, camera = website.read_photo(picture(np.zeros((300, 400, 3), np.uint8), zoom=24))
    K, _, _, source = website.choose_lens(photo, camera)
    assert K[0, 0] == pytest.approx(24 / 43.27 * 500)
    assert source == "estimated from the photo"


def test_measured_lens_is_only_used_for_the_same_camera_and_zoom(monkeypatch):
    lens = {"f": 300, "cx": 201, "cy": 149, "curve": [0.1, 0, 0], "reach": 200, "width": 400, "height": 300}
    monkeypatch.setattr(website, "my_camera", lambda: ("Phone", 24, 400, 300))
    monkeypatch.setattr(website, "my_lens", lambda: lens)

    def lens_for(shape, **details):
        return website.choose_lens(*website.read_photo(picture(np.zeros((*shape, 3), np.uint8), **details)))

    K, curve, reach, source = lens_for((300, 400), model="Phone", zoom=24)
    assert (K[0, 0], K[0, 2], K[1, 2], reach, source) == (300, 201, 149, 200, "measured")
    K, *_, source = lens_for((400, 300), model="Phone", zoom=24)  # held upright
    assert (K[0, 2], K[1, 2], source) == (149, 201, "measured")
    assert lens_for((300, 400), model="Phone", zoom=48)[3] != "measured"
    assert lens_for((300, 400), model="Other", zoom=24)[3] != "measured"


def test_two_views_of_a_scene_come_back_as_a_3d_page(client):
    """Bright blobs at different depths, seen from two places."""
    import cv2
    rng = np.random.default_rng(0)
    f = 26 / 43.27 * 1000
    X = rng.uniform([-3, -2, 4], [3, 2, 8], size=(400, 3))
    sizes, colours = rng.uniform(.02, .06, 400), rng.integers(60, 255, (400, 3)).tolist()
    files = []
    for shift in (0, 0.4):
        view = np.zeros((600, 800, 3), np.uint8)
        for (x, y, z), size, colour in zip(X[:], sizes, colours):
            centre = (int(16 * (f * (x - shift) / z + 399.5)), int(16 * (f * y / z + 299.5)))
            cv2.circle(view, centre, int(16 * f * size / z), colour, -1, cv2.LINE_AA, shift=4)
        files.append(picture(view, kind="PNG"))
    assert send(client, *files).status_code == 303
    answer = wait_for_model(client)
    assert answer.status_code == 200
    assert b"3D points" in answer.data and b"guessed" in answer.data
