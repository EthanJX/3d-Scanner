# 3D Scanner

Turns two overlapping photos into a 3D point cloud, and works out how the camera moved between them.

![Point cloud of Sceaux Castle and the two camera positions, rebuilt from two photos](docs/viewer.png)

**Status: the two-photo version works.** I'm building this with AI, one step at a time, testing each part and learning the maths behind it. New work happens on the `step-by-step` branch.

## Results

I ran it on every neighbouring pair of the [Sceaux Castle photos](https://github.com/openMVG/ImageDataset_SceauxCastle) and compared the camera movement with [COLMAP](https://colmap.github.io), the standard open-source tool. My target was under 0.5° of rotation error and under 2° of direction error. Nine of the ten pairs meet it.

| Photos | Matches | 3D points | Average miss | Rotation error | Direction error |
|---|---|---|---|---|---|
| 7100 and 7101 | 4828 | 3871 | 0.20 px | 0.32° | 0.24° |
| 7101 and 7102 | 5413 | 4533 | 0.20 px | 0.12° | 0.16° |
| 7102 and 7103 | 5172 | 4422 | 0.19 px | 0.25° | 0.35° |
| 7103 and 7104 | 3941 | 3294 | 0.18 px | 0.04° | 0.12° |
| 7104 and 7105 | 3441 | 2850 | 0.18 px | 0.13° | 0.24° |
| 7105 and 7106 | 3124 | 2517 | 0.21 px | 0.18° | 0.57° |
| 7106 and 7107 | 3029 | 2353 | 0.22 px | 0.09° | 0.42° |
| 7107 and 7108 | 3133 | 2332 | 0.24 px | 0.02° | 0.09° |
| 7108 and 7109 | 1355 | 802 | 0.20 px | 0.30° | 1.20° |
| 7109 and 7110 | 671 | 302 | 0.28 px | **1.28°** | **5.00°** |

**Average miss** is how far each 3D point lands from where the photos saw it. It only covers the matches the program kept, so a small number doesn't prove the camera is right. The last pair shows that.

### The pair that misses the target

7109 and 7110 have the fewest matches, and more than half of them are wrong. Letting RANSAC run for longer when few matches agree cut the errors from 3.4° and 19° to 1.28° and 5.00°. The rest doesn't look fixable from two photos: the camera that fits them best is about 1.4° and 5.4° away from COLMAP's, and it fits these matches better than COLMAP's does. COLMAP uses all 11 photos, so adding a third photo is the way to settle it.

### Limits

- COLMAP is a very good estimate, not the exact truth.
- The lens settings (zoom and distortion) also come from COLMAP, so the comparison isn't fully independent.
- Two photos can't show real size, so only the direction of the camera's movement is compared.
- My own photos have no COLMAP answer to compare with, so they only get an average miss.

## Run it

```sh
git clone https://github.com/EthanJX/3d-Scanner.git
cd 3d-Scanner
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
git clone --depth 1 https://github.com/openMVG/ImageDataset_SceauxCastle data/sceaux
```

| Command | What it does |
|---|---|
| `python viewer.py` | Rebuilds the castle and saves `output/viewer.html`, which opens in any browser |
| `python reconstruct.py` | Prints the errors for the first pair |
| `python reconstruct.py --all` | Prints the results table above |
| `python photos.py` | Draws the matches in `output/matches.jpg` |
| `python -m pytest` | Runs the tests, which don't need the photos |

To use another pair, add the names: `python viewer.py 100_7104.JPG 100_7105.JPG`

### Use your own photos

I'm setting this up for my iPhone 18 Pro's main camera. The calibration code is tested on simulated photos, and calibrating the phone itself is my next step.

1. Run `python calibrate.py --board`, then print `output/checkerboard.pdf` and tape it to something flat.
2. Take 15 to 20 photos of the board from different angles, and put them in `data/my_photos/checkerboard`.
3. With the same camera settings, photograph your object, stepping sideways between shots. Put those in `data/my_photos/object`.
4. Run `python calibrate.py` to work out the lens settings.
5. Run `python reconstruct.py --mine --all` to compare the pairs, then `python viewer.py --mine IMG_1.JPG IMG_2.JPG` with the best one.

## How it works

| Step | File |
|---|---|
| 1. Correct the lens, find features (OpenCV's SIFT) and match them | `photos.py` |
| 2. Remove wrong matches with RANSAC | `ransac.py` |
| 3. Work out the geometry with the eight-point algorithm | `epipolar.py` |
| 4. Recover the camera's movement and triangulate the 3D points | `pose.py` |
| 5. Fine-tune everything with bundle adjustment (SciPy's solver) | `bundle.py` |
| 6. Compare with COLMAP | `reconstruct.py` |
| 7. Show the result in a browser | `viewer.py` |
| For your own photos: work out the lens settings (OpenCV) | `calibrate.py` |

The matching and geometry are written in this project instead of calling OpenCV's versions. `camera.py` and `scene.py` make a scene with known answers, which most of the tests check against.

## Progress

- [X] Camera projection
- [X] Triangulation
- [X] RANSAC
- [X] Eight-point algorithm
- [X] Camera pose recovery
- [X] Bundle adjustment error function
- [X] Reconstruct the castle from two photos
- [X] 3D viewer
- [X] Checkerboard calibration
- [ ] Calibrate my iPhone 18 Pro
- [ ] Reconstruct my own photos

## Built with

Python, NumPy, SciPy and OpenCV. Results are checked against COLMAP.

## Why I'm building this

As I take on bigger and more complex hardware projects at the University of Waterloo, I realized how useful it would be to have an accessible way to digitize physical parts and spaces. I'm building this 3D photo scanner to bridge the gap between the physical world and digital design—making it easier to model, iterate on, and troubleshoot real-world components. It's also a great chance to push my skills by combining software, optics, and hardware into one practical tool.

## Credits

Sceaux Castle photos © 2012 Pierre Moulon. They are downloaded separately and aren't included here.
