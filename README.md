# 3D Scanner

Turns overlapping photos into a solid-looking 3D model, and works out where the camera was for each one.

![3D model of Sceaux Castle and the 11 camera positions, rebuilt from 11 photos](docs/viewer.png)

**Status: it works with two photos or many.** I'm building this with AI, one step at a time, testing each part and learning the maths behind it. New work happens on the `step-by-step` branch.

## Results

### A real courtyard, checked with a laser scanner

[ETH3D](https://www.eth3d.net) supplies 38 photos of a courtyard, with camera positions its authors lined up with a laser scan. I gave this scanner and [COLMAP](https://colmap.github.io), the standard open-source tool, the same photos and lens settings:

| Courtyard, 38 photos | This scanner | COLMAP |
| --- | --- | --- |
| Photos placed | 38 of 38 | 38 of 38 |
| Position error, average | 1.22 cm | 0.49 cm |
| Position error, worst | 5.85 cm | 1.29 cm |
| Rotation error, average | 0.093° | 0.039° |
| Rotation error, worst | 0.224° | 0.114° |
| Time on my Mac (M2) | 5.2 minutes | 6.0 minutes |

The two farthest cameras are 14 m apart. COLMAP is about 2.5 times more accurate. The times aren't a like-for-like race: COLMAP matched every pair of photos, without a graphics card, while this scanner only matched the pairs that looked alike. Mine takes longer when the Mac is busy. Both used photos shrunk to half size, and the times don't include that or the dense step.

### A row of castle photos

I ran it on the [Sceaux Castle photos](https://github.com/openMVG/ImageDataset_SceauxCastle) and compared the camera movement with COLMAP's. My target was under 0.5° of rotation error and under 2° of direction error between neighbouring photos.

With all 11 photos together, it places all 11 cameras and finds 18,223 3D points, with an average miss of 0.44 px, in about a minute on my Mac. Every pair of neighbouring cameras is within 0.03° of COLMAP's rotation and 0.17° of its direction.

### All the way round an object

When you walk in a circle, small errors build up and the two ends don't meet. So the program takes a quick look for familiar spots in every pair of photos, which finds the way back to the start, and then adjusts everything together.

I tested it on [Temple Ring](https://vision.middlebury.edu/mview/data/): 47 photos taken by a robot arm all the way round a small model temple, with the true camera positions supplied. They aren't in walking order, and some are upside down.

| Temple Ring | Result |
| --- | --- |
| Photos placed | 47 of 47 |
| Camera position error | 0.9 mm on average, 3.5 mm at worst |
| Camera rotation error | 0.15° on average, 0.36° at worst |

To see how much closing the loop matters, I made the lens settings 6% wrong and removed the matches that join the ends. The ends were then 3.1° out. With those matches, they were 0.04° out.

### Filling in the surfaces

The matched points alone leave gaps, so a dense step then finds a depth for nearly every pixel. The castle goes from 18,223 points to about 1 million. Where a matched point gives a depth to compare with, 97 to 98% of them get one in the three photos I checked, and it's within 1% about 99% of the time. Matched points sit on detailed spots, so expect worse on plain surfaces.

### Cutting away the floor

If the photos go round one item, the model page opens with only that item, and a button brings everything else back. The program finds the spot every photo looks at, finds the floor or table there with RANSAC, and keeps what stands on it.

I looked at the result on each set of photos I have:

| Photos | What it did |
| --- | --- |
| My shoes on a wooden floor | Kept both shoes, with a few scraps of floor at the edges. Lost the ends of the laces lying on the floor |
| Temple Ring | Cut away the table it stands on |
| My telescope on the ground | Kept the tripod legs, which were the main parts the dense step had captured |
| Castle and courtyard | Left whole, because there's no single item |

### Two photos at a time

With only two photos to work from, nine of the ten pairs meet the target.

| Photos        | Matches | 3D points | Average miss | Rotation error | Direction error |
| ------------- | ------- | --------- | ------------ | -------------- | --------------- |
| 7100 and 7101 | 4828    | 3871      | 0.20 px      | 0.32°          | 0.24°           |
| 7101 and 7102 | 5413    | 4533      | 0.20 px      | 0.12°          | 0.16°           |
| 7102 and 7103 | 5172    | 4422      | 0.19 px      | 0.25°          | 0.34°           |
| 7103 and 7104 | 3941    | 3294      | 0.18 px      | 0.04°          | 0.12°           |
| 7104 and 7105 | 3441    | 2850      | 0.18 px      | 0.13°          | 0.23°           |
| 7105 and 7106 | 3124    | 2516      | 0.17 px      | 0.18°          | 0.49°           |
| 7106 and 7107 | 3029    | 2353      | 0.22 px      | 0.09°          | 0.43°           |
| 7107 and 7108 | 3133    | 2332      | 0.24 px      | 0.02°          | 0.10°           |
| 7108 and 7109 | 1355    | 802       | 0.20 px      | 0.30°          | 1.20°           |
| 7109 and 7110 | 671     | 302       | 0.28 px      | **1.29°**      | **5.05°**       |

**Average miss** is how far each 3D point lands from where the photos saw it. It only covers the matches the program kept, so a small number doesn't prove the camera is right. The last pair shows that.

### The pair that misses the target

7109 and 7110 have the fewest matches, and more than half of them are wrong. Letting RANSAC run for longer when few matches agree cut the errors from 3.4° and 19° to 1.29° and 5.05°. The rest didn't look fixable from two photos: the camera that fits them best is about 1.4° and 5.4° away from COLMAP's, and it fits these matches better than COLMAP's does. Using all 11 photos settled it: the same pair is then 0.03° and 0.13° away.

### Limits

- For the castle, COLMAP is a very good estimate, not the exact truth. The lens settings (zoom and distortion) also come from COLMAP, so that comparison isn't fully independent.
- Photos alone can't show real size. The castle test only compares the direction of the camera's movement, and the temple and courtyard tests scale the model to fit the true positions first.
- Each photo is only matched with the next five and up to six lookalikes, so step sideways a little at a time.
- Blurry photos often can't be matched. The program names any that look much blurrier than the rest, but it can't tell if they all are.
- With a lens setting only 1% wrong, the courtyard's average position error went from 1.3 cm to 6.5 cm, so calibrating the camera matters.
- Closing the loop fixed up to 8° of drift in my tests. I haven't tried more than that.
- The dense step needs photos about 5 to 15° apart, and leaves holes in plain, shiny or see-through things. It makes a dense cloud of points, not a closed surface you could 3D print.
- Cutting away the floor needs a flat floor or table that shows on most sides of the item. It also cuts anything lower than about 3% of the distance to the camera, which is 1.5 cm from half a metre away.
- My own photos have no COLMAP answer to compare with, so they only get an average miss.

## Run it

```sh
git clone https://github.com/EthanJX/3d-Scanner.git
cd 3d-Scanner
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
git clone --depth 1 https://github.com/openMVG/ImageDataset_SceauxCastle data/sceaux
curl --create-dirs -o data/temple/templeRing.zip https://vision.middlebury.edu/mview/data/data/templeRing.zip
unzip data/temple/templeRing.zip -d data/temple
curl --create-dirs -o data/eth3d/courtyard.7z https://www.eth3d.net/data/courtyard_dslr_undistorted.7z
tar -xf data/eth3d/courtyard.7z -C data/eth3d  # on Linux, use 7z x
```

| Command                       | What it does                                                                   |
| ----------------------------- | ------------------------------------------------------------------------------ |
| `python viewer.py --all`      | Rebuilds the castle from all 11 photos and saves `output/viewer.html`          |
| `python viewer.py`            | The same, from only the first two photos                                       |
| `python combine.py`           | Compares the 11-photo model with COLMAP                                        |
| `python temple.py`            | Tests on Temple Ring. Add `--view` to see it in 3D too, which takes longer     |
| `python courtyard.py`         | Tests on the courtyard (about 5 minutes). Add `--colmap` to run COLMAP too, or `--view` to see it in 3D |
| `python reconstruct.py`       | Prints the errors for the first pair                                           |
| `python reconstruct.py --all` | Prints the two-photo results table above                                       |
| `python photos.py`            | Draws the matches in `output/matches.jpg`                                      |
| `python -m pytest`            | Runs the tests, which don't need the photos                                    |

### Upload photos on a web page

Run `python website.py`, open http://127.0.0.1:8000 and choose 2 to 40 JPG, PNG or HEIC photos. If any look blurry, it names them and asks whether to proceed. It combines the photos into one 3D model, which takes from a minute to more than 10, and shows it when it's ready. It runs only on your computer and doesn't keep the photos, and the model is gone once you stop the website. Without a calibrated camera, it estimates the lens from the zoom saved in the photo, which is less accurate.

### Choose other photos

To use another pair, add the names: `python viewer.py 100_7104.JPG 100_7105.JPG`

### Use your own photos

I calibrated my phone's main camera with 14 photos of the board, and the corners land an average of 0.71 px from where the lens settings predict. With those settings, two photos of my bookshelf gave 1,216 3D points with an average miss of 0.34 px. The board only reached 70% of the way to the photo's corners, so the program ignores anything farther out.

1. Run `python calibrate.py --board`, then print `output/checkerboard.pdf` and tape it to something flat.
2. Take 15 to 20 photos of the board from different angles, and put them in `data/my_photos/checkerboard`.
3. With the same camera settings, photograph your object, stepping sideways between shots. Put those in `data/my_photos/object`.
4. Run `python calibrate.py` to work out the lens settings.
5. Run `python viewer.py --mine --all` to combine them, then open `output/viewer.html`.

## How it works

| Step                                                              | File             |
| ----------------------------------------------------------------- | ---------------- |
| 1. Correct the lens, find features (OpenCV's SIFT) and match them | `photos.py`      |
| 2. Remove wrong matches with RANSAC                               | `ransac.py`      |
| 3. Work out the geometry with the eight-point algorithm           | `epipolar.py`    |
| 4. Recover the camera's movement and triangulate the 3D points    | `pose.py`        |
| 5. Fine-tune everything with bundle adjustment (SciPy's solver)   | `bundle.py`      |
| 6. Compare with COLMAP                                            | `reconstruct.py` |
| 7. Link matches across many photos and add cameras one at a time  | `combine.py`     |
| 8. Fine-tune all the cameras and points together                  | `adjust.py`      |
| 9. Find a depth for nearly every pixel                            | `dense.py`       |
| 10. Cut away the floor around an item                             | `item.py`        |
| 11. Show the result in a browser (WebGL)                          | `viewer.py`      |
| For your own photos: work out the lens settings (OpenCV)          | `calibrate.py`   |
| Upload page (Flask)                                               | `website.py`     |

The matching and geometry are written in this project instead of calling OpenCV's versions. `camera.py` and `scene.py` make a scene with known answers, which most of the tests check against.

## Progress

- [x] Camera projection
- [x] Triangulation
- [x] RANSAC
- [x] Eight-point algorithm
- [x] Camera pose recovery
- [x] Bundle adjustment error function
- [x] Reconstruct the castle from two photos
- [x] 3D viewer
- [x] Checkerboard calibration
- [x] Calibrate my iPhone 18 Pro
- [x] Reconstruct my own photos
- [x] Upload page
- [x] Combine more than two photos
- [x] Fill in the surfaces
- [x] Close the loop when walking all the way round
- [x] Test on a real place against a laser scan and COLMAP
- [x] Make it three times faster, from 17 minutes to 5 on the courtyard
- [x] Skip over blurry photos, and warn about them
- [x] Cut away the floor to leave only the item

## Built with

Python, NumPy, SciPy, OpenCV and Flask. Results are checked against COLMAP.

## Why I'm building this

As I take on bigger and more complex hardware projects at the University of Waterloo, I realized how useful it would be to have an accessible way to digitize physical parts and spaces. I'm building this 3D photo scanner to bridge the gap between the physical world and digital design—making it easier to model, iterate on, and troubleshoot real-world components. It's also a great chance to push my skills by combining software, optics, and hardware into one practical tool.

## Credits

Sceaux Castle photos © 2012 Pierre Moulon. The Temple Ring photos and camera positions are from the Middlebury multi-view stereo dataset (Seitz, Diebel, Scharstein, Curless and Szeliski). The courtyard photos and camera positions are from ETH3D (Schöps, Schönberger, Galliani, Sattler, Schindler, Pollefeys and Geiger, CVPR 2017), under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). All are downloaded separately and aren't included here.
