# Stereo visual SLAM from scratch

Estimates a camera's path from video using classical geometry: no deep learning, no GPU, and no
existing VO or SLAM library. It tracks a stereo camera with sliding-window **bundle adjustment**,
then recognises places it has seen before and corrects the path with **loop closure**. Evaluated
on the KITTI odometry benchmark.

![The estimated path drawing itself beside the true one on KITTI sequence 00](results/final/00.gif)

*KITTI sequence 00, 3.7 km, using only the two cameras. The gap that opens up is drift. At the end,
loop closure pulls the path into place.*

## Results

<!-- results:start -->
**Whole path:** RMS position error after the best rigid fit.

| Sequence | Used for | Stereo + PnP | + bundle adjustment | + loop closure (SLAM) |
|---|---|---|---|---|
| 00 | development | 28.53 m | 10.52 m | 2.26 m |
| 04 | development | 1.66 m | 0.81 m | 0.81 m |
| 05 | development | 9.91 m | 4.17 m | 1.17 m |
| 07 | development | 5.11 m | 2.50 m | 0.69 m |
| 09 | **final test** | 14.99 m | 6.90 m | 2.91 m |
| 10 | **final test** | 3.01 m | 2.19 m | 2.19 m |

**KITTI segment error:** translation, then rotation in deg/100m, over 100-800 m.

| Sequence | Used for | Stereo + PnP | + bundle adjustment | + loop closure (SLAM) |
|---|---|---|---|---|
| 00 | development | 2.50 %, 1.064 | 1.51 %, 0.575 | 1.04 %, 0.432 |
| 04 | development | 1.55 %, 0.641 | 0.96 %, 0.525 | 0.96 %, 0.525 |
| 05 | development | 1.67 %, 0.812 | 1.05 %, 0.440 | 0.60 %, 0.283 |
| 07 | development | 2.21 %, 1.528 | 1.41 %, 0.829 | 0.66 %, 0.419 |
| 09 | **final test** | 2.38 %, 0.740 | 1.55 %, 0.517 | 1.42 %, 0.472 |
| 10 | **final test** | 1.22 %, 0.813 | 1.00 %, 0.615 | 1.00 %, 0.615 |

Lower is better. No ground truth is used to estimate the paths. The same settings for
every sequence: `configs/stereo.yaml`, `configs/stereo_ba.yaml`, `configs/stereo_slam.yaml`.
Made by `python scripts/results_table.py`.
<!-- results:end -->

Settings were chosen while looking at the development sequences only. Sequences 09 and 10 were
run once with each method, after its settings were fixed. These are this project's own measurements with the KITTI segment metric,
not an official benchmark submission. More plots are in [results/final](results/final).

## How it works

1. **Features** (`vo/features.py`): ORB corners spread over an image grid, matched by Hamming
   distance with a ratio test.
2. **Stereo depth** (`vo/stereo.py`): the images are rectified, so a point is on the same row in
   both. Its sideways shift `d` gives the depth `Z = f B / d` in metres.
3. **Motion** (`vo/motion.py`): PnP with RANSAC finds the camera pose from 3D points of the last
   keyframe and where they appear now.
4. **Keyframes** (`vo/mapping.py`): a frame becomes a keyframe after enough movement. Errors add
   up per keyframe instead of per frame.
5. **Bundle adjustment** (`vo/bundle.py`): the last 5 keyframes and their shared 3D points are
   refined together, with a sparse Jacobian and Huber weights.
6. **Loop closure** (`vo/loop.py`, `vo/posegraph.py`): keyframes that look alike (bags of visual
   words) are checked with PnP in both directions. Verified loops join a pose graph, which spreads
   the error over the whole loop. This runs once, after tracking has finished.

Scale comes from the stereo baseline. The stereo code never reads ground truth, and a test checks
this. A monocular mode (essential matrix) is also included. It borrows step lengths from ground
truth, so its files are labelled `scale_from_ground_truth` and it is not in the table.

## Setup

Needs Python 3.12 or newer.

```bash
git clone https://github.com/shet-anirudh/Visual_Odometry_AS.git
cd Visual_Odometry_AS
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                      # synthetic tests, no dataset needed
```

## Run it on KITTI

From the [KITTI odometry page](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) download
the calibration files and the ground truth poses (both small), and arrange them like this:

```text
data/kitti/poses/07.txt
data/kitti/sequences/07/calib.txt
data/kitti/sequences/07/times.txt
```

The grayscale images are one 22 GB zip. This script fetches only the sequences you name. `LINK`
is the link to that zip, which KITTI gives you after you ask for the download.

```bash
python scripts/download_kitti.py "LINK" --sequences 07 --dry-run   # shows the size (0.6 GB)
python scripts/download_kitti.py "LINK" --sequences 07

python scripts/run.py --config configs/stereo_ba.yaml --sequence 07
python scripts/evaluate.py --sequence 07 --estimate results/07_ba.txt
python scripts/plot.py --sequence 07 --estimate results/07_ba.txt --label "stereo VO + BA"
```

For loop closure use `configs/stereo_slam.yaml` (it writes `results/07_slam.txt`), and for the
version without bundle adjustment `configs/stereo.yaml` (`results/07.txt`).
Sequence 07 has 1101 frames and took under 4 minutes with bundle adjustment on a 4-core CPU.

## Make the animations

After running a sequence with `configs/stereo_ba.yaml`:

```bash
python scripts/animate.py gif --sequence 07     # results/final/07.gif
python scripts/animate.py video --sequence 07   # results/07_demo.mp4
```

The video shows the camera view with tracked points (green: used, red: rejected) above the
growing path. Install `ffmpeg` first to get a small file that plays in browsers. It contains
KITTI images, so it is not in this repository; credit KITTI if you share it.

## Run it on a phone video

```bash
python scripts/calibrate.py --video data/phone/calibration.mp4   # checkerboard video
python scripts/demo.py --video data/phone/demo.mp4
```

![Path of a walk around a house, unknown scale](results/final/phone_walk.png)

*A two-minute hand-held walk around a house, ending near where it began: the gap is 1.7 % of the
path length. There is no ground truth, so this shows shape only.*

`configs/phone_camera.yaml` is the author's phone, held in landscape. For another phone, calibrate first and record
the demo with the same orientation and resolution. One camera cannot measure distance, so the
output is labelled `unknown_scale`: it shows the shape of a walk at steady speed.

## Known limitations

- **Loop closure is not live.** It corrects the path after the drive, and moves only the camera
  poses, not the 3D points.
- **No loop, no help.** Sequences 04 and 10 never return to a place, so their error is unchanged
  and drift simply builds up.
- **Not real time.** Bundle adjustment ran at 3-5 frames/s; KITTI records 10 frames/s.
- **Bundle adjustment does not improve everything.** On 04 it improved rotation, but translation
  was slightly better with keyframes alone (0.84 % against 0.96 %). On 10 it reduced drift over
  long stretches, but not translation error over 100 m (0.93 % against 0.80 % without it).
- **Phone calibration misses its goal:** 1.12 px reprojection error against a goal of 0.5 px.
  The printed board was not flat. Focal length agrees within 0.6 % with an earlier calibration.
- **The phone path has no real distances.** Every step counts as the same length, so walking
  slower or turning on the spot distorts the shape.
- **Weak frames.** With fewer than 30 inliers the last motion is repeated; every such frame is
  listed in the output and in the per-frame CSV.

## Credits

Images, calibration and ground truth: [KITTI Vision Benchmark
Suite](https://www.cvlibs.net/datasets/kitti/), licensed [CC BY-NC-SA
3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) (non-commercial). No KITTI images are
included in this repository.

A. Geiger, P. Lenz and R. Urtasun, "Are we ready for Autonomous Driving? The KITTI Vision
Benchmark Suite", CVPR 2012.
