# Visual Odometry from Scratch

Estimate a camera's path from video using classical geometry. No deep learning, no GPU.
Main result: stereo visual odometry with bundle adjustment, evaluated on KITTI.

This is a student portfolio project. The owner must be able to explain every part of it
in an interview, so correctness and understanding matter more than speed of delivery.

## Current status

**Current milestone: none in progress (M8 is optional; M1 is still open).** Update this line when a milestone's check passes. (M0 done 2026-12-23, M2 done 2026-12-24, M3 done 2026-12-24: median rotation error on 04 = 0.0288 deg/frame, M4 done 2026-12-26: 07 has the right shape, 1.31 % / 1.361 deg/100m, scale from ground truth (1.07 % / 1.163 since the 2026-12-27 fix below), M5 done 2026-12-26: stereo on 07 = 2.21 % / 1.528 deg/100m, on 04 = 1.55 % / 0.641 deg/100m, no ground truth used, M6 done 2026-12-27: lower error than M5 on all of 00, 04, 05, 07, M7 done 2026-12-27: public clone installs from the README and passes all 115 tests, M9 done 2026-12-27: whole-path error on 00 10.52 -> 2.26 m, on 05 4.17 -> 1.17 m.)

Open items to come back to:
- M1 not passed: RMS 1.124 px vs target 0.5 px (Android phone, landscape, 1080p, 2026-12-27;
  the 2026-12-24 portrait video gave 0.868). K is stable (fx 1417, before 1423). Cause: the
  printed board is bent. Letting OpenCV estimate its shape (calibrateCameraRO, one-off check)
  gave 0.61 px, with the same 1.6 mm bend in both halves of the video. To pass: glue the board to
  glass or stiff board and re-record. Demo videos must be landscape, same video settings.
- Add a tilt/coverage warning to `scripts/calibrate.py`.
- `scripts/download_kitti.py` can overwrite a `calib.txt` copied in while it runs.
- Stereo (M5) fixed the three monocular heading jumps on 07 (truck at 638-644, 732, 1030), but
  heading still drifts by 8.4 deg over the sequence.
- M6 results, translation / rotation in deg/100m, no ground truth used. M5 = configs/stereo.yaml,
  M6 = configs/stereo_ba.yaml:
  00: 2.50 % / 1.064 -> 1.51 % / 0.575.  04: 1.55 % / 0.641 -> 0.96 % / 0.525.
  05: 1.67 % / 0.812 -> 1.05 % / 0.440.  07: 2.21 % / 1.528 -> 1.41 % / 0.829.
  With BA off but keyframes kept: 07 = 1.81 % / 1.032, 04 = 0.84 % / 0.611, so on 04 BA helps
  rotation but not translation. Not measured on 00 and 05.
- BA is slow, mostly SciPy's lsmr solver: 00 took 1083 s (4.2 frames/s) with other jobs running.
- Fixed 2026-12-27: when recoverPose picks the rotation 180 deg off, `relative_pose` now uses the
  essential matrix's other rotation instead of dropping the frame. Dropped frames had cost 25-28
  deg of turning on the phone walk (gap 8.6 % -> 1.7 %) and a 1 deg turn at 07 frame 732. Only
  monocular code is affected; 04 is unchanged and the stereo results do not use it.
- Final results, run once each from commit ffe138e on 2026-12-27, M5 -> M6:
  09: 2.38 % / 0.740 -> 1.55 % / 0.517.  10: 1.22 % / 0.813 -> 1.00 % / 0.615.
  Do not change settings and re-run 09 or 10. README and results table are done
  (`scripts/results_table.py`). Phone demo works on a walk around a house (2026-12-27): right
  shape, gap 1.7 % of the path, 2 of 626 frames weak.
  The demo video shows a house and a number plate: do not publish it without asking.

- M9 results (configs/stereo_slam.yaml, no setting tuned), whole-path RMS M6 -> SLAM: 00 10.52 ->
  2.26 m, 05 4.17 -> 1.17, 07 2.50 -> 0.69, 09 6.90 -> 2.91 (3 loops). 04 and 10 have no loops and
  are identical to M6. 09 and 10 were run once: do not tune and re-run them.
  All 512 loops on 00, 05, 07 are within 1.3 m of ground truth. Not investigated: on 00 they
  differ from it by 0.76 m (median), on 05 by 0.12 m. Loop closure runs after tracking and does
  not move landmarks. It may now be called SLAM.

## How to work with me

- Work on the current milestone only. Do not build ahead.
- Before coding, explain the idea in plain words and list the files you will change.
- I write the first version of these myself: triangulation, pose chaining, and the bundle
  adjustment residual. Give me the function signature, a docstring and a failing test, then
  review what I write. Write them for me only if I ask.
- When something fails, find the cause before changing parameters. Say what the evidence is.
- Finish by running the tests, reporting the real output, and asking me 2-3 interview-style
  questions about what we built.

## Milestones

| ID | Build | Done when |
|---|---|---|
| M0 | Repo, pose helpers, synthetic camera test | Test recovers a known path, and fails if the inverse is removed |
| M1 | Checkerboard calibration from phone video | Reprojection error < 0.5 px |
| M2 | KITTI loader, ground-truth plot | Sequence 07 plots as a loop that nearly closes |
| M3 | ORB matching, RANSAC, essential matrix | Median rotation error on 04 < 0.1 deg per frame |
| M4 | Monocular path, metrics | 07 has the right shape; labelled "scale from ground truth" |
| M5 | Stereo depth + PnP | Translation error on 07 < 5%, no ground truth used |
| M6 | Keyframes + sliding-window bundle adjustment | Lower error than M5 on most development sequences |
| M7 | Phone video demo, README, results table | A stranger can run it from the README |
| M8 | Optional: C++17 core | Path closely matches Python; both timed |
| M9 | Optional: loop closure | Error on 00 or 05 clearly drops after a loop |

M1 does not need KITTI and can be done at any time after M0. The numeric targets are project
goals, not published benchmarks. If one is missed, report the real number.

## Conventions (do not change)

- `T_a_b` maps points from frame b to frame a: `p_a = T_a_b @ p_b`. All poses are 4x4 float64.
- Stored trajectory poses are `T_w_c` (camera to world). The first pose is the identity.
- Camera axes: x right, y down, z forward. Plot the path from above as x against z.
- Pixels are `(u, v)` = `(column, row)`. Point arrays have shape `(N, 2)` or `(N, 3)`.
- Units: metres, pixels, radians. Convert to degrees only for display.

### Pose chaining: the most likely bug

`cv2.recoverPose(E, pts_prev, pts_curr, K)` returns R, t with `x_curr = R @ x_prev + t`,
which is `T_curr_prev`. `cv2.solvePnP` with 3D points in the previous camera frame returns the
same thing. Both must be inverted before chaining:

```python
T_w_curr = T_w_prev @ np.linalg.inv(T_curr_prev)
```

If the 3D points are in the world frame, PnP returns `T_c_w`, so `T_w_c = inv(T_c_w)` with no
chaining. State in a comment which frame the 3D points are in.

### Scale

- Monocular translation from `recoverPose` has unit length. It is a direction, not a distance.
- Monocular KITTI runs may borrow the step length from ground truth, but every table, plot
  and filename must then say `scale from ground truth`.
- Stereo code must never read ground-truth poses. Only `vo/metrics.py`, plotting code and the
  labelled monocular mode may load them.

## Disk space

The machine runs Ubuntu with about 15 GB free. Never download or extract the full 22 GB image zip.
Fetch single sequences with `scripts/download_kitti.py`. Do not save debug images for whole
sequences, and check `df -h .` before writing anything larger than 500 MB.

## KITTI facts

- `data/kitti/sequences/XX/image_0` is left grayscale and `image_1` is right grayscale.
- `calib.txt` holds 3x4 projection matrices P0-P3. Images are already rectified, so do not
  undistort them. `K = P0[:, :3]`, `baseline = -P1[0, 3] / P1[0, 0]` (about 0.54 m).
- `data/kitti/poses/XX.txt` has 12 numbers per line: a row-major 3x4 `T_w_c` of the left camera.
  Only sequences 00-10 have ground truth.
- Quick tests: 04. Development and tuning: 07, 00, 05. Final results only: 09, 10.
  **Never tune on 09 or 10.** Use the same config for every sequence in a results table.

## Stack

Python 3.12, `opencv-python>=4.14,<5`, NumPy, SciPy, Matplotlib, PyYAML, evo, pytest, ruff.
Ask before adding a dependency. Do not add PyTorch, ROS or Docker.
Do not use an existing VO/SLAM library for the pipeline: building it is the point.

## Layout

```text
configs/          one YAML per experiment
vo/geometry.py    poses, projection, triangulation
vo/calibration.py checkerboard detection and camera calibration (M1)
vo/dataset.py     KITTI and video loaders
vo/features.py    detection and matching
vo/motion.py      essential matrix, PnP
vo/stereo.py      stereo matching and depth
vo/mapping.py     keyframes, 3D points
vo/bundle.py      sliding-window bundle adjustment
vo/loop.py        place recognition, loop verification and correction (M9)
vo/posegraph.py   pose graph optimisation (M9)
vo/pipeline.py    joins the steps; no maths here
vo/metrics.py     KITTI segment error
scripts/          download_kitti.py, calibrate.py, run.py, evaluate.py, plot.py
tests/            synthetic tests, no dataset needed
data/             gitignored
results/          gitignored, except results/final/
```

## Commands

`download_kitti.py` already exists. Build the other scripts to match these interfaces.

```bash
source .venv/bin/activate
pytest -q
ruff check . && ruff format .
python scripts/download_kitti.py "LINK" --sequences 04 07 --dry-run  # I supply LINK
python scripts/run.py --config configs/stereo.yaml --sequence 07    # from M4
python scripts/evaluate.py --sequence 07 --estimate results/07.txt  # from M4
evo_traj kitti results/07.txt --ref=data/kitti/poses/07.txt -p --plot_mode=xz
evo_ape kitti data/kitti/poses/07.txt results/07.txt -a             # stereo
evo_ape kitti data/kitti/poses/07.txt results/07.txt -as            # monocular, fits scale
```

## Starting settings

Put these in configs, not in code. They are starting points, not tuned values.

- ORB: 2000 features, spread over an image grid so they do not cluster
- Ratio test: 0.75 with Hamming distance
- Essential matrix RANSAC: threshold 1.0 px, confidence 0.999
- PnP RANSAC: reprojection error 2.0 px, then refine on the inliers
- Stereo: row difference <= 1 px, disparity > 1 px
- Bundle adjustment: 5 keyframes, Huber loss, first keyframe held fixed, sparse Jacobian.
  Use stereo observations, otherwise scale can drift.

## Code rules

- Every geometry function has a synthetic test with a known answer, including noise and outliers.
- Seed all randomness (`np.random.default_rng(seed)`, `cv2.setRNGSeed`).
- Docstrings state the array shapes and the coordinate frame of every input and output.
- Handle weak frames openly: if there are fewer than 30 inliers or almost no pixel motion, log it
  and use the documented fallback. Never hide a failure.
- Log matches, inliers and median reprojection error for every frame.
- Type hints on public functions. Prefer short functions to classes.

## Results honesty

- Report only numbers produced by a command in this repo, with the config used.
- Report failures and bad sequences too. Do not leave a sequence out of a table silently.
- Call it "visual odometry". Say "SLAM" only after M9 works.

## Git

- One branch per milestone, small commits. Commit or push only when I ask.
- Never commit KITTI images, phone videos or `.venv`.
- After each milestone, remind me to add an entry to `NOTES.md`. I write it myself.
- README must credit KITTI (CC BY-NC-SA 3.0, non-commercial).
