"""Run visual odometry on a KITTI sequence and save the trajectory .

    python scripts/run.py --config configs/stereo.yaml --sequence 07
    python scripts/run.py --config configs/stereo_ba.yaml --sequence 07
    python scripts/run.py --config configs/stereo_slam.yaml --sequence 07
    python scripts/run.py --config configs/mono.yaml --sequence 07

Stereo writes results/07.txt, 07_frames.csv and 07.yaml, and never reads ground truth.
With bundle adjustment the stem is 07_ba, with loop closure 07_slam, so all are kept. Loop
closure also writes 07_slam_loops.csv, one row per loop, including the rejected ones.
Monocular borrows its step lengths, so its files say so:
    07_mono_scale_from_ground_truth.txt         poses T_w_c, KITTI format
    07_mono_scale_from_ground_truth_frames.csv  matches, inliers, epipolar error per frame
    07_mono_scale_from_ground_truth.yaml        the config used
"""

import argparse
import csv
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vo.dataset import KITTI_ROOT, load_kitti_sequence, save_poses  # noqa: E402
from vo.metrics import ground_truth_step_lengths  # noqa: E402
from vo.pipeline import (  # noqa: E402
    run_monocular,
    run_stereo,
    run_stereo_ba,
    run_stereo_slam,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--root", type=Path, default=KITTI_ROOT)
    parser.add_argument("--verbose", action="store_true", help="print every frame")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s"
    )

    config = yaml.safe_load(args.config.read_text())
    mode = config.get("mode")
    if mode not in ("mono", "stereo", "stereo_ba", "stereo_slam"):
        sys.exit(f"{args.config}: unknown mode {mode!r}")
    if mode == "mono" and config.get("scale") != "ground_truth":
        sys.exit(f"{args.config}: monocular mode needs 'scale: ground_truth'")
    seq = load_kitti_sequence(args.sequence, args.root)

    start = time.perf_counter()
    if mode == "stereo":
        poses, rows = run_stereo(seq.left, seq.right, seq.calib, config)
        name, title = args.sequence, "stereo, no ground truth used"
    elif mode == "stereo_ba":
        poses, rows = run_stereo_ba(seq.left, seq.right, seq.calib, config)
        name = f"{args.sequence}_ba"
        title = "stereo with bundle adjustment, no ground truth used"
    elif mode == "stereo_slam":
        tracking = yaml.safe_load(Path(config["tracking"]).read_text())
        poses, rows, loops = run_stereo_slam(seq.left, seq.right, seq.calib, tracking, config)
        config["tracking_settings"] = tracking  # saved too, so the record is complete
        name = f"{args.sequence}_slam"
        title = "stereo SLAM, no ground truth used"
    else:
        # The labelled monocular mode is the only place a run may read ground truth.
        lengths = ground_truth_step_lengths(args.sequence, args.root)
        if len(lengths) != len(seq) - 1:
            sys.exit(f"{len(seq)} images but {len(lengths) + 1} ground-truth poses")
        poses, rows = run_monocular(seq.left, seq.calib.K, lengths, config)
        name = f"{args.sequence}_mono_scale_from_ground_truth"
        title = "monocular, SCALE FROM GROUND TRUTH"
    elapsed = time.perf_counter() - start

    stem = Path("results") / name
    save_poses(stem.with_suffix(".txt"), poses)
    if mode == "stereo_slam":
        stem.with_suffix(".yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        with stem.with_name(stem.name + "_loops.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["old_keyframe", "new_keyframe", "inliers", "similarity", "kept"])
            for loop in loops:
                writer.writerow([loop.old, loop.new, loop.inliers, round(loop.score, 3), loop.kept])
        print(
            f"loops: {sum(loop.kept for loop in loops)} used, "
            f"{sum(not loop.kept for loop in loops)} rejected by the pose graph"
        )
    else:
        shutil.copyfile(args.config, stem.with_suffix(".yaml"))
    log_path = stem.with_name(stem.name + "_frames.csv")
    with log_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    weak = [r for r in rows if not r["ok"]]
    inliers = [r["inliers"] for r in rows if r["ok"]]
    print(f"sequence {args.sequence}, {title}, config {args.config}")
    print(f"{len(poses)} poses in {elapsed:.0f} s ({len(rows) / elapsed:.1f} frames/s)")
    print(f"weak frames: {len(weak)} of {len(rows)}")
    groups: dict[str, list[int]] = {}
    for r in weak:
        key = f"{r['reason'].split(' (')[0]}; {r.get('fallback', 'hold pose')}"
        groups.setdefault(key, []).append(r["frame"])
    for key, frames in groups.items():
        print(f"  {key}: {len(frames)} frames, {frames}")
    if mode in ("stereo_ba", "stereo_slam"):
        print(f"keyframes: {1 + sum(r['keyframe'] for r in rows)}")
    if inliers:
        print(f"inliers on ok frames: median {np.median(inliers):.0f}, min {min(inliers)}")
    print(f"saved: {stem.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
