"""Run visual odometry on a KITTI sequence and save the trajectory (M4: monocular).

    python scripts/run.py --config configs/mono.yaml --sequence 07

Writes to results/, all with the same stem:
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
from vo.pipeline import run_monocular  # noqa: E402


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
    if config.get("mode") != "mono" or config.get("scale") != "ground_truth":
        sys.exit(f"{args.config}: only 'mode: mono' with 'scale: ground_truth' exists so far")
    seq = load_kitti_sequence(args.sequence, args.root)

    start = time.perf_counter()
    # The labelled monocular mode is the only place a run may read ground truth.
    lengths = ground_truth_step_lengths(args.sequence, args.root)
    if len(lengths) != len(seq) - 1:
        sys.exit(f"{len(seq)} images but {len(lengths) + 1} ground-truth poses")
    poses, rows = run_monocular(seq.left, seq.calib.K, lengths, config)
    elapsed = time.perf_counter() - start

    stem = Path("results") / f"{args.sequence}_mono_scale_from_ground_truth"
    save_poses(stem.with_suffix(".txt"), poses)
    shutil.copyfile(args.config, stem.with_suffix(".yaml"))
    log_path = stem.with_name(stem.name + "_frames.csv")
    with log_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    weak = [r for r in rows if not r["ok"]]
    inliers = [r["inliers"] for r in rows if r["ok"]]
    print(f"sequence {args.sequence}, monocular, SCALE FROM GROUND TRUTH, config {args.config}")
    print(f"{len(poses)} poses in {elapsed:.0f} s ({len(rows) / elapsed:.1f} frames/s)")
    print(f"weak frames: {len(weak)} of {len(rows)} (pose held still)")
    if weak:
        print(f"  frames: {[r['frame'] for r in weak]}")
    if inliers:
        print(f"inliers on ok frames: median {np.median(inliers):.0f}, min {min(inliers)}")
    print(f"saved: {stem.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
