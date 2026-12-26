"""Estimate and plot the path of a phone video (M7 demo). The scale is unknown.

    python scripts/demo.py --video data/phone/demo.mp4

Use the phone, orientation and video settings the camera was calibrated with. One camera
cannot measure distance, so every step counts as length 1: the plot shows the shape of a walk
at steady speed. Writes to results/:
    demo_mono_unknown_scale.txt         poses T_w_c, KITTI format, positions in steps
    demo_mono_unknown_scale_frames.csv  matches, inliers, epipolar error per frame
    demo_mono_unknown_scale.png         the path from above
"""

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vo.dataset import iter_undistorted_frames, load_phone_camera, save_poses  # noqa: E402
from vo.pipeline import run_unknown_scale  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/phone.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results"), help="output folder")
    parser.add_argument("--verbose", action="store_true", help="print every frame")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s"
    )

    config = yaml.safe_load(args.config.read_text())
    camera = load_phone_camera(config["camera"])
    start = time.perf_counter()
    frames = iter_undistorted_frames(args.video, camera, config["frame_step"])
    poses, rows = run_unknown_scale(frames, camera.K, config)
    elapsed = time.perf_counter() - start
    if not rows:
        sys.exit(f"{args.video}: fewer than two frames")

    stem = args.out / f"{args.video.stem}_mono_unknown_scale"
    save_poses(stem.with_suffix(".txt"), poses)
    with stem.with_name(stem.name + "_frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    centres = poses[:, :3, 3]
    length = float(np.linalg.norm(np.diff(centres, axis=0), axis=1).sum())
    gap = float(np.linalg.norm(centres[-1] - centres[0]))
    weak = [r for r in rows if not r["ok"]]
    print(f"{args.video}, monocular, UNKNOWN SCALE, config {args.config}")
    print(f"{len(poses)} frames used (every {config['frame_step']}th) in {elapsed:.0f} s")
    print(f"weak frames: {len(weak)} of {len(rows)} (pose held still)")
    for r in weak[:10]:
        print(f"  frame {r['frame']}: {r['reason']}")
    if len(weak) > 10:
        print(f"  ... and {len(weak) - 10} more, see the CSV")
    if length > 0:
        print(f"start-to-end gap: {100 * gap / length:.1f} % of the path length")

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(centres[:, 0], centres[:, 2], color="tab:blue", lw=1.5, label="estimated path")
    ax.plot(0, 0, "o", color="tab:green", ms=8, label="start")
    ax.plot(centres[-1, 0], centres[-1, 2], "s", color="tab:blue", ms=6, label="end")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (steps, right)")
    ax.set_ylabel("z (steps, forward)")
    ax.set_title(f"{args.video.name}: monocular visual odometry, unknown scale")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(stem.with_suffix(".png"), dpi=120, bbox_inches="tight")
    print(f"saved: {stem.with_suffix('.png')}")


if __name__ == "__main__":
    main()
