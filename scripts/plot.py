"""Plot a KITTI trajectory from above (x against z), with ground truth when it exists.

    python scripts/plot.py --sequence 07
    python scripts/plot.py --sequence 07 --estimate results/07.txt --label "stereo VO"

Saves a PNG in results/plots/ and prints the path length and the start-to-end gap.
Plotting code may read ground truth (CLAUDE.md); pipeline code may not.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only; no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vo.dataset import KITTI_ROOT, load_ground_truth_poses, load_poses  # noqa: E402


def path_summary(poses: np.ndarray) -> tuple[float, float]:
    """Length of the path and the distance from its start to its end, both in metres.

    Args:
        poses: (N, 4, 4) `T_w_c`; the camera centre in the world is the translation column.
    """
    centres = poses[:, :3, 3]
    length = float(np.sum(np.linalg.norm(np.diff(centres, axis=0), axis=1)))
    gap = float(np.linalg.norm(centres[-1] - centres[0]))
    return length, gap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sequence", required=True, help="two digits, e.g. 07")
    parser.add_argument("--estimate", type=Path, help="our trajectory file, KITTI format")
    parser.add_argument("--label", default="estimate", help="legend label for --estimate")
    parser.add_argument("--root", type=Path, default=KITTI_ROOT)
    parser.add_argument("--out", type=Path, help="PNG path (default: results/plots/...)")
    args = parser.parse_args()

    tracks = []
    gt_path = args.root / "poses" / f"{args.sequence}.txt"
    if gt_path.exists():
        tracks.append(("ground truth", load_ground_truth_poses(args.sequence, args.root), "k"))
    if args.estimate:
        label = args.label
        if "scale_from_ground_truth" in args.estimate.stem:
            label += " (scale from ground truth)"
        tracks.append((label, load_poses(args.estimate), "tab:blue"))
    if not tracks:
        sys.exit(f"nothing to plot: no ground truth at {gt_path} and no --estimate given")

    fig, ax = plt.subplots(figsize=(7, 7))
    for label, poses, colour in tracks:
        length, gap = path_summary(poses)
        print(f"{label:>14}: {len(poses)} poses, path {length:.1f} m, start-to-end gap {gap:.2f} m")
        # Seen from above: x (right) across, z (forward) up the page. y points down, so drop it.
        ax.plot(poses[:, 0, 3], poses[:, 2, 3], color=colour, lw=1.5, label=label)
        ax.plot(poses[-1, 0, 3], poses[-1, 2, 3], "s", color=colour, ms=6)
    ax.plot(0, 0, "o", color="tab:green", ms=8, label="start")
    ax.set_aspect("equal", adjustable="datalim")  # metres look the same in x and z
    ax.set_xlabel("x (m, right)")
    ax.set_ylabel("z (m, forward)")
    ax.set_title(f"KITTI sequence {args.sequence}, seen from above (squares mark the end)")
    ax.grid(alpha=0.3)
    ax.legend()

    name = "ground_truth" if not args.estimate else args.estimate.stem
    out = args.out or Path("results/plots") / f"{args.sequence}_{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
