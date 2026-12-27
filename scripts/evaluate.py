"""Score a trajectory with the KITTI segment error.

    python scripts/evaluate.py --sequence 07 --estimate results/07.txt

Drift is measured over every 100-800 m stretch of the path; see vo/metrics.py. A monocular
result that borrowed its scale is labelled, because its translation error is flattered.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vo.dataset import KITTI_ROOT, load_ground_truth_poses, load_poses  # noqa: E402
from vo.metrics import SEGMENT_LENGTHS_M, absolute_errors, segment_errors  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--estimate", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=KITTI_ROOT)
    args = parser.parse_args()

    estimate = load_poses(args.estimate)
    truth = load_ground_truth_poses(args.sequence, args.root)
    errors = segment_errors(estimate, truth)
    print(f"sequence {args.sequence}: {args.estimate}")
    if "scale_from_ground_truth" in args.estimate.stem:
        print("SCALE FROM GROUND TRUTH: not comparable with stereo or published results")
    whole = absolute_errors(estimate, truth)
    print(
        f"whole path, best rigid fit: RMS {np.sqrt(np.mean(whole**2)):.2f} m, "
        f"largest {whole.max():.2f} m"
    )
    if len(errors) == 0:
        sys.exit("no segments: the path is shorter than 100 m")

    print(f"{'length':>8} {'segments':>9} {'translation':>12} {'rotation':>14}")
    for length in SEGMENT_LENGTHS_M:
        rows = errors[errors[:, 1] == length]
        if len(rows) == 0:
            print(f"{length:>6} m {0:>9} {'path too short':>27}")
            continue
        t, r = rows[:, 2].mean() * 100, np.degrees(rows[:, 3].mean()) * 100
        print(f"{length:>6} m {len(rows):>9} {t:>10.2f} % {r:>8.3f} deg/100m")
    t, r = errors[:, 2].mean() * 100, np.degrees(errors[:, 3].mean()) * 100
    print(f"{'all':>8} {len(errors):>9} {t:>10.2f} % {r:>8.3f} deg/100m")


if __name__ == "__main__":
    main()
