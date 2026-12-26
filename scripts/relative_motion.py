"""Frame-to-frame monocular motion on a KITTI sequence, scored against ground truth (M3).

    python scripts/relative_motion.py --config configs/mono.yaml --sequence 04
    python scripts/relative_motion.py --config configs/mono.yaml --sequence 07 --verbose

Uses only the left images. Writes one CSV row per frame pair (matches, inliers, median
epipolar error, rotation error) to results/m3/ and prints a summary. The M3 check is the
median rotation error on 04: below 0.1 degrees per frame.
"""

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vo.dataset import KITTI_ROOT, load_kitti_sequence, read_gray  # noqa: E402
from vo.features import detect, match  # noqa: E402
from vo.metrics import (  # noqa: E402
    ground_truth_relative_poses,
    rotation_angle,
    rotation_error_deg,
    translation_direction_error_deg,
)
from vo.motion import relative_pose  # noqa: E402

TARGET_DEG = 0.1  # M3 goal from CLAUDE.md


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/mono.yaml"))
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--root", type=Path, default=KITTI_ROOT)
    parser.add_argument("--frames", type=int, help="only the first N frames, for quick tries")
    parser.add_argument("--verbose", action="store_true", help="print every frame")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s"
    )

    config = yaml.safe_load(args.config.read_text())
    cv2.setRNGSeed(config["seed"])
    feat, ess, weak = config["features"], config["essential"], config["weak_frame"]
    seq = load_kitti_sequence(args.sequence, args.root)
    n_frames = min(len(seq), args.frames or len(seq))
    K = seq.calib.K

    # 1. Estimate motion for every consecutive pair, using images only.
    rows, estimates = [], []
    start = time.perf_counter()
    prev = detect(read_gray(seq.left[0]), feat["n_features"], tuple(feat["grid"]))
    for k in range(1, n_frames):
        curr = detect(read_gray(seq.left[k]), feat["n_features"], tuple(feat["grid"]))
        pairs = match(prev.descriptors, curr.descriptors, feat["ratio"])
        est = relative_pose(
            prev.points[pairs[:, 0]],
            curr.points[pairs[:, 1]],
            K,
            threshold_px=ess["ransac_threshold_px"],
            confidence=ess["confidence"],
            min_inliers=weak["min_inliers"],
            min_flow_px=weak["min_median_flow_px"],
            method=ess["method"],
            max_rotation_deg=weak["max_rotation_deg"],
        )
        estimates.append(est)
        rows.append(
            {
                "frame": k,
                "features_prev": len(prev),
                "features_curr": len(curr),
                "matches": est.n_matches,
                "inliers": est.n_inliers,
                "median_flow_px": round(est.median_flow_px, 3),
                "median_epipolar_px": round(est.median_epipolar_px, 4),
                "ok": est.ok,
                "reason": est.reason,
            }
        )
        logging.info(
            "frame %4d: features %4d | matches %4d | inliers %4d | epipolar %.3f px%s",
            k,
            len(curr),
            est.n_matches,
            est.n_inliers,
            est.median_epipolar_px,
            "" if est.ok else f" | WEAK: {est.reason}",
        )
        prev = curr
    elapsed = time.perf_counter() - start

    # 2. Score against ground truth, if this sequence has it (metrics.py reads it).
    have_truth = (args.root / "poses" / f"{args.sequence}.txt").exists()
    if have_truth:
        truth = ground_truth_relative_poses(args.sequence, args.root)[: n_frames - 1]
        for row, est, T_true in zip(rows, estimates, truth, strict=True):
            T_est = est.T_curr_prev
            row["rotation_error_deg"] = round(rotation_error_deg(T_est[:3, :3], T_true[:3, :3]), 5)
            row["true_rotation_deg"] = round(np.degrees(rotation_angle(T_true[:3, :3])), 5)
            row["true_step_m"] = round(float(np.linalg.norm(T_true[:3, 3])), 4)
            row["t_direction_error_deg"] = (
                round(translation_direction_error_deg(T_est[:3, 3], T_true[:3, 3]), 3)
                if est.ok
                else float("nan")
            )

    out = Path("results/m3") / f"{args.sequence}_frames.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # 3. Summary with the real numbers.
    ok = np.array([r["ok"] for r in rows])
    inl = np.array([r["inliers"] for r in rows])
    epi = np.array([r["median_epipolar_px"] for r in rows if r["ok"]])
    print(
        f"\nsequence {args.sequence}: {len(rows)} frame pairs in {elapsed:.0f} s "
        f"({len(rows) / elapsed:.1f} pairs/s), config {args.config}"
    )
    print(
        f"weak frames:      {(~ok).sum()} (fallback: identity) "
        f"{sorted({r['reason'].split(' (')[0] for r in rows if not r['ok']}) or ''}"
    )
    print(f"inliers:          median {np.median(inl):.0f}, min {inl.min()}")
    print(f"epipolar error:   median {np.median(epi):.3f} px (ok frames)")
    if have_truth:
        rot = np.array([r["rotation_error_deg"] for r in rows])
        tdir = np.array([r["t_direction_error_deg"] for r in rows if r["ok"]])
        met = np.median(rot) < TARGET_DEG
        print(
            f"rotation error:   median {np.median(rot):.4f} deg/frame, mean {rot.mean():.4f}, "
            f"95th pct {np.percentile(rot, 95):.4f}, max {rot.max():.4f}"
        )
        print(
            f"                  target median < {TARGET_DEG} deg: {'MET' if met else 'NOT MET'}"
            f" (all frames, weak ones included)"
        )
        print(f"t direction err:  median {np.median(tdir):.2f} deg (ok frames; not an M3 check)")
    print(f"per-frame log:    {out}")


if __name__ == "__main__":
    main()
