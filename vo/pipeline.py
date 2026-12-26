"""Joins the steps of visual odometry. No maths here (CLAUDE.md, "Layout")."""

import logging
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from vo.dataset import read_gray
from vo.features import detect, match
from vo.geometry import chain_scaled_poses
from vo.motion import MotionEstimate, relative_pose

log = logging.getLogger(__name__)


def estimate_motions(
    image_paths: Sequence[Path], K: np.ndarray, config: dict
) -> tuple[list[MotionEstimate], list[dict]]:
    """Monocular motion between every pair of consecutive images.

    Args:
        image_paths: N left images in frame order.
        K: (3, 3) intrinsics.
        config: parsed configs/mono.yaml.

    Returns:
        N - 1 estimates (`T_curr_prev`, |t| = 1; identity when weak), and one log row (dict)
        per estimate with its matches, inliers and median epipolar error.
    """
    cv2.setRNGSeed(config["seed"])
    feat, ess, weak = config["features"], config["essential"], config["weak_frame"]
    n_features, grid = feat["n_features"], tuple(feat["grid"])
    estimates, rows = [], []
    prev = detect(read_gray(image_paths[0]), n_features, grid)
    for k in range(1, len(image_paths)):
        curr = detect(read_gray(image_paths[k]), n_features, grid)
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
        log.info(
            "frame %4d: features %4d | matches %4d | inliers %4d | epipolar %.3f px%s",
            k,
            len(curr),
            est.n_matches,
            est.n_inliers,
            est.median_epipolar_px,
            "" if est.ok else f" | WEAK: {est.reason}",
        )
        prev = curr
    return estimates, rows


def run_monocular(
    image_paths: Sequence[Path], K: np.ndarray, step_lengths: np.ndarray, config: dict
) -> tuple[np.ndarray, list[dict]]:
    """Monocular trajectory. The step lengths come from outside: one camera cannot measure them.

    Args:
        image_paths: N left images in frame order.
        K: (3, 3) intrinsics.
        step_lengths: (N - 1,) metres moved between consecutive frames. If they are read from
            ground truth, every output must say "scale from ground truth".
        config: parsed configs/mono.yaml.

    Returns:
        (N, 4, 4) poses `T_w_c`, first one the identity, and the per-frame log rows.
    """
    estimates, rows = estimate_motions(image_paths, K, config)
    return chain_scaled_poses([e.T_curr_prev for e in estimates], step_lengths), rows
