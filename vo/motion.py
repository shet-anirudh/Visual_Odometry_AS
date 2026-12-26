"""Camera motion between two frames from matched points: essential matrix (M3), PnP (M5)."""

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from vo.geometry import make_pose

log = logging.getLogger(__name__)

# Robust estimators for the essential matrix. Plain RANSAC returns the model of the best
# 5-point sample without re-fitting it to all inliers; USAC_ACCURATE re-fits promising models
# on their inliers (local optimisation) and polishes the result with least squares.
ROBUST_METHODS = {"RANSAC": cv2.RANSAC, "USAC_ACCURATE": cv2.USAC_ACCURATE}


@dataclass
class MotionEstimate:
    """Result of estimating motion between a previous and a current frame.

    Attributes:
        T_curr_prev: (4, 4) pose mapping points from the previous camera frame into the
            current one (`x_curr = R @ x_prev + t`). For monocular motion t has unit length:
            it is a direction only. Identity when `ok` is False.
        inliers: (N,) bool, matches within the RANSAC threshold of their epipolar lines.
        ok: False for a weak frame; `reason` says why and T_curr_prev is the identity.
        reason: empty when ok, otherwise a short explanation for the log.
        n_matches: number of input matches N.
        median_flow_px: median distance a matched point moved between the frames, pixels.
        median_epipolar_px: median distance of inlier points from their epipolar lines, pixels.
    """

    T_curr_prev: np.ndarray
    inliers: np.ndarray
    ok: bool
    reason: str
    n_matches: int
    median_flow_px: float
    median_epipolar_px: float

    @property
    def n_inliers(self) -> int:
        return int(self.inliers.sum())


def epipolar_distances(
    pts_prev: np.ndarray, pts_curr: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray
) -> np.ndarray:
    """Distance in pixels of each current point from the epipolar line of its previous point.

    For the motion x_curr = R x_prev + t, E = [t]x R and F = K^-T E K^-1. A correct match
    lies on the line F @ p_prev in the current image.

    Args:
        pts_prev, pts_curr: (N, 2) matched pixels (u, v).
        K: (3, 3) intrinsics shared by both frames.
        R, t: motion as returned by `relative_pose` (`T_curr_prev`).

    Returns:
        (N,) distances in pixels.
    """
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]], dtype=np.float64)
    K_inv = np.linalg.inv(K)
    F = K_inv.T @ tx @ R @ K_inv
    a = np.hstack([pts_prev, np.ones((len(pts_prev), 1))])
    b = np.hstack([pts_curr, np.ones((len(pts_curr), 1))])
    lines = a @ F.T  # epipolar line in the current image for each previous point
    return np.abs(np.sum(lines * b, axis=1)) / np.maximum(np.hypot(lines[:, 0], lines[:, 1]), 1e-12)


def relative_pose(
    pts_prev: np.ndarray,
    pts_curr: np.ndarray,
    K: np.ndarray,
    threshold_px: float = 1.0,
    confidence: float = 0.999,
    min_inliers: int = 30,
    min_flow_px: float = 0.5,
    method: str = "USAC_ACCURATE",
    max_rotation_deg: float = 30.0,
) -> MotionEstimate:
    """Estimate monocular motion between two frames with the essential matrix.

    A robust estimator (RANSAC family) with the five-point method finds the essential matrix
    that most matches agree with. `cv2.recoverPose` splits it into R and a unit translation,
    choosing among the four possible solutions the one that puts the points in front of both
    cameras. Its own mask also drops points farther than 50 translation lengths, which are good
    matches (distant points), so the inliers reported here are the RANSAC inliers.

    Weak frames are reported, not hidden: if there are too few matches or inliers, or the
    points barely moved (the essential matrix needs translation), `ok` is False, the reason is
    logged and T_curr_prev is the identity. The caller chooses the fallback.

    Args:
        pts_prev: (N, 2) pixels (u, v) in the previous frame.
        pts_curr: (N, 2) pixels (u, v) of the same points in the current frame.
        K: (3, 3) intrinsics shared by both frames.
        threshold_px: RANSAC inlier threshold, distance from the epipolar line in pixels.
        confidence: RANSAC confidence.
        min_inliers: fewer inliers than this makes the frame weak.
        min_flow_px: median motion below this makes the frame weak.
        method: "USAC_ACCURATE" (default) or "RANSAC"; see ROBUST_METHODS.
        max_rotation_deg: a larger rotation between two frames is physically implausible and
            makes the frame weak. When the camera has almost stopped, the essential matrix is
            nearly undefined and recoverPose can pick the solution turned by 180 degrees.

    Returns:
        MotionEstimate with `T_curr_prev` (`x_curr = R @ x_prev + t`, |t| = 1).
    """
    pts_prev = np.asarray(pts_prev, np.float64).reshape(-1, 2)
    pts_curr = np.asarray(pts_curr, np.float64).reshape(-1, 2)
    n = len(pts_prev)
    flow = float(np.median(np.linalg.norm(pts_curr - pts_prev, axis=1))) if n else 0.0

    def weak(reason: str, inliers: np.ndarray | None = None) -> MotionEstimate:
        log.info("weak frame: %s (matches %d, median flow %.2f px)", reason, n, flow)
        mask = np.zeros(n, bool) if inliers is None else inliers
        return MotionEstimate(np.eye(4), mask, False, reason, n, flow, float("nan"))

    if n < min_inliers:
        return weak(f"only {n} matches")
    if flow < min_flow_px:
        return weak(f"almost no motion ({flow:.2f} px)")

    if method not in ROBUST_METHODS:
        raise ValueError(f"method must be one of {sorted(ROBUST_METHODS)}, got {method!r}")
    E, mask = cv2.findEssentialMat(
        pts_prev,
        pts_curr,
        K,
        method=ROBUST_METHODS[method],
        prob=confidence,
        threshold=threshold_px,
    )
    if E is None or E.shape != (3, 3):
        return weak("essential matrix not found")
    inliers = mask.ravel() > 0
    _, R, t, _ = cv2.recoverPose(E, pts_prev, pts_curr, K, mask=mask.copy())
    if inliers.sum() < min_inliers:
        return weak(f"only {inliers.sum()} inliers", inliers)
    angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))
    if angle > max_rotation_deg:
        return weak(f"implausible rotation {angle:.1f} deg", inliers)
    t = t.ravel()
    errors = epipolar_distances(pts_prev[inliers], pts_curr[inliers], K, R, t)
    return MotionEstimate(make_pose(R, t), inliers, True, "", n, flow, float(np.median(errors)))
