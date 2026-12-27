"""Joins the steps of visual odometry. No maths here (CLAUDE.md, "Layout")."""

import logging
from collections.abc import Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np

from vo.bundle import bundle_adjust
from vo.dataset import StereoCalibration, read_gray
from vo.features import Features, detect, match
from vo.geometry import chain_poses, chain_scaled_poses, invert_pose
from vo.loop import Loop, correct_poses, find_loops
from vo.mapping import (
    Map,
    add_keyframe,
    apply_refinement,
    is_keyframe,
    landmarks_in_keyframe,
    latest_window,
)
from vo.motion import MotionEstimate, pnp_pose, relative_pose
from vo.stereo import match_stereo, points_from_disparity

log = logging.getLogger(__name__)


def estimate_motions(
    images: Iterable[np.ndarray], K: np.ndarray, config: dict
) -> tuple[list[MotionEstimate], list[dict]]:
    """Monocular motion between every pair of consecutive images.

    Args:
        images: N (H, W) uint8 grayscale images without distortion, in frame order.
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
    images = iter(images)
    prev = detect(next(images), n_features, grid)
    for k, image in enumerate(images, start=1):
        curr = detect(image, n_features, grid)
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
                "median_epipolar_px": round(est.median_error_px, 4),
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
            est.median_error_px,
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
    estimates, rows = estimate_motions((read_gray(p) for p in image_paths), K, config)
    return chain_scaled_poses([e.T_curr_prev for e in estimates], step_lengths), rows


def run_stereo(
    left_paths: Sequence[Path],
    right_paths: Sequence[Path],
    calib: StereoCalibration,
    config: dict,
) -> tuple[np.ndarray, list[dict]]:
    """Stereo trajectory in metres. Scale comes from the baseline; ground truth is never read.

    For each frame: triangulate the previous stereo pair, find those points in the current left
    image, and solve PnP. Fallback for a weak frame: hold the pose if the image barely moved,
    otherwise repeat the last good motion (at 10 frames/s a car's speed hardly changes).

    Args:
        left_paths, right_paths: N rectified images each, in frame order.
        calib: K and baseline.
        config: parsed configs/stereo.yaml.

    Returns:
        (N, 4, 4) poses `T_w_c` of the left camera, first one the identity, and one log row
        (dict) per frame after the first.
    """
    cv2.setRNGSeed(config["seed"])
    feat, ste, pnp, weak = (config[k] for k in ("features", "stereo", "pnp", "weak_frame"))
    n_features, grid, ratio = feat["n_features"], tuple(feat["grid"]), feat["ratio"]
    motions, rows = [], []
    last_motion = np.eye(4)
    prev = detect(read_gray(left_paths[0]), n_features, grid)
    for k in range(1, len(left_paths)):
        prev_right = detect(read_gray(right_paths[k - 1]), n_features, grid)
        disparity = match_stereo(
            prev, prev_right, ratio, ste["max_row_diff_px"], ste["min_disparity_px"]
        )
        # 3D points in the previous LEFT CAMERA frame, one row per previous left feature.
        points_prev = points_from_disparity(prev.points, disparity, calib)

        curr = detect(read_gray(left_paths[k]), n_features, grid)
        pairs = match(prev.descriptors, curr.descriptors, ratio)
        with_depth = pairs[np.isfinite(disparity[pairs[:, 0]])]
        est = pnp_pose(
            points_prev[with_depth[:, 0]],
            prev.points[with_depth[:, 0]],
            curr.points[with_depth[:, 1]],
            calib.K,
            threshold_px=pnp["ransac_threshold_px"],
            confidence=pnp["confidence"],
            max_iterations=pnp["max_iterations"],
            min_inliers=weak["min_inliers"],
            min_flow_px=weak["min_median_flow_px"],
        )
        if est.ok:
            motion, fallback = est.T_curr_prev, ""
        elif est.standstill:
            motion, fallback = np.eye(4), "hold pose"
        else:
            motion, fallback = last_motion, "repeat last motion"
        last_motion = motion
        motions.append(motion)
        rows.append(
            {
                "frame": k,
                "features": len(curr),
                "stereo_matches": int(np.isfinite(disparity).sum()),
                "matches": len(pairs),
                "matches_with_depth": est.n_matches,
                "inliers": est.n_inliers,
                "median_flow_px": round(est.median_flow_px, 3),
                "median_reprojection_px": round(est.median_error_px, 4),
                "ok": est.ok,
                "reason": est.reason,
                "fallback": fallback,
            }
        )
        log.info(
            "frame %4d: stereo %4d | matches %4d | with depth %4d | inliers %4d | reproj %.3f px%s",
            k,
            rows[-1]["stereo_matches"],
            len(pairs),
            est.n_matches,
            est.n_inliers,
            est.median_error_px,
            "" if est.ok else f" | WEAK: {est.reason}; {fallback}",
        )
        prev = curr
    return chain_poses(motions), rows


def track_stereo_ba(
    left_paths: Sequence[Path],
    right_paths: Sequence[Path],
    calib: StereoCalibration,
    config: dict,
) -> tuple[Map, list[tuple[int, np.ndarray]], list[dict]]:
    """Track a stereo sequence with keyframes and sliding-window bundle adjustment.

    Each frame is located by PnP against the landmarks of the last keyframe. When it has moved
    far enough it becomes a keyframe itself, and bundle adjustment refines the last few
    keyframes and their shared landmarks. Other frames are stored relative to their keyframe,
    so they move with it when it is refined. The right image is needed only at keyframes.

    Fallback for a weak frame: stay at the keyframe's pose if the image has barely moved since,
    otherwise repeat the last frame-to-frame motion and start a new, unlinked keyframe.

    Args: as `run_stereo`, with config from configs/stereo_ba.yaml.

    Returns:
        The map; for each frame the index of its keyframe and its pose in that keyframe,
        (4, 4) `T_kf_c`; and one log row (dict) per frame after the first.
    """
    cv2.setRNGSeed(config["seed"])
    feat, ste, pnp, weak = (config[k] for k in ("features", "stereo", "pnp", "weak_frame"))
    kf_cfg, ba = config["keyframe"], config["bundle"]
    n_features, grid, ratio = feat["n_features"], tuple(feat["grid"]), feat["ratio"]
    world = Map()

    def insert(k: int, T_w_c: np.ndarray, left: Features, matches: np.ndarray, linked: bool):
        right = detect(read_gray(right_paths[k]), n_features, grid)
        disparity = match_stereo(
            left, right, ratio, ste["max_row_diff_px"], ste["min_disparity_px"]
        )
        points_c = points_from_disparity(left.points, disparity, calib)
        return add_keyframe(world, k, T_w_c, left, disparity, points_c, matches, linked)

    first = detect(read_gray(left_paths[0]), n_features, grid)
    keyframe = insert(0, np.eye(4), first, np.zeros((0, 2), int), linked=False)
    located = [(0, np.eye(4))]  # per frame: index of its keyframe, and T_kf_c
    T_w_prev, last_motion = np.eye(4), np.eye(4)  # last_motion is T_prev_curr
    rows = []
    for k in range(1, len(left_paths)):
        curr = detect(read_gray(left_paths[k]), n_features, grid)
        pairs = match(keyframe.features.descriptors, curr.descriptors, ratio)
        pairs = pairs[keyframe.landmark_ids[pairs[:, 0]] >= 0]
        # Landmarks in the last KEYFRAME'S CAMERA frame, so PnP returns T_curr_kf.
        points_kf = landmarks_in_keyframe(world, keyframe)
        est = pnp_pose(
            points_kf[pairs[:, 0]],
            keyframe.features.points[pairs[:, 0]],
            curr.points[pairs[:, 1]],
            calib.K,
            threshold_px=pnp["ransac_threshold_px"],
            confidence=pnp["confidence"],
            max_iterations=pnp["max_iterations"],
            min_inliers=weak["min_inliers"],
            min_flow_px=weak["min_median_flow_px"],
        )
        lost = not est.ok and not est.standstill
        if lost:
            T_kf_c = invert_pose(keyframe.T_w_c) @ T_w_prev @ last_motion
            fallback = "repeat last motion"
        else:
            T_kf_c = invert_pose(est.T_curr_prev)  # the identity at a standstill
            fallback = "" if est.ok else "stay at keyframe"
        T_w_c = keyframe.T_w_c @ T_kf_c
        last_motion = invert_pose(T_w_prev) @ T_w_c

        new_keyframe = lost or (
            est.ok
            and is_keyframe(
                T_kf_c,
                est.n_inliers,
                kf_cfg["min_translation_m"],
                np.radians(kf_cfg["min_rotation_deg"]),
                kf_cfg["min_inliers"],
            )
        )
        result = None
        if new_keyframe:
            matches = pairs[est.inliers] if est.ok else np.zeros((0, 2), int)
            keyframe = insert(k, T_w_c, curr, matches, linked=not lost)
            located.append((len(world.keyframes) - 1, np.eye(4)))
            if ba["enabled"]:
                window = latest_window(world, ba["window"])
                if len(window.keyframes) >= 2 and len(window.landmark_ids):
                    result = bundle_adjust(
                        np.array([kf.T_w_c for kf in window.keyframes]),
                        world.points[window.landmark_ids],
                        window.cam_index,
                        window.point_index,
                        window.observed,
                        calib,
                        ba["huber_px"],
                        ba["rounds"],
                        ba["max_evaluations"],
                    )
                    apply_refinement(world, window, result.T_w_c, result.points_w)
        else:
            located.append((len(world.keyframes) - 1, T_kf_c))
        # After refinement, so the next motion starts from the best pose.
        T_w_prev = keyframe.T_w_c @ located[-1][1]

        rows.append(
            {
                "frame": k,
                "features": len(curr),
                "matches_with_depth": est.n_matches,
                "inliers": est.n_inliers,
                "median_flow_px": round(est.median_flow_px, 3),
                "median_reprojection_px": round(est.median_error_px, 4),
                "ok": est.ok,
                "reason": est.reason,
                "fallback": fallback,
                "keyframe": new_keyframe,
                "ba_landmarks": len(result.points_w) if result else "",
                "ba_median_px_before": round(result.median_px_before, 4) if result else "",
                "ba_median_px_after": round(result.median_px_after, 4) if result else "",
                "ba_evaluations": result.evaluations if result else "",
            }
        )
        log.info(
            "frame %4d: with depth %4d | inliers %4d | reproj %.3f px%s%s%s",
            k,
            est.n_matches,
            est.n_inliers,
            est.median_error_px,
            " | KEYFRAME" if new_keyframe else "",
            f" | BA {result.median_px_before:.3f} -> {result.median_px_after:.3f} px"
            if result
            else "",
            "" if est.ok else f" | WEAK: {est.reason}; {fallback}",
        )
    return world, located, rows


def frame_poses(world: Map, located: list[tuple[int, np.ndarray]]) -> np.ndarray:
    """(N, 4, 4) poses `T_w_c` of all frames from their keyframes' current poses."""
    return np.array([world.keyframes[i].T_w_c @ T_kf_c for i, T_kf_c in located])


def run_stereo_ba(
    left_paths: Sequence[Path],
    right_paths: Sequence[Path],
    calib: StereoCalibration,
    config: dict,
) -> tuple[np.ndarray, list[dict]]:
    """Stereo trajectory with bundle adjustment. Args and returns: as `run_stereo`."""
    world, located, rows = track_stereo_ba(left_paths, right_paths, calib, config)
    return frame_poses(world, located), rows


def run_stereo_slam(
    left_paths: Sequence[Path],
    right_paths: Sequence[Path],
    calib: StereoCalibration,
    tracking: dict,
    config: dict,
) -> tuple[np.ndarray, list[dict], list[Loop]]:
    """Stereo SLAM: track the whole sequence, then close loops over all its keyframes.

    Loop closure runs after tracking, not during it, and corrects keyframe poses only: the
    landmarks are not moved. Frames move with their keyframes.

    Args:
        left_paths, right_paths, calib: as `run_stereo`.
        tracking: parsed configs/stereo_ba.yaml.
        config: parsed configs/stereo_slam.yaml.

    Returns:
        (N, 4, 4) poses `T_w_c`, the per-frame log rows, and the loops found.
    """
    world, located, rows = track_stereo_ba(left_paths, right_paths, calib, tracking)
    loops = close_loops(world, calib, tracking["features"]["ratio"], config)
    return frame_poses(world, located), rows, loops


def close_loops(world: Map, calib: StereoCalibration, ratio: float, config: dict) -> list[Loop]:
    """Find loops and correct the keyframe poses of the map in place."""
    loops = find_loops(world.keyframes, calib, ratio, config)
    poses = np.array([keyframe.T_w_c for keyframe in world.keyframes])
    corrected = correct_poses(poses, loops, config["pose_graph"])
    for keyframe, T_w_c in zip(world.keyframes, corrected, strict=True):
        keyframe.T_w_c = T_w_c
    return loops


def run_unknown_scale(
    images: Iterable[np.ndarray], K: np.ndarray, config: dict
) -> tuple[np.ndarray, list[dict]]:
    """Monocular trajectory when nothing can supply the scale, e.g. a phone video.

    Every step gets length 1, which amounts to assuming a steady speed. The result shows the
    shape of the path, not its size; label it "unknown scale". Weak frames hold the pose.

    Args:
        images: N (H, W) uint8 grayscale images without distortion, in frame order.
        K: (3, 3) intrinsics.
        config: parsed configs/phone.yaml.

    Returns:
        (N, 4, 4) poses `T_w_c`, first one the identity, positions in steps rather than
        metres, and the per-frame log rows.
    """
    estimates, rows = estimate_motions(images, K, config)
    return chain_scaled_poses([e.T_curr_prev for e in estimates], np.ones(len(estimates))), rows
