"""Error measures against KITTI ground truth.

This module may read ground truth (CLAUDE.md). Pipeline code must not.
"""

import numpy as np

from vo.dataset import KITTI_ROOT, load_ground_truth_poses
from vo.geometry import invert_pose


def rotation_angle(R: np.ndarray) -> float:
    """Angle of a rotation matrix in radians, accurate also for tiny angles.

    Uses atan2(sin, cos) instead of arccos((trace - 1) / 2), which loses precision near 0:
    the per-frame errors here are hundredths of a degree.
    """
    R = np.asarray(R, dtype=np.float64)
    cos = (np.trace(R) - 1.0) / 2.0
    sin = np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    return float(np.arctan2(sin, cos))


def rotation_error_deg(R_est: np.ndarray, R_true: np.ndarray) -> float:
    """Angle of the rotation left over between an estimate and the truth, in degrees.

    Both are (3, 3) rotations of the same transform, e.g. both `T_curr_prev`.
    """
    return float(np.degrees(rotation_angle(np.asarray(R_est).T @ np.asarray(R_true))))


def translation_direction_error_deg(t_est: np.ndarray, t_true: np.ndarray) -> float:
    """Angle between two translation directions in degrees, ignoring their lengths."""
    a = np.asarray(t_est, np.float64).ravel()
    b = np.asarray(t_true, np.float64).ravel()
    norms = np.linalg.norm(a) * np.linalg.norm(b)
    if norms < 1e-12:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(a @ b / norms, -1.0, 1.0))))


def relative_poses(T_w_c: np.ndarray) -> np.ndarray:
    """Frame-to-frame motion from a trajectory: element k is `T_(k+1)_k` = inv(T_w_k+1) @ T_w_k.

    Args:
        T_w_c: (N, 4, 4) camera-to-world poses.

    Returns:
        (N - 1, 4, 4) poses `T_curr_prev`, the same convention as `relative_pose`.
    """
    return np.array([invert_pose(T_w_c[k + 1]) @ T_w_c[k] for k in range(len(T_w_c) - 1)])


def ground_truth_relative_poses(sequence: str, root=KITTI_ROOT) -> np.ndarray:
    """True `T_curr_prev` for every consecutive pair of frames of a KITTI sequence 00-10."""
    return relative_poses(load_ground_truth_poses(sequence, root))
