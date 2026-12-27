"""Error measures against KITTI ground truth.

This module may read ground truth (CLAUDE.md). Pipeline code must not.
"""

import numpy as np

from vo.dataset import KITTI_ROOT, load_ground_truth_poses
from vo.geometry import invert_pose, rotation_angle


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


def step_lengths(T_w_c: np.ndarray) -> np.ndarray:
    """Distance the camera centre moves between consecutive frames.

    Args:
        T_w_c: (N, 4, 4) camera-to-world poses.

    Returns:
        (N - 1,) distances in metres.
    """
    return np.linalg.norm(np.diff(np.asarray(T_w_c)[:, :3, 3], axis=0), axis=1)


def ground_truth_step_lengths(sequence: str, root=KITTI_ROOT) -> np.ndarray:
    """True step lengths in metres of a KITTI sequence 00-10.

    For the monocular mode only; label its outputs "scale from ground truth". Stereo code must
    never call this.
    """
    return step_lengths(load_ground_truth_poses(sequence, root))


SEGMENT_LENGTHS_M = (100, 200, 300, 400, 500, 600, 700, 800)  # KITTI benchmark
SEGMENT_START_STEP = 10  # frames between segment starts, as in the KITTI devkit


def segment_errors(
    T_w_c_est: np.ndarray,
    T_w_c_true: np.ndarray,
    lengths: tuple[float, ...] = SEGMENT_LENGTHS_M,
    start_step: int = SEGMENT_START_STEP,
) -> np.ndarray:
    """KITTI odometry error: drift over every stretch of 100, 200, ..., 800 m of the true path.

    A segment starts at every 10th frame and ends at the first frame more than `length` metres
    further along the true path. Its motion is `T_start_end = inv(T_w_start) @ T_w_end`, for
    both paths. What is left over, inv(estimated) @ true, is divided by the length. Using only
    relative motion means no alignment is needed, and one early mistake is not counted again in
    every later segment.

    Args:
        T_w_c_est: (N, 4, 4) estimated camera-to-world poses, in metres.
        T_w_c_true: (N, 4, 4) ground truth for the same frames.
        lengths: segment lengths in metres.
        start_step: frames between segment starts.

    Returns:
        (M, 4) array, one row per segment: start frame, length (m), translation error (a
        fraction: 0.01 is 1%), rotation error (radians per metre). M is 0 if the path is
        shorter than every length.
    """
    est, true = np.asarray(T_w_c_est), np.asarray(T_w_c_true)
    if est.shape != true.shape:
        raise ValueError(f"paths differ in shape: estimate {est.shape}, truth {true.shape}")
    travelled = np.concatenate([[0.0], np.cumsum(step_lengths(true))])
    rows = []
    for start in range(0, len(true), start_step):
        for length in lengths:
            end = int(np.searchsorted(travelled, travelled[start] + length, side="right"))
            if end >= len(true):
                continue  # the path ends before this segment does
            motion_est = invert_pose(est[start]) @ est[end]
            motion_true = invert_pose(true[start]) @ true[end]
            error = invert_pose(motion_est) @ motion_true
            rows.append(
                (
                    start,
                    length,
                    np.linalg.norm(error[:3, 3]) / length,
                    rotation_angle(error[:3, :3]) / length,
                )
            )
    return np.array(rows, dtype=np.float64).reshape(-1, 4)


def absolute_errors(T_w_c_est: np.ndarray, T_w_c_true: np.ndarray) -> np.ndarray:
    """Distance of every estimated position from the truth, after the best rigid alignment.

    Segment errors look at stretches of at most 800 m, so they hardly notice whether a map fits
    together when a place is visited again. This measures the whole path. The two paths start
    in the same frame, but one small early turn error would swing everything after it, so the
    estimate is first rotated and shifted (never scaled) to fit the truth as well as possible.

    Args:
        T_w_c_est, T_w_c_true: (N, 4, 4) camera-to-world poses for the same frames, metres.

    Returns:
        (N,) distances in metres. Their root mean square is the usual "ATE".
    """
    est, true = np.asarray(T_w_c_est)[:, :3, 3], np.asarray(T_w_c_true)[:, :3, 3]
    if est.shape != true.shape:
        raise ValueError(f"paths differ in length: {len(est)} and {len(true)}")
    a, b = est - est.mean(axis=0), true - true.mean(axis=0)
    U, _, Vt = np.linalg.svd(b.T @ a)
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])  # a rotation, never a mirror
    return np.linalg.norm(a @ (U @ flip @ Vt).T - b, axis=1)
