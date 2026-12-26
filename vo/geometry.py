"""Poses and rigid-body transforms.

Conventions (see CLAUDE.md):
- `T_a_b` maps points from frame b to frame a: `p_a = T_a_b @ p_b`.
- Every pose is a 4x4 float64 matrix [[R, t], [0, 0, 0, 1]].
- Camera axes: x right, y down, z forward.
- Units: metres and radians.
"""

from collections.abc import Sequence

import numpy as np


def make_pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build a 4x4 pose from a rotation and a translation.

    Args:
        R: (3, 3) rotation matrix of `T_a_b`, rotating b-frame vectors into frame a.
        t: (3,) or (3, 1) translation of `T_a_b`: the origin of frame b, in frame a.

    Returns:
        (4, 4) float64 pose `T_a_b`.
    """
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    if R.shape != (3, 3):
        raise ValueError(f"R must have shape (3, 3), got {R.shape}")
    if t.shape != (3,):
        raise ValueError(f"t must have 3 elements, got shape {t.shape}")
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def invert_pose(T_a_b: np.ndarray) -> np.ndarray:
    """Invert a rigid-body pose, using the structure of a rotation.

    For T = [[R, t], [0, 1]], the inverse is [[R^T, -R^T t], [0, 1]]. This is exact for a
    rigid pose and cheaper and more stable than a general 4x4 matrix inverse.

    Args:
        T_a_b: (4, 4) pose mapping frame b to frame a.

    Returns:
        (4, 4) float64 pose `T_b_a`, mapping frame a to frame b.
    """
    T_a_b = np.asarray(T_a_b, dtype=np.float64)
    if T_a_b.shape != (4, 4):
        raise ValueError(f"pose must have shape (4, 4), got {T_a_b.shape}")
    R = T_a_b[:3, :3]
    t = T_a_b[:3, 3]
    return make_pose(R.T, -R.T @ t)


def rotation_y(angle: float) -> np.ndarray:
    """Rotation about the camera's y axis (which points down): a change of heading.

    With y pointing down, a positive angle turns the forward axis z towards +x (to the
    right), as seen from above.

    Args:
        angle: rotation angle in radians.

    Returns:
        (3, 3) float64 rotation matrix.
    """
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rotation_angle(R: np.ndarray) -> float:
    """Angle of a rotation matrix in radians, accurate also for tiny angles.

    Uses atan2(sin, cos) instead of arccos((trace - 1) / 2), which loses precision near 0:
    the per-frame errors here are hundredths of a degree.
    """
    R = np.asarray(R, dtype=np.float64)
    cos = (np.trace(R) - 1.0) / 2.0
    sin = np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    return float(np.arctan2(sin, cos))


def chain_poses(relative_poses: Sequence[np.ndarray]) -> np.ndarray:
    """Turn frame-to-frame motion into a trajectory of camera-to-world poses.

    Visual odometry measures, for each new frame k, the pose `T_k_(k-1)` (often written
    `T_curr_prev`): it maps points from the previous camera frame into the current one. This
    is what `cv2.recoverPose` and `cv2.solvePnP` return. The world frame is defined as the
    first camera frame, so the first output pose is the identity.

    Args:
        relative_poses: sequence of N (4, 4) poses. Element i is `T_(i+1)_i`, mapping points
            from camera frame i into camera frame i+1. N may be 0.

    Returns:
        (N + 1, 4, 4) float64 array. Element k is `T_w_k` (camera k to world), with
        element 0 the identity.
    """
    poses = [np.eye(4)]  # T_w_0: the first camera defines the world frame
    for T_curr_prev in relative_poses:
        T_w_prev = poses[-1]
        # The measurement maps prev -> curr; chaining needs curr -> prev, so invert it:
        # T_w_curr = T_w_prev @ T_prev_curr, with T_prev_curr = inv(T_curr_prev).
        T_w_curr = T_w_prev @ invert_pose(T_curr_prev)
        poses.append(T_w_curr)
    return np.array(poses)


def chain_scaled_poses(
    relative_poses: Sequence[np.ndarray], step_lengths: Sequence[float]
) -> np.ndarray:
    """Chain monocular motion into a trajectory, giving each step a length in metres.

    A monocular `T_curr_prev` has a translation of unit length: a direction, not a distance.
    This gives each one its step length and then chains the result.

    A weak frame arrives as the identity (zero translation). It must stay the identity,
    whatever its step length, so the pose holds still for that frame.

    Args:
        relative_poses: sequence of N (4, 4) poses. Element i is `T_(i+1)_i`, mapping points
            from camera frame i into camera frame i+1, with |t| = 1 (or 0 for a weak frame).
            Must not be modified.
        step_lengths: N distances in metres. Element i is how far the camera centre moved
            between frames i and i+1.

    Returns:
        (N + 1, 4, 4) float64 array. Element k is `T_w_k` (camera k to world), with
        element 0 the identity.

    Raises:
        ValueError: if the two inputs have different lengths.
    """
    if len(relative_poses) != len(step_lengths):
        raise ValueError(f"{len(relative_poses)} poses but {len(step_lengths)} step lengths")
    # Only the translation has a length to restore; the rotation is already complete. Scaling
    # before the inversion is fine: inv([R, s t]) = [R^T, -s R^T t], the same length s.
    # make_pose builds a new matrix, so the caller's poses are not changed. A weak frame has
    # t = 0, and 0 times any length is still 0.
    scaled = [
        make_pose(T[:3, :3], length * T[:3, 3])
        for T, length in zip(relative_poses, step_lengths, strict=True)
    ]
    return chain_poses(scaled)
