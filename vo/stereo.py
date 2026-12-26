"""Rectified stereo: match left to right along rows, and turn disparity into 3D points."""

import numpy as np

from vo.dataset import StereoCalibration
from vo.features import Features, match


def match_stereo(
    left: Features,
    right: Features,
    ratio: float = 0.75,
    max_row_diff_px: float = 1.0,
    min_disparity_px: float = 1.0,
) -> np.ndarray:
    """Find each left feature in the right image of a rectified pair.

    Rectified means a point has the same row v in both images, and lies further left in the
    right image: disparity d = u_left - u_right > 0. Only candidates that obey this are
    compared, so the ratio test is not confused by similar corners on other rows.

    Args:
        left, right: features of the left and right image, pixels (u, v).
        ratio: ratio-test threshold.
        max_row_diff_px: largest accepted |v_left - v_right|.
        min_disparity_px: disparity must be greater than this.

    Returns:
        (N_left,) disparities in pixels, NaN where a left feature has no match.
    """
    disparity = np.full(len(left), np.nan)
    if len(left) == 0 or len(right) == 0:
        return disparity
    d = left.points[:, None, 0] - right.points[None, :, 0]  # (N_left, N_right)
    row_diff = np.abs(left.points[:, None, 1] - right.points[None, :, 1])
    allowed = (row_diff <= max_row_diff_px) & (d > min_disparity_px)
    pairs = match(left.descriptors, right.descriptors, ratio, allowed)
    disparity[pairs[:, 0]] = d[pairs[:, 0], pairs[:, 1]]
    return disparity


def points_from_disparity(
    pts_left: np.ndarray, disparity: np.ndarray, calib: StereoCalibration
) -> np.ndarray:
    """3D points from left pixels and disparities.

    By similar triangles Z = f * B / d. Then X and Y follow by undoing the projection
    u = f X / Z + cx. A disparity error e gives a depth error of about Z^2 e / (f B), so
    distant points are far less certain.

    Args:
        pts_left: (N, 2) pixels (u, v) in the left image.
        disparity: (N,) u_left - u_right in pixels; NaN means no match.
        calib: K and baseline (metres).

    Returns:
        (N, 3) points in the left camera frame, metres. NaN rows where disparity is NaN.
    """
    K = calib.K
    Z = K[0, 0] * calib.baseline / np.asarray(disparity, np.float64)
    X = (pts_left[:, 0] - K[0, 2]) * Z / K[0, 0]
    Y = (pts_left[:, 1] - K[1, 2]) * Z / K[1, 1]
    return np.column_stack([X, Y, Z])
