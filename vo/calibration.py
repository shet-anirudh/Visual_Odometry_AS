"""Camera calibration from views of a flat checkerboard.

The board defines its own frame b: x along the rows of corners, y down the columns, z = 0 on
the board. For each view, OpenCV finds the board pose `T_c_b` and the shared intrinsics K and
distortion that best explain where the corners appear in the image.
"""

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Calibration:
    """Result of calibrating one camera.

    Attributes:
        K: (3, 3) intrinsic matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], in pixels.
        dist: (5,) distortion coefficients (k1, k2, p1, p2, k3), OpenCV's model.
        rms: root-mean-square reprojection error over all corners of all views, in pixels.
        view_errors: (V,) RMS reprojection error of each view, in pixels.
        image_size: (width, height) in pixels.
    """

    K: np.ndarray
    dist: np.ndarray
    rms: float
    view_errors: np.ndarray
    image_size: tuple[int, int]


def board_points(inner_corners: tuple[int, int], square_size: float) -> np.ndarray:
    """3D positions of the inner corners in the board frame.

    Args:
        inner_corners: (columns, rows) of inner corners, e.g. (9, 6) for a 10 x 7 square board.
        square_size: side of one square in metres.

    Returns:
        (columns * rows, 3) float32 points in metres, z = 0, row by row in the same order
        that `find_corners` returns image corners.
    """
    cols, rows = inner_corners
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    points = np.zeros((cols * rows, 3), np.float32)
    points[:, :2] = grid * square_size
    return points


def find_corners(
    image: np.ndarray, inner_corners: tuple[int, int]
) -> tuple[np.ndarray, float] | None:
    """Find the checkerboard's inner corners to sub-pixel accuracy.

    Uses OpenCV's sector-based detector, which is more accurate on blur and noise than the
    classic one and needs no separate sub-pixel refinement step.

    Args:
        image: (H, W) uint8 grayscale image.
        inner_corners: (columns, rows) of inner corners.

    Returns:
        None if the whole board was not found. Otherwise (corners, edge_width):
        corners are (columns * rows, 2) float64 pixels (u, v); edge_width is the mean width in
        pixels of the black-to-white transition, a sharpness measure (below ~3 px is sharp).
    """
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    found, corners = cv2.findChessboardCornersSB(image, inner_corners, flags=flags)
    if not found:
        return None
    edge_width = cv2.estimateChessboardSharpness(image, inner_corners, corners)[0][0]
    return corners.reshape(-1, 2).astype(np.float64), float(edge_width)


def calibrate(
    object_points: list[np.ndarray], image_points: list[np.ndarray], image_size: tuple[int, int]
) -> Calibration:
    """Solve for K and distortion from several views of the same board.

    Args:
        object_points: V arrays of (N, 3) board corners in the board frame, metres.
        image_points: V arrays of (N, 2) detected corners in pixels (u, v), same order.
        image_size: (width, height) in pixels.

    Returns:
        The calibration, with the RMS error of every view.
    """
    if len(object_points) != len(image_points):
        raise ValueError("need the same number of object and image point sets")
    if len(object_points) < 3:
        raise ValueError(f"need at least 3 views, got {len(object_points)}")
    obj = [np.asarray(p, np.float32).reshape(-1, 1, 3) for p in object_points]
    img = [np.asarray(p, np.float32).reshape(-1, 1, 2) for p in image_points]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img, image_size, None, None)
    view_errors = np.array(
        [
            reprojection_rms(o, i, K, dist, r, t)
            for o, i, r, t in zip(obj, img, rvecs, tvecs, strict=True)
        ]
    )
    return Calibration(K, dist.reshape(-1)[:5], float(rms), view_errors, tuple(image_size))


def reprojection_rms(
    object_points: np.ndarray,
    image_points: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> float:
    """RMS distance in pixels between detected corners and where the model projects them.

    Args:
        object_points: (N, 3) board corners in the board frame.
        image_points: (N, 2) detected corners in pixels.
        K, dist: camera model.
        rvec, tvec: board pose `T_c_b` as a Rodrigues vector and translation.
    """
    projected, _ = cv2.projectPoints(np.asarray(object_points, np.float64), rvec, tvec, K, dist)
    diff = projected.reshape(-1, 2) - np.asarray(image_points, np.float64).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))


def calibrate_with_rejection(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    image_size: tuple[int, int],
    outlier_factor: float = 3.0,
    min_views: int = 10,
    max_rounds: int = 3,
) -> tuple[Calibration, list[int]]:
    """Calibrate, drop views that fit far worse than the rest, and calibrate again.

    A view is dropped if its RMS error is more than `outlier_factor` times the median view
    error: for example, a frame where the detector mixed up the corner order, or motion blur.

    Args:
        object_points, image_points, image_size: as for `calibrate`.
        outlier_factor: how many times the median view error counts as an outlier.
        min_views: never go below this many views; raise if there are fewer to start with.
        max_rounds: stop after this many rejection rounds.

    Returns:
        (calibration, kept): the final calibration and the indices of the views it used.
    """
    if len(object_points) < min_views:
        raise ValueError(
            f"only {len(object_points)} usable views, need at least {min_views}: "
            "record a longer video with the whole board visible"
        )
    kept = list(range(len(object_points)))
    result = calibrate(object_points, image_points, image_size)
    for _ in range(max_rounds):
        limit = outlier_factor * np.median(result.view_errors)
        bad = {kept[i] for i, error in enumerate(result.view_errors) if error > limit}
        if not bad:
            break
        if len(kept) - len(bad) < min_views:
            log.warning(
                "not rejecting %d outlier views: would leave fewer than %d", len(bad), min_views
            )
            break
        log.info("rejecting %d views with error above %.2f px: %s", len(bad), limit, sorted(bad))
        kept = [i for i in kept if i not in bad]
        result = calibrate(
            [object_points[i] for i in kept], [image_points[i] for i in kept], image_size
        )
    return result, kept
