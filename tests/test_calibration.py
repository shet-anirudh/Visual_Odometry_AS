"""Synthetic tests for calibration: a made-up camera whose K and distortion are known exactly."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from vo.calibration import board_points, calibrate, calibrate_with_rejection, find_corners
from vo.dataset import iter_video_frames

IMAGE_SIZE = (1920, 1080)  # width, height of a 1080p phone video
TRUE_K = np.array([[1500.0, 0.0, 955.0], [0.0, 1500.0, 545.0], [0.0, 0.0, 1.0]])
TRUE_DIST = np.array([0.12, -0.30, 0.001, -0.0005, 0.20])  # typical phone lens
CORNERS = (9, 6)
SQUARE = 0.025


def synthetic_views(
    rng: np.random.Generator, n_views: int = 15, noise_px: float = 0.2
) -> list[np.ndarray]:
    """Project the board into the true camera from varied poses, with pixel noise.

    Each pose tilts the board up to about 30 degrees and places it 0.3-0.6 m away, anywhere
    the whole board stays in the image. Returns n_views arrays of (54, 2) pixels.
    """
    obj = board_points(CORNERS, SQUARE).astype(np.float64)
    centre = obj.mean(axis=0)
    views = []
    while len(views) < n_views:
        rvec = rng.uniform([-0.5, -0.5, -0.3], [0.5, 0.5, 0.3])
        R, _ = cv2.Rodrigues(rvec)
        position = rng.uniform([-0.15, -0.08, 0.3], [0.15, 0.08, 0.6])
        tvec = position - R @ centre  # puts the board centre at `position` in the camera frame
        pixels, _ = cv2.projectPoints(obj, rvec, tvec, TRUE_K, TRUE_DIST)
        pixels = pixels.reshape(-1, 2)
        inside = (pixels > 10).all() and (pixels < np.array(IMAGE_SIZE) - 10).all()
        if inside:
            views.append(pixels + rng.normal(0, noise_px, pixels.shape))
    return views


def max_undistortion_difference(
    K: np.ndarray, dist: np.ndarray, views: list[np.ndarray] | None = None
) -> float:
    """Largest disagreement, in pixels, between the true and an estimated camera model.

    Distortion coefficients trade off against each other, so comparing them one by one is
    misleading. What matters is whether both models straighten the image the same way. With
    `views`, only grid points inside the area the board covered are compared: a calibration
    says nothing about parts of the image the board never reached.
    """
    u, v = np.meshgrid(np.linspace(0, IMAGE_SIZE[0], 20), np.linspace(0, IMAGE_SIZE[1], 12))
    pixels = np.stack([u.ravel(), v.ravel()], axis=1)
    if views is not None:
        hull = cv2.convexHull(np.vstack(views).astype(np.float32))
        pixels = pixels[[cv2.pointPolygonTest(hull, (x, y), False) >= 0 for x, y in pixels]]
    pixels = pixels.reshape(-1, 1, 2)
    true = cv2.undistortPoints(pixels, TRUE_K, TRUE_DIST, P=TRUE_K)
    estimated = cv2.undistortPoints(pixels, K, dist, P=TRUE_K)
    return float(np.max(np.linalg.norm(true - estimated, axis=2)))


# ---------- board_points ----------


def test_board_points_grid() -> None:
    points = board_points((9, 6), 0.025)
    assert points.shape == (54, 3)
    np.testing.assert_allclose(points[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(points[1], [0.025, 0.0, 0.0])  # along the first row first
    np.testing.assert_allclose(points[9], [0.0, 0.025, 0.0])  # then the next row
    np.testing.assert_allclose(points[-1], [0.2, 0.125, 0.0], atol=1e-6)
    assert np.all(points[:, 2] == 0)


# ---------- calibrate ----------


def test_calibrate_recovers_known_camera_without_noise() -> None:
    rng = np.random.default_rng(0)
    views = synthetic_views(rng, noise_px=0.0)
    result = calibrate([board_points(CORNERS, SQUARE)] * len(views), views, IMAGE_SIZE)
    assert result.rms < 0.01
    np.testing.assert_allclose(result.K, TRUE_K, rtol=1e-3, atol=0.5)
    assert max_undistortion_difference(result.K, result.dist) < 0.1


def test_calibrate_recovers_known_camera_with_noise() -> None:
    """0.2 px of noise per coordinate gives about 0.28 px RMS: the model cannot fit noise.

    Bounds measured over 60 seeds with 40 views: RMS 0.26-0.28 px, fx within 0.12%, cy within
    1.6 px, and the two models within 2.6 px of each other inside the covered area. With only
    15 views that last figure reached 5.6 px, which is why the script uses up to 40 views.
    """
    rng = np.random.default_rng(1)
    views = synthetic_views(rng, n_views=40, noise_px=0.2)
    result = calibrate([board_points(CORNERS, SQUARE)] * len(views), views, IMAGE_SIZE)
    assert 0.2 < result.rms < 0.35
    assert result.K[0, 0] == pytest.approx(TRUE_K[0, 0], rel=0.01)
    assert result.K[1, 1] == pytest.approx(TRUE_K[1, 1], rel=0.01)
    assert result.K[0, 2] == pytest.approx(TRUE_K[0, 2], abs=10)
    assert result.K[1, 2] == pytest.approx(TRUE_K[1, 2], abs=10)
    assert max_undistortion_difference(result.K, result.dist, views) < 4.0
    assert result.view_errors.shape == (40,)


def test_calibrate_rejects_too_few_views() -> None:
    views = synthetic_views(np.random.default_rng(2), n_views=2)
    with pytest.raises(ValueError):
        calibrate([board_points(CORNERS, SQUARE)] * 2, views, IMAGE_SIZE)


# ---------- calibrate_with_rejection ----------


def test_rejection_drops_corrupted_view() -> None:
    """One view with 3 px of noise, like a motion-blurred frame, must be dropped.

    Over 100 seeds such a view had 11-17 times the median view error, and clean views at most
    1.4 times, so the default factor of 3 separates them. (Reversing the corner order is not
    a usable corruption: for this grid it equals turning the board 180 degrees, which fits.)
    """
    rng = np.random.default_rng(3)
    views = synthetic_views(rng, n_views=15)
    views[7] = views[7] + rng.normal(0, 3.0, views[7].shape)
    obj = [board_points(CORNERS, SQUARE)] * len(views)
    result, kept = calibrate_with_rejection(obj, views, IMAGE_SIZE, min_views=10)
    assert 7 not in kept
    assert len(kept) >= 10
    assert result.rms < 0.35
    assert result.K[0, 0] == pytest.approx(TRUE_K[0, 0], rel=0.01)


def test_rejection_keeps_all_clean_views() -> None:
    rng = np.random.default_rng(4)
    views = synthetic_views(rng, n_views=12)
    obj = [board_points(CORNERS, SQUARE)] * len(views)
    _, kept = calibrate_with_rejection(obj, views, IMAGE_SIZE, min_views=10)
    assert kept == list(range(12))


def test_rejection_needs_enough_views() -> None:
    views = synthetic_views(np.random.default_rng(5), n_views=5)
    with pytest.raises(ValueError, match="usable views"):
        calibrate_with_rejection([board_points(CORNERS, SQUARE)] * 5, views, IMAGE_SIZE)


# ---------- find_corners ----------


def render_board_view(square_px: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Draw a 10 x 7 square board, view it in perspective, and blur it a little.

    Returns the (720, 1280) uint8 image and the (54, 2) true inner corner pixels.
    """
    cols, rows = CORNERS[0] + 1, CORNERS[1] + 1
    margin = square_px
    board = np.full((rows * square_px + 2 * margin, cols * square_px + 2 * margin), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                y, x = margin + r * square_px, margin + c * square_px
                board[y : y + square_px, x : x + square_px] = 0
    # A filled pixel block [x0, x0 + s) has its edge at x0 - 0.5 in pixel-centre coordinates.
    i, j = np.meshgrid(np.arange(1, cols), np.arange(1, rows))
    corners = np.stack([margin + i.ravel() * square_px, margin + j.ravel() * square_px], 1) - 0.5
    h, w = board.shape
    source = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    target = np.float32([[300, 120], [1000, 180], [960, 640], [260, 600]])
    H = cv2.getPerspectiveTransform(source, target)
    image = cv2.warpPerspective(board, H, (1280, 720), flags=cv2.INTER_LINEAR, borderValue=255)
    image = cv2.GaussianBlur(image, (0, 0), 1.0)
    true = cv2.perspectiveTransform(corners.reshape(-1, 1, 2).astype(np.float64), H)
    return image, true.reshape(-1, 2)


def test_find_corners_on_rendered_board() -> None:
    image, true = render_board_view()
    found = find_corners(image, CORNERS)
    assert found is not None
    corners, edge_width = found
    assert corners.shape == (54, 2)
    # Match each true corner to the nearest detection, so the test does not depend on
    # which corner the detector starts from.
    distances = np.linalg.norm(true[:, None, :] - corners[None, :, :], axis=2)
    assert np.max(distances.min(axis=1)) < 0.3
    assert edge_width < 4.0


def test_find_corners_reports_blur() -> None:
    image, _ = render_board_view()
    sharp = find_corners(image, CORNERS)
    blurry = find_corners(cv2.GaussianBlur(image, (0, 0), 3.0), CORNERS)
    assert sharp is not None and blurry is not None
    assert blurry[1] > sharp[1]


def test_find_corners_returns_none_without_board() -> None:
    image = np.random.default_rng(6).integers(0, 255, (720, 1280), dtype=np.uint8)
    assert find_corners(image, CORNERS) is None


# ---------- iter_video_frames ----------


def test_iter_video_frames_steps_and_grayscale(tmp_path: Path) -> None:
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 120))
    for k in range(10):
        writer.write(np.full((120, 160, 3), 20 * k, np.uint8))  # brightness encodes the index
    writer.release()

    frames = list(iter_video_frames(path, step=3))
    assert [index for index, _ in frames] == [0, 3, 6, 9]
    for index, image in frames:
        assert image.shape == (120, 160)
        assert image.dtype == np.uint8
        assert abs(float(image.mean()) - 20 * index) < 5


def test_iter_video_frames_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list(iter_video_frames(tmp_path / "missing.mp4"))
