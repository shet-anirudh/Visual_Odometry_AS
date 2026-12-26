"""Synthetic tests for vo/bundle.py: known cameras and landmarks."""

import numpy as np
import pytest

from vo.bundle import bundle_adjust, jacobian_sparsity, stereo_residuals
from vo.dataset import StereoCalibration
from vo.geometry import invert_pose, make_pose, rotation_angle, rotation_y

K = np.array([[707.0, 0.0, 601.9], [0.0, 707.0, 183.1], [0.0, 0.0, 1.0]])
B = 0.54
CALIB = StereoCalibration(
    K, B, np.hstack([K, np.zeros((3, 1))]), np.hstack([K, K @ [[-B], [0.0], [0.0]]])
)


def observe(T_w_c: np.ndarray, points_w: np.ndarray, cams: np.ndarray, pts: np.ndarray):
    """Exact (u_left, v, u_right), through the 3x4 matrices rather than the code under test."""
    result = []
    for c, p in zip(cams, pts, strict=True):
        x = invert_pose(T_w_c[c]) @ np.append(points_w[p], 1.0)
        left, right = CALIB.P0 @ x, CALIB.P1 @ x
        result.append([left[0] / left[2], left[1] / left[2], right[0] / right[2]])
    return np.array(result)


def problem(rng: np.random.Generator, noise_px: float = 0.0, outliers: float = 0.0):
    """Five cameras, 1.5 m apart on a gentle curve, all seeing 150 points."""
    T_w_c = np.array([make_pose(rotation_y(0.02 * k), [0.02 * k, 0, 1.5 * k]) for k in range(5)])
    points = np.c_[rng.uniform(-10, 10, 150), rng.uniform(-3, 2, 150), rng.uniform(12, 50, 150)]
    cams, pts = (a.ravel() for a in np.meshgrid(np.arange(5), np.arange(150), indexing="ij"))
    observed = observe(T_w_c, points, cams, pts) + rng.normal(0, noise_px, (len(cams), 3))
    bad = rng.random(len(cams)) < outliers
    observed[bad] += rng.uniform(-30, 30, (bad.sum(), 3))
    return T_w_c, points, cams, pts, observed


def disturb(rng: np.random.Generator, T_w_c: np.ndarray, points: np.ndarray):
    """A starting guess: every camera but the first off by ~5 cm and ~0.3 deg, points by 2%."""
    start = [T_w_c[0]]
    for T in T_w_c[1:]:
        start.append(T @ make_pose(rotation_y(rng.normal(0, 0.005)), rng.normal(0, 0.05, 3)))
    return np.array(start), points * rng.normal(1, 0.02, (len(points), 1))


def pose_errors(est: np.ndarray, true: np.ndarray) -> tuple[float, float]:
    """Largest position error (m) and rotation error (rad) over the cameras."""
    position = np.linalg.norm(est[:, :3, 3] - true[:, :3, 3], axis=1).max()
    angle = max(rotation_angle(a[:3, :3].T @ b[:3, :3]) for a, b in zip(est, true, strict=True))
    return position, angle


def residuals_at(T_w_c, points, cams, pts, observed) -> np.ndarray:
    T_c_w = np.array([invert_pose(T) for T in T_w_c])
    return stereo_residuals(T_c_w[cams, :3, :3], T_c_w[cams, :3, 3], points[pts], observed, CALIB)


def test_residual_is_zero_at_the_truth() -> None:
    residuals = residuals_at(*problem(np.random.default_rng(0)))
    np.testing.assert_allclose(residuals, 0, atol=1e-9)


def test_residual_is_predicted_minus_measured() -> None:
    T_w_c, points, cams, pts, observed = problem(np.random.default_rng(0))
    residuals = residuals_at(T_w_c, points, cams, pts, observed - [1.0, 2.0, 3.0])
    np.testing.assert_allclose(residuals, np.tile([1.0, 2.0, 3.0], (len(cams), 1)), atol=1e-9)


def test_missing_right_pixel_gives_zero_residual() -> None:
    T_w_c, points, cams, pts, observed = problem(np.random.default_rng(0))
    observed[:, 2] = np.nan
    residuals = residuals_at(T_w_c, points + 1.0, cams, pts, observed)
    assert (residuals[:, 2] == 0).all() and (residuals[:, 0] != 0).any()


def test_bundle_recovers_exact_poses_without_noise() -> None:
    rng = np.random.default_rng(1)
    T_w_c, points, cams, pts, observed = problem(rng)
    start = disturb(rng, T_w_c, points)
    result = bundle_adjust(*start, cams, pts, observed, CALIB)
    position, angle = pose_errors(result.T_w_c, T_w_c)
    assert position < 1e-3 and angle < 1e-4
    assert result.median_px_after < 0.01 < result.median_px_before


def test_bundle_with_noise_and_outliers() -> None:
    """0.5 px noise and 5% wrong observations: much closer to the truth than the start."""
    rng = np.random.default_rng(2)
    T_w_c, points, cams, pts, observed = problem(rng, noise_px=0.5, outliers=0.05)
    start = disturb(rng, T_w_c, points)
    before = pose_errors(start[0], T_w_c)
    after = pose_errors(bundle_adjust(*start, cams, pts, observed, CALIB).T_w_c, T_w_c)
    assert after[0] < 0.03 and after[0] < before[0] / 3
    assert after[1] < 0.001 and after[1] < before[1] / 3


def test_bundle_corrects_a_wrong_scale() -> None:
    """Shrink the whole scene by 5%: left pixels cannot tell, the right image can."""
    T_w_c, points, cams, pts, observed = problem(np.random.default_rng(3))
    small = T_w_c.copy()
    small[:, :3, 3] *= 0.95
    fixed = bundle_adjust(small, points * 0.95, cams, pts, observed, CALIB)
    assert np.linalg.norm(fixed.T_w_c[-1][:3, 3]) == pytest.approx(
        np.linalg.norm(T_w_c[-1][:3, 3]), rel=1e-3
    )
    left_only = observed.copy()
    left_only[:, 2] = np.nan
    unseen = bundle_adjust(small, points * 0.95, cams, pts, left_only, CALIB)
    np.testing.assert_allclose(unseen.T_w_c, small, atol=1e-6)


def test_first_camera_is_fixed_and_input_unchanged() -> None:
    rng = np.random.default_rng(4)
    T_w_c, points, cams, pts, observed = problem(rng, noise_px=0.5)
    start, start_points = disturb(rng, T_w_c, points)
    copies = start.copy(), start_points.copy()
    result = bundle_adjust(start, start_points, cams, pts, observed, CALIB)
    np.testing.assert_array_equal(result.T_w_c[0], start[0])
    np.testing.assert_array_equal(start, copies[0])
    np.testing.assert_array_equal(start_points, copies[1])


def test_sparsity_covers_only_own_camera_and_landmark() -> None:
    pattern = jacobian_sparsity(np.array([0, 2]), np.array([1, 0]), n_cams=3, n_points=2)
    assert pattern.shape == (6, 6 * 2 + 3 * 2)
    dense = pattern.toarray().astype(bool)
    assert np.flatnonzero(dense[0]).tolist() == [15, 16, 17]  # fixed camera: landmark 1 only
    assert np.flatnonzero(dense[3]).tolist() == [6, 7, 8, 9, 10, 11, 12, 13, 14]
