"""Synthetic tests for stereo depth and PnP. No dataset needed."""

import cv2
import numpy as np
import pytest

from vo.dataset import StereoCalibration
from vo.features import Features
from vo.geometry import invert_pose, make_pose, rotation_y
from vo.metrics import rotation_error_deg
from vo.motion import pnp_pose
from vo.stereo import match_stereo, points_from_disparity

K = np.array([[707.0, 0.0, 601.9], [0.0, 707.0, 183.1], [0.0, 0.0, 1.0]])
B = 0.54
P0 = np.hstack([K, np.zeros((3, 1))])
P1 = np.hstack([K, K @ [[-B], [0.0], [0.0]]])
CALIB = StereoCalibration(K=K, baseline=B, P0=P0, P1=P1)
T_W_CURR = make_pose(rotation_y(np.radians(1.0)), [0.05, 0.0, 1.0])  # forward, turning right


def project(points: np.ndarray, P: np.ndarray = P0) -> np.ndarray:
    """(N, 3) points in the left camera frame -> (N, 2) pixels through a 3x4 matrix."""
    x = points @ P[:, :3].T + P[:, 3]
    return x[:, :2] / x[:, 2:]


def scene(rng: np.random.Generator, n: int = 400) -> np.ndarray:
    """(n, 3) points 5-50 m ahead of the previous camera."""
    return np.c_[rng.uniform(-10, 10, n), rng.uniform(-3, 2, n), rng.uniform(5, 50, n)]


def move(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ T[:3, :3].T + T[:3, 3]


# ---------- depth ----------


def test_points_from_disparity_recovers_projected_points() -> None:
    points = scene(np.random.default_rng(0))
    left, right = project(points), project(points, P1)
    np.testing.assert_allclose(left[:, 1], right[:, 1], atol=1e-9)  # same row
    result = points_from_disparity(left, left[:, 0] - right[:, 0], CALIB)
    np.testing.assert_allclose(result, points, atol=1e-8)


def test_depth_error_grows_with_the_square_of_depth() -> None:
    depths = np.array([10.0, 20.0])
    disparity = K[0, 0] * B / depths
    pixels = np.tile([601.9, 183.1], (2, 1))
    error = depths - points_from_disparity(pixels, disparity + 0.01, CALIB)[:, 2]
    assert error[1] / error[0] == pytest.approx(4.0, rel=0.01)


def test_missing_disparity_gives_nan_point() -> None:
    assert np.isnan(points_from_disparity(np.array([[1.0, 2.0]]), [np.nan], CALIB)).all()


# ---------- match_stereo ----------


def random_descriptors(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(0, 256, (n, 32), dtype=np.uint8)


def test_match_stereo_finds_disparity_despite_shuffling_and_noise() -> None:
    rng = np.random.default_rng(1)
    points, desc = scene(rng), random_descriptors(rng, 400)
    left, right = project(points), project(points, P1)
    noisy = right + rng.uniform(-0.4, 0.4, right.shape)
    order = rng.permutation(400)
    result = match_stereo(Features(left, desc), Features(noisy[order], desc[order]))
    found = np.isfinite(result)
    # A left feature with one candidate is dropped: the ratio test has nothing to compare it with.
    # Every feature with two or more candidates must be found.
    row_diff = np.abs(left[:, None, 1] - noisy[None, :, 1])
    d = left[:, None, 0] - noisy[None, :, 0]
    candidates = ((row_diff <= 1.0) & (d > 1.0)).sum(axis=1)
    np.testing.assert_array_equal(found, candidates >= 2)
    np.testing.assert_allclose(result[found], (left - noisy)[found, 0], atol=1e-9)


@pytest.mark.parametrize("offset", [(-20.0, 3.0), (5.0, 0.0), (-0.5, 0.0)])
def test_match_stereo_rejects_impossible_pairs(offset: tuple[float, float]) -> None:
    """Right points on another row, further right (negative disparity), or too far away."""
    rng = np.random.default_rng(2)
    # Rows 10 px apart, two points per row, so every left point has right points near it.
    pts = np.array([[u, 10.0 * r] for r in range(1, 30) for u in (300.0, 310.0)])
    desc = random_descriptors(rng, len(pts))
    result = match_stereo(Features(pts, desc), Features(pts + offset, desc))
    true_disparity = np.isclose(result, -offset[0])
    assert not true_disparity.any()


def test_match_stereo_handles_empty() -> None:
    empty = Features(np.zeros((0, 2)), np.zeros((0, 32), np.uint8))
    some = Features(np.ones((3, 2)), np.zeros((3, 32), np.uint8))
    assert match_stereo(empty, some).shape == (0,)
    assert np.isnan(match_stereo(some, empty)).all()


# ---------- pnp_pose ----------


def test_pnp_exact_without_noise() -> None:
    points = scene(np.random.default_rng(3))
    T = invert_pose(T_W_CURR)
    est = pnp_pose(points, project(points), project(move(T, points)), K)
    assert est.ok
    np.testing.assert_allclose(est.T_curr_prev, T, atol=1e-5)


def test_pnp_with_noisy_depth_and_outliers() -> None:
    """Pixel and disparity noise plus 30% wrong matches: metric motion within a few cm."""
    cv2.setRNGSeed(0)
    rng = np.random.default_rng(4)
    points = scene(rng)
    T = invert_pose(T_W_CURR)
    left = project(points)
    disparity = left[:, 0] - project(points, P1)[:, 0] + rng.normal(0, 0.3, len(points))
    curr = project(move(T, points)) + rng.normal(0, 0.3, (len(points), 2))
    bad = rng.choice(len(points), 120, replace=False)
    curr[bad] = rng.uniform([0, 0], [1241, 376], (120, 2))
    est = pnp_pose(points_from_disparity(left, disparity, CALIB), left, curr, K)
    assert est.ok
    assert est.inliers[bad].sum() < 5
    assert rotation_error_deg(est.T_curr_prev[:3, :3], T[:3, :3]) < 0.1
    assert np.linalg.norm(est.T_curr_prev[:3, 3] - T[:3, 3]) < 0.05


def test_pnp_returns_T_curr_prev() -> None:
    # The camera moves 1 m forward, so static points come 1 m closer: t_z = -1.
    points = scene(np.random.default_rng(5))
    curr = project(points - [0, 0, 1.0])
    est = pnp_pose(points, project(points), curr, K)
    np.testing.assert_allclose(est.T_curr_prev[:3, 3], [0, 0, -1.0], atol=1e-5)


def test_pnp_weak_frames() -> None:
    rng = np.random.default_rng(6)
    points = scene(rng)
    left = project(points)
    few = pnp_pose(points[:10], left[:10], left[:10] + 5, K)
    assert not few.ok and not few.standstill
    still = pnp_pose(points, left, left + 0.1, K)
    assert not still.ok and still.standstill
    random = pnp_pose(points, left, rng.uniform([0, 0], [1241, 376], left.shape), K)
    assert not random.ok and not random.standstill
    for est in (few, still, random):
        np.testing.assert_array_equal(est.T_curr_prev, np.eye(4))
