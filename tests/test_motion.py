"""Synthetic tests for vo/features.py, vo/motion.py and vo/metrics.py. No dataset needed."""

import logging

import cv2
import numpy as np
import pytest

from vo.features import detect, match
from vo.geometry import invert_pose, make_pose, rotation_y
from vo.metrics import (
    relative_poses,
    rotation_angle,
    rotation_error_deg,
    translation_direction_error_deg,
)
from vo.motion import epipolar_distances, other_rotation, relative_pose

K = np.array([[707.0, 0.0, 601.9], [0.0, 707.0, 183.1], [0.0, 0.0, 1.0]])  # KITTI-like
W, H = 1241, 376


def project(points_c: np.ndarray) -> np.ndarray:
    """(N, 3) points in a camera frame -> (N, 2) pixels (u, v)."""
    x = points_c @ K.T
    return x[:, :2] / x[:, 2:]


def street_scene(
    rng: np.random.Generator,
    T_w_curr: np.ndarray,
    n: int = 400,
    noise_px: float = 0.3,
    outlier_fraction: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Points 4-60 m ahead seen from two camera poses, with pixel noise and wrong matches.

    The previous camera is the world frame; `T_w_curr` is where the current camera is.

    Returns:
        pts_prev (N, 2), pts_curr (N, 2), the true `T_curr_prev`, and the indices of the
        matches replaced by random pixels (the outliers).
    """
    T_curr_prev = invert_pose(T_w_curr)
    world = np.c_[rng.uniform(-15, 15, 4 * n), rng.uniform(-3, 2, 4 * n), rng.uniform(4, 60, 4 * n)]
    in_curr = world @ T_curr_prev[:3, :3].T + T_curr_prev[:3, 3]
    a, b = project(world), project(in_curr)
    visible = (
        (in_curr[:, 2] > 1)
        & (a >= 0).all(1)
        & (a < [W, H]).all(1)
        & (b >= 0).all(1)
        & (b < [W, H]).all(1)
    )
    a, b = a[visible][:n], b[visible][:n]
    a = a + rng.normal(0, noise_px, a.shape)
    b = b + rng.normal(0, noise_px, b.shape)
    outliers = rng.choice(len(b), int(outlier_fraction * len(b)), replace=False)
    b[outliers] = rng.uniform([0, 0], [W, H], (len(outliers), 2))
    return a, b, T_curr_prev, outliers


# The camera drives 1 m forward, drifts 5 cm right and turns 1 degree right.
FORWARD_AND_TURN = make_pose(rotation_y(np.radians(1.0)), [0.05, 0.0, 1.0])


# ---------- relative_pose ----------


def test_relative_pose_exact_without_noise() -> None:
    cv2.setRNGSeed(0)
    a, b, T_true, outliers = street_scene(np.random.default_rng(0), FORWARD_AND_TURN, noise_px=0)
    est = relative_pose(a, b, K)
    assert est.ok
    # Bounds from 100 seeds: rotation error at most 0.043 deg, direction at most 0.93 deg.
    assert rotation_error_deg(est.T_curr_prev[:3, :3], T_true[:3, :3]) < 0.1
    assert translation_direction_error_deg(est.T_curr_prev[:3, 3], T_true[:3, 3]) < 2.0
    assert np.linalg.norm(est.T_curr_prev[:3, 3]) == pytest.approx(1.0)


def test_relative_pose_with_noise_and_outliers() -> None:
    """0.3 px noise and 30% wrong matches. Over 100 seeds: rotation error median 0.038 deg,
    max 0.17; direction median 1.0 deg, max 6.7; at most 4.2% of outliers kept as inliers."""
    cv2.setRNGSeed(0)
    a, b, T_true, outliers = street_scene(np.random.default_rng(1), FORWARD_AND_TURN)
    est = relative_pose(a, b, K)
    assert est.ok
    assert rotation_error_deg(est.T_curr_prev[:3, :3], T_true[:3, :3]) < 0.3
    assert translation_direction_error_deg(est.T_curr_prev[:3, 3], T_true[:3, 3]) < 10.0
    assert est.inliers[outliers].mean() < 0.1  # outliers rejected
    good = np.setdiff1d(np.arange(len(a)), outliers)
    assert est.inliers[good].mean() > 0.9  # real matches kept
    assert est.median_error_px < 0.6  # about the noise level


def test_relative_pose_returns_T_curr_prev() -> None:
    """Direction convention, the most likely bug: the camera moves forward (+z in the world),
    so a static point is now closer: in the current frame it moved backwards (-z)."""
    cv2.setRNGSeed(0)
    forward = make_pose(np.eye(3), [0.0, 0.0, 1.0])
    a, b, _, _ = street_scene(np.random.default_rng(2), forward, noise_px=0, outlier_fraction=0)
    t = relative_pose(a, b, K).T_curr_prev[:3, 3]
    np.testing.assert_allclose(t, [0.0, 0.0, -1.0], atol=0.02)


def test_relative_pose_turn_direction() -> None:
    """Turning right (positive angle about y, which points down) must come back as the
    inverse rotation in T_curr_prev, not the same one."""
    cv2.setRNGSeed(0)
    turn_right = make_pose(rotation_y(np.radians(3.0)), [0.0, 0.0, 1.0])
    a, b, _, _ = street_scene(np.random.default_rng(3), turn_right, noise_px=0, outlier_fraction=0)
    R = relative_pose(a, b, K).T_curr_prev[:3, :3]
    assert rotation_error_deg(R, rotation_y(np.radians(-3.0))) < 0.05
    assert rotation_error_deg(R, rotation_y(np.radians(3.0))) > 5.0


def test_relative_pose_weak_too_few_matches(caplog: pytest.LogCaptureFixture) -> None:
    a, b, _, _ = street_scene(np.random.default_rng(4), FORWARD_AND_TURN, n=20)
    with caplog.at_level(logging.INFO):
        est = relative_pose(a, b, K, min_inliers=30)
    assert not est.ok
    assert "matches" in est.reason
    np.testing.assert_array_equal(est.T_curr_prev, np.eye(4))
    assert "weak frame" in caplog.text  # reported, not hidden


def test_relative_pose_weak_no_motion() -> None:
    a, _, _, _ = street_scene(np.random.default_rng(5), FORWARD_AND_TURN, noise_px=0)
    est = relative_pose(a, a + 0.1, K)
    assert not est.ok
    assert "no motion" in est.reason


def test_relative_pose_rejects_implausible_rotation() -> None:
    """A 40 degree turn between frames is impossible for a car at 10 Hz: report it as weak."""
    cv2.setRNGSeed(0)
    big_turn = make_pose(rotation_y(np.radians(40.0)), [0.0, 0.0, 1.0])
    rng = np.random.default_rng(11)
    a, b, _, _ = street_scene(rng, big_turn, noise_px=0, outlier_fraction=0)
    assert len(a) >= 30
    est = relative_pose(a, b, K, max_rotation_deg=30.0)
    assert not est.ok
    assert "implausible rotation" in est.reason
    assert relative_pose(a, b, K, max_rotation_deg=60.0).ok  # same data, looser limit


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_relative_pose_corrects_a_flipped_rotation(monkeypatch, sign: float) -> None:
    """If recoverPose picks the solution turned by 180 degrees, the true motion is still found.

    Both signs of the wrong translation are tried: the points in front must decide.
    """
    cv2.setRNGSeed(0)
    rng = np.random.default_rng(12)
    a, b, T_true, _ = street_scene(rng, FORWARD_AND_TURN, noise_px=0, outlier_fraction=0)
    real = cv2.recoverPose

    def flipped(E, *args, **kwargs):
        n, R, t, mask = real(E, *args, **kwargs)
        return n, other_rotation(E, R), sign * t, mask

    monkeypatch.setattr(cv2, "recoverPose", flipped)
    est = relative_pose(a, b, K)
    assert est.ok and "replaced" in est.reason
    assert rotation_error_deg(est.T_curr_prev[:3, :3], T_true[:3, :3]) < 0.05
    assert translation_direction_error_deg(est.T_curr_prev[:3, 3], T_true[:3, 3]) < 1.0


def test_relative_pose_rejects_unknown_method() -> None:
    a, b, _, _ = street_scene(np.random.default_rng(6), FORWARD_AND_TURN)
    with pytest.raises(ValueError, match="method"):
        relative_pose(a, b, K, method="MAGIC")


def test_epipolar_distance_zero_for_true_motion() -> None:
    a, b, T, _ = street_scene(
        np.random.default_rng(7), FORWARD_AND_TURN, noise_px=0, outlier_fraction=0
    )
    t = T[:3, 3] / np.linalg.norm(T[:3, 3])
    assert epipolar_distances(a, b, K, T[:3, :3], t).max() < 1e-6
    assert epipolar_distances(a, b + [0.0, 2.0], K, T[:3, :3], t).mean() > 0.5


# ---------- metrics ----------


@pytest.mark.parametrize("angle_deg", [0.0, 0.01, 1.0, 90.0, 179.0])
def test_rotation_angle(angle_deg: float) -> None:
    assert np.degrees(rotation_angle(rotation_y(np.radians(angle_deg)))) == pytest.approx(
        angle_deg, abs=1e-9
    )


def test_rotation_error_is_symmetric_and_zero_for_equal() -> None:
    R1, R2 = rotation_y(0.2), rotation_y(0.25)
    assert rotation_error_deg(R1, R1) == pytest.approx(0.0, abs=1e-12)
    assert rotation_error_deg(R1, R2) == pytest.approx(np.degrees(0.05))
    assert rotation_error_deg(R2, R1) == pytest.approx(np.degrees(0.05))


def test_translation_direction_ignores_length() -> None:
    assert translation_direction_error_deg([0, 0, 2], [0, 0, 0.5]) == pytest.approx(0.0, abs=1e-6)
    assert translation_direction_error_deg([1, 0, 0], [0, 0, 1]) == pytest.approx(90.0)


def test_relative_poses_matches_chaining() -> None:
    T_w_c = np.array([make_pose(rotation_y(0.1 * k), [0.2 * k, 0, k]) for k in range(4)])
    rel = relative_poses(T_w_c)
    assert rel.shape == (3, 4, 4)
    for k in range(3):  # T_w_(k+1) = T_w_k @ inv(T_(k+1)_k), as in chain_poses
        np.testing.assert_allclose(T_w_c[k] @ invert_pose(rel[k]), T_w_c[k + 1], atol=1e-12)


# ---------- features ----------


def textured_image(rng: np.random.Generator, shape: tuple[int, int] = (376, 1241)) -> np.ndarray:
    """Random blobs at several scales: plenty of corners everywhere, like a busy street."""
    image = np.zeros(shape, np.float32)
    for sigma in (1.5, 4.0, 10.0):
        image += cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), sigma) * sigma
    image = (image - image.min()) / (image.max() - image.min()) * 255
    return image.astype(np.uint8)


def test_detect_spreads_features_over_grid() -> None:
    image = textured_image(np.random.default_rng(8))
    feats = detect(image, n_features=800, grid=(4, 8))
    assert feats.points.shape[1] == 2 and feats.descriptors.shape == (len(feats), 32)
    assert 600 <= len(feats) <= 800
    rows = np.minimum((feats.points[:, 1] * 4 / H).astype(int), 3)
    cols = np.minimum((feats.points[:, 0] * 8 / W).astype(int), 7)
    counts = np.bincount(rows * 8 + cols, minlength=32)
    assert counts.max() <= 25  # each cell keeps at most its share: ceil(800 / 32)
    assert (counts > 0).all()  # and every cell gets some


def test_detect_and_match_recover_known_shift() -> None:
    image = textured_image(np.random.default_rng(9))
    shift = np.array([6.3, -2.7])
    moved = cv2.warpAffine(image, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (W, H))
    a, b = detect(image, 1000), detect(moved, 1000)
    pairs = match(a.descriptors, b.descriptors, ratio=0.75)
    assert len(pairs) > 300
    motion = b.points[pairs[:, 1]] - a.points[pairs[:, 0]]
    np.testing.assert_allclose(np.median(motion, axis=0), shift, atol=0.5)
    assert np.mean(np.linalg.norm(motion - shift, axis=1) < 2.0) > 0.9


def test_match_ratio_test_drops_ambiguous() -> None:
    rng = np.random.default_rng(10)
    query = rng.integers(0, 256, (2, 32), dtype=np.uint8)
    unique = query[0].copy()
    twin_a, twin_b = query[1].copy(), query[1].copy()
    twin_a[:2] ^= np.array([0b11111, 0b11111], np.uint8)  # 10 bits away from query[1]
    twin_b[:2] ^= np.array(
        [0b11111, 0b111111], np.uint8
    )  # 11 bits away: 10 < 0.75 * 11 fails, so ambiguous
    unrelated = rng.integers(0, 256, (5, 32), dtype=np.uint8)
    train = np.vstack([unique, twin_a, twin_b, unrelated])
    pairs = match(query, train, ratio=0.75)
    assert pairs.tolist() == [[0, 0]]  # query[0] matched, ambiguous query[1] dropped


def test_match_handles_empty() -> None:
    assert match(np.zeros((0, 32), np.uint8), np.zeros((5, 32), np.uint8)).shape == (0, 2)
    assert match(np.zeros((3, 32), np.uint8), np.zeros((1, 32), np.uint8)).shape == (0, 2)
