"""Synthetic tests for vo/loop.py: recognition, verification, and rejection of false loops."""

from pathlib import Path

import cv2
import numpy as np
import yaml
from test_posegraph import drifting, square_drive

from vo.dataset import StereoCalibration
from vo.features import Features
from vo.geometry import invert_pose, make_pose, rotation_angle, rotation_y
from vo.loop import Loop, candidates, correct_poses, find_loops, similarity, verify
from vo.mapping import Keyframe

CONFIG = yaml.safe_load((Path(__file__).parents[1] / "configs/stereo_slam.yaml").read_text())
K = np.array([[707.0, 0.0, 601.9], [0.0, 707.0, 183.1], [0.0, 0.0, 1.0]])
B = 0.54
CALIB = StereoCalibration(
    K, B, np.hstack([K, np.zeros((3, 1))]), np.hstack([K, K @ [[-B], [0.0], [0.0]]])
)


def place(rng: np.random.Generator, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """A place: n points 5-40 m ahead of its reference camera, and their descriptors."""
    points = np.c_[rng.uniform(-8, 8, n), rng.uniform(-3, 2, n), rng.uniform(5, 40, n)]
    return points, rng.integers(0, 256, (n, 32), dtype=np.uint8)


def view(
    rng: np.random.Generator,
    where: tuple[np.ndarray, np.ndarray],
    T_ref_c: np.ndarray,
    T_w_c: np.ndarray,
) -> Keyframe:
    """The place seen from `T_ref_c`, with pixel noise and 5% of the descriptor bits changed."""
    points, desc = where
    T = invert_pose(T_ref_c)
    p = points @ T[:3, :3].T + T[:3, 3]
    pixels = (p @ K.T)[:, :2] / p[:, 2:] + rng.normal(0, 0.3, (len(p), 2))
    disparity = K[0, 0] * B / p[:, 2] + rng.normal(0, 0.3, len(p))
    flips = np.packbits(rng.random((len(p), 256)) < 0.05, axis=1)
    order = rng.permutation(len(p))
    features = Features(pixels[order], (desc ^ flips)[order])
    return Keyframe(0, T_w_c, features, disparity[order], np.full(len(p), -1), True)


NEARBY = make_pose(rotation_y(0.05), [0.4, 0.0, 1.0])


def test_same_place_scores_higher_than_another() -> None:
    rng = np.random.default_rng(0)
    home, away = place(rng), place(rng)
    views = [view(rng, p, np.eye(4), np.eye(4)) for p in (home, away, home)]
    scores = similarity([v.features.descriptors for v in views], 200, seed=0)
    np.testing.assert_allclose(np.diag(scores), 1.0)
    assert scores[0, 2] > 2 * scores[0, 1]


def test_candidates_skip_recent_and_unlike_keyframes() -> None:
    scores = np.eye(5)
    scores[4, :4] = [0.5, 0.9, 0.1, 1.0]
    travelled = np.array([0.0, 10, 20, 95, 100])
    assert candidates(scores, travelled, 4, 50.0, 0.4, 3) == [1, 0]
    assert candidates(scores, travelled, 4, 50.0, 0.4, 1) == [1]
    assert candidates(scores, travelled, 0, 50.0, 0.4, 3) == []


def test_verify_returns_pose_of_b_in_a() -> None:
    cv2.setRNGSeed(0)
    rng = np.random.default_rng(1)
    home = place(rng)
    a, b = view(rng, home, np.eye(4), np.eye(4)), view(rng, home, NEARBY, np.eye(4))
    T_a_b, inliers = verify(a, b, CALIB, 0.75, CONFIG["verification"])
    assert inliers > 100
    np.testing.assert_allclose(T_a_b[:3, 3], NEARBY[:3, 3], atol=0.1)
    assert np.degrees(rotation_angle(T_a_b[:3, :3].T @ NEARBY[:3, :3])) < 0.3


def test_verify_accepts_exactly_the_same_view() -> None:
    a = view(np.random.default_rng(2), place(np.random.default_rng(2)), np.eye(4), np.eye(4))
    T_a_b, _ = verify(a, a, CALIB, 0.75, CONFIG["verification"])
    np.testing.assert_allclose(T_a_b, np.eye(4), atol=0.02)


def test_verify_rejects_a_lookalike_with_different_geometry() -> None:
    """The same corners in other positions, like two similar buildings."""
    rng = np.random.default_rng(3)
    points, desc = place(rng)
    other = place(rng)[0]
    a = view(rng, (points, desc), np.eye(4), np.eye(4))
    b = view(rng, (other, desc), np.eye(4), np.eye(4))
    assert verify(a, b, CALIB, 0.75, CONFIG["verification"]) is None


def test_find_loops_links_only_the_revisited_place() -> None:
    rng = np.random.default_rng(4)
    places = [place(rng) for _ in range(7)]
    keyframes = []
    for k, p in enumerate([*places[:6], places[0]]):  # 20 m apart, and back at the first place
        pose = make_pose(np.eye(3), [0, 0, 20.0 * k])
        # Neighbours share half their points, as real keyframes do.
        nearby = places[k + 1] if k < 6 else places[1]
        mixed = tuple(np.concatenate([x, y[:150]]) for x, y in zip(p, nearby, strict=True))
        keyframes.append(view(rng, mixed, NEARBY if k == 6 else np.eye(4), pose))
    loops = find_loops(keyframes, CALIB, 0.75, CONFIG)
    assert [(loop.old, loop.new) for loop in loops] == [(0, 6)]


def test_correct_poses_drops_a_false_loop() -> None:
    truth = square_drive()
    tracked = drifting(truth, np.random.default_rng(5))
    good = [Loop(k, 80 - k, invert_pose(truth[k]) @ truth[80 - k], 100, 0.9) for k in range(4)]
    false = Loop(20, 60, np.eye(4), 50, 0.8)  # claims two opposite corners are one place
    loops = [*good, false]
    fixed = correct_poses(tracked, loops, CONFIG["pose_graph"])
    assert [loop.kept for loop in loops] == [True] * 4 + [False]
    before = np.linalg.norm(tracked[:, :3, 3] - truth[:, :3, 3], axis=1).max()
    after = np.linalg.norm(fixed[:, :3, 3] - truth[:, :3, 3], axis=1).max()
    assert after < before / 4


def test_correct_poses_without_loops_changes_nothing() -> None:
    tracked = drifting(square_drive(), np.random.default_rng(6))
    np.testing.assert_array_equal(correct_poses(tracked, [], CONFIG["pose_graph"]), tracked)
