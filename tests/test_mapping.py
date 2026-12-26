"""Tests for vo/mapping.py: which features share a landmark, and what enters the window."""

import numpy as np

from vo.features import Features
from vo.geometry import make_pose, rotation_y
from vo.mapping import (
    Map,
    add_keyframe,
    apply_refinement,
    is_keyframe,
    landmarks_in_keyframe,
    latest_window,
)


def features(n: int) -> Features:
    points = np.column_stack([np.arange(n) * 10.0 + 100, np.full(n, 50.0)])
    return Features(points, np.zeros((n, 32), np.uint8))


def add(world: Map, matches: list, disparity: list, T=None, linked: bool = True):
    n = len(disparity)
    disparity = np.array(disparity, dtype=float)
    points_c = np.where(np.isfinite(disparity)[:, None], np.arange(3.0 * n).reshape(n, 3), np.nan)
    pairs = np.array(matches, dtype=int).reshape(-1, 2)
    T = np.eye(4) if T is None else T
    return add_keyframe(world, 0, T, features(n), disparity, points_c, pairs, linked)


def test_matched_features_keep_their_landmark() -> None:
    world = Map()
    add(world, [], [5, np.nan, 5], linked=False)  # feature 1 has no depth: no landmark
    second = add(world, [(2, 0)], [5, 5, np.nan])
    assert world.keyframes[0].landmark_ids.tolist() == [0, -1, 1]
    assert second.landmark_ids.tolist() == [1, 2, -1]
    assert len(world.points) == 3


def test_a_new_feature_gets_only_one_landmark() -> None:
    world = Map()
    add(world, [], [5, 5], linked=False)
    assert add(world, [(0, 0), (1, 0)], [5, 5]).landmark_ids.tolist() == [0, 2]


def test_landmarks_are_stored_in_world_and_read_back_in_camera() -> None:
    world = Map()
    T_w_c = make_pose(rotation_y(np.pi / 2), [1.0, 0.0, 2.0])
    keyframe = add(world, [], [5, 5], T=T_w_c, linked=False)
    # Point (0, 1, 2) in a camera at (1, 0, 2) looking along world +x.
    np.testing.assert_allclose(world.points[0], [3.0, 1.0, 2.0], atol=1e-12)
    np.testing.assert_allclose(
        landmarks_in_keyframe(world, keyframe), [[0, 1, 2], [3, 4, 5]], atol=1e-12
    )


def test_window_holds_shared_landmarks_only() -> None:
    world = Map()
    add(world, [], [5, 5, 5], linked=False)
    add(world, [(0, 1), (2, 0)], [np.nan, 4, 4])
    window = latest_window(world, 5)
    assert window.landmark_ids.tolist() == [0, 2]
    assert window.cam_index.tolist() == [0, 0, 1, 1]
    assert window.point_index.tolist() == [0, 1, 1, 0]
    np.testing.assert_allclose(
        window.observed, [[100, 50, 95], [120, 50, 115], [100, 50, np.nan], [110, 50, 106]]
    )


def test_window_is_limited_and_stops_at_a_tracking_failure() -> None:
    world = Map()
    for linked in (False, True, False, True, True):
        add(world, [(0, 0)] if linked else [], [5], linked=linked)
    assert len(latest_window(world, 2).keyframes) == 2
    window = latest_window(world, 5)
    assert len(window.keyframes) == 3 and not window.keyframes[0].linked


def test_is_keyframe() -> None:
    limits = (1.0, 0.1, 100)
    assert not is_keyframe(make_pose(rotation_y(0.05), [0, 0, 0.5]), 200, *limits)
    assert is_keyframe(make_pose(np.eye(3), [0, 0, 1.1]), 200, *limits)
    assert is_keyframe(make_pose(rotation_y(-0.2), [0, 0, 0]), 200, *limits)
    assert is_keyframe(np.eye(4), 50, *limits)


def test_refinement_moves_unshared_landmarks_with_their_keyframe() -> None:
    world = Map()
    add(world, [], [5, 5], linked=False)
    second = add(world, [(0, 0)], [5, 5])  # feature 1 starts a landmark only it has seen
    before = landmarks_in_keyframe(world, second)[1]
    window = latest_window(world, 5)
    T_new = make_pose(rotation_y(0.1), [0.3, 0.0, 0.2])
    apply_refinement(world, window, np.array([np.eye(4), T_new]), np.array([[7.0, 8.0, 9.0]]))
    np.testing.assert_allclose(landmarks_in_keyframe(world, second)[1], before, atol=1e-12)
    np.testing.assert_array_equal(world.points[0], [7.0, 8.0, 9.0])
    np.testing.assert_array_equal(second.T_w_c, T_new)
