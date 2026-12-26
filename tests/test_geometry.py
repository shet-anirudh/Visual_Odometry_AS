"""Synthetic tests for vo/geometry.py. No dataset needed: every answer is known exactly."""

import numpy as np
import pytest

from vo.geometry import chain_poses, chain_scaled_poses, invert_pose, make_pose, rotation_y


def random_pose(rng: np.random.Generator) -> np.ndarray:
    """A random rigid pose: rotation from the QR of a random matrix, translation up to 10 m."""
    Q, Rq = np.linalg.qr(rng.normal(size=(3, 3)))
    Q = Q * np.sign(np.diag(Rq))  # make the factorisation unique
    if np.linalg.det(Q) < 0:  # reflection, not a rotation: flip one axis
        Q[:, 0] = -Q[:, 0]
    return make_pose(Q, rng.uniform(-10, 10, size=3))


def known_path(n_frames: int = 100) -> np.ndarray:
    """A camera driving a gentle right-hand curve with a small up-down bob.

    Returns (n_frames, 4, 4) `T_w_c` poses, with the first one the identity. The heading turns
    0.02 rad per frame and the camera moves along a circle of radius 20 m, so each step is
    about 0.4 m: similar to a car at KITTI frame rates.
    """
    radius, turn = 20.0, 0.02
    poses = []
    for k in range(n_frames):
        yaw = turn * k
        position = [radius * (1 - np.cos(yaw)), 0.1 * np.sin(0.3 * k), radius * np.sin(yaw)]
        poses.append(make_pose(rotation_y(yaw), position))
    return np.array(poses)


def relative_from_path(T_w_c: np.ndarray) -> list[np.ndarray]:
    """What a perfect VO front end would measure: `T_curr_prev = inv(T_w_curr) @ T_w_prev`."""
    return [invert_pose(T_w_c[k]) @ T_w_c[k - 1] for k in range(1, len(T_w_c))]


# ---------- make_pose ----------


def test_make_pose_places_rotation_and_translation() -> None:
    R = rotation_y(0.3)
    T = make_pose(R, [1.0, 2.0, 3.0])
    assert T.shape == (4, 4)
    assert T.dtype == np.float64
    np.testing.assert_array_equal(T[:3, :3], R)
    np.testing.assert_array_equal(T[:3, 3], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(T[3], [0.0, 0.0, 0.0, 1.0])


def test_make_pose_accepts_column_translation() -> None:
    T = make_pose(np.eye(3), np.array([[1.0], [2.0], [3.0]]))
    np.testing.assert_array_equal(T[:3, 3], [1.0, 2.0, 3.0])


@pytest.mark.parametrize(("R", "t"), [(np.eye(2), np.zeros(3)), (np.eye(3), np.zeros(4))])
def test_make_pose_rejects_bad_shapes(R: np.ndarray, t: np.ndarray) -> None:
    with pytest.raises(ValueError):
        make_pose(R, t)


# ---------- rotation_y ----------


@pytest.mark.parametrize("angle", [0.0, 0.1, -1.2, np.pi])
def test_rotation_y_is_a_rotation(angle: float) -> None:
    R = rotation_y(angle)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_rotation_y_positive_angle_turns_forward_axis_to_the_right() -> None:
    # 90 degrees about y (pointing down) takes forward (+z) to right (+x), seen from above.
    np.testing.assert_allclose(rotation_y(np.pi / 2) @ [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], atol=1e-12)


# ---------- invert_pose ----------


def test_invert_pose_gives_identity_both_ways() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        T = random_pose(rng)
        np.testing.assert_allclose(T @ invert_pose(T), np.eye(4), atol=1e-12)
        np.testing.assert_allclose(invert_pose(T) @ T, np.eye(4), atol=1e-12)


def test_invert_pose_matches_general_inverse() -> None:
    rng = np.random.default_rng(1)
    T = random_pose(rng)
    np.testing.assert_allclose(invert_pose(T), np.linalg.inv(T), atol=1e-12)


def test_invert_pose_maps_point_back() -> None:
    # Camera 2 m forward and turned right: a point 5 m ahead of it, in world coordinates.
    T_w_c = make_pose(rotation_y(np.pi / 2), [0.0, 0.0, 2.0])
    p_c = np.array([0.0, 0.0, 5.0, 1.0])
    p_w = T_w_c @ p_c
    np.testing.assert_allclose(p_w, [5.0, 0.0, 2.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(invert_pose(T_w_c) @ p_w, p_c, atol=1e-12)


# ---------- chain_poses ----------


def test_chain_poses_with_no_motion_is_identity() -> None:
    result = chain_poses([])
    assert result.shape == (1, 4, 4)
    np.testing.assert_array_equal(result[0], np.eye(4))


def test_chain_poses_recovers_known_path() -> None:
    """The M0 check: perfect relative motion must give back the exact path.

    This fails if the relative poses are chained without being inverted.
    """
    T_w_c = known_path(100)
    result = chain_poses(relative_from_path(T_w_c))
    assert result.shape == (100, 4, 4)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result[0], np.eye(4), atol=1e-12)
    np.testing.assert_allclose(result, T_w_c, atol=1e-9)


def test_chain_poses_single_step_forward() -> None:
    # The camera moves 1 m forward. A static point 5 m ahead is then 4 m ahead, so
    # T_curr_prev has translation -1 m in z. The camera's world position must be +1 m in z.
    T_curr_prev = make_pose(np.eye(3), [0.0, 0.0, -1.0])
    result = chain_poses([T_curr_prev])
    np.testing.assert_allclose(result[1][:3, 3], [0.0, 0.0, 1.0], atol=1e-12)


def test_chain_poses_drift_stays_small_with_noisy_motion() -> None:
    """Small noise in each step should give a small error in the path, not a wrong path.

    Noise per step: 0.002 rad of heading and 1 cm of position, which is a good VO front end.
    Over 200 seeds this gave a median end error of 0.7% of the path length (worst 2.5%);
    chaining without the inverse gives about 92%. The 5% bound sits well between them.
    """
    rng = np.random.default_rng(42)
    T_w_c = known_path(100)
    noisy = [
        make_pose(rotation_y(rng.normal(0, 0.002)), rng.normal(0, 0.01, size=3)) @ T
        for T in relative_from_path(T_w_c)
    ]
    result = chain_poses(noisy)
    end_error = np.linalg.norm(result[-1][:3, 3] - T_w_c[-1][:3, 3])
    path_length = np.sum(np.linalg.norm(np.diff(T_w_c[:, :3, 3], axis=0), axis=1))
    assert end_error < 0.05 * path_length


def test_chain_poses_does_not_change_its_input() -> None:
    relative = relative_from_path(known_path(5))
    copies = [T.copy() for T in relative]
    chain_poses(relative)
    for original, after in zip(copies, relative, strict=True):
        np.testing.assert_array_equal(original, after)


# ---------- chain_scaled_poses (M4) ----------


def unit_motion(T_w_c: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """What monocular VO measures on a known path: `T_curr_prev` with |t| = 1.

    Also returns the (N - 1,) true step lengths that were removed.
    """
    relative = relative_from_path(T_w_c)
    lengths = np.array([np.linalg.norm(T[:3, 3]) for T in relative])
    unit = [make_pose(T[:3, :3], T[:3, 3] / d) for T, d in zip(relative, lengths, strict=True)]
    return unit, lengths


def test_chain_scaled_poses_recovers_known_path() -> None:
    """The M4 check: unit directions plus the true step lengths give back the exact path."""
    T_w_c = known_path(100)
    unit, lengths = unit_motion(T_w_c)
    # Vary the speed, so that one common scale for the whole path cannot pass.
    lengths = lengths * np.linspace(0.5, 2.0, len(lengths))
    result = chain_scaled_poses(unit, lengths)
    assert result.shape == (100, 4, 4)
    np.testing.assert_allclose(result[0], np.eye(4), atol=1e-12)
    np.testing.assert_allclose(result[:, :3, :3], T_w_c[:, :3, :3], atol=1e-9)
    np.testing.assert_allclose(result[:, 3], np.tile([0, 0, 0, 1.0], (100, 1)), atol=1e-12)
    steps = np.diff(result[:, :3, 3], axis=0)
    np.testing.assert_allclose(np.linalg.norm(steps, axis=1), lengths, atol=1e-9)
    true_steps = np.diff(T_w_c[:, :3, 3], axis=0)
    true_directions = true_steps / np.linalg.norm(true_steps, axis=1, keepdims=True)
    np.testing.assert_allclose(steps / lengths[:, None], true_directions, atol=1e-9)


def test_chain_scaled_poses_holds_still_on_a_weak_frame() -> None:
    forward = make_pose(np.eye(3), [0.0, 0.0, -1.0])  # the camera moves 1 unit forward
    result = chain_scaled_poses([forward, np.eye(4), forward], [2.0, 5.0, 3.0])
    np.testing.assert_allclose(result[:, 2, 3], [0.0, 2.0, 2.0, 5.0], atol=1e-12)


def test_chain_scaled_poses_does_not_change_its_input() -> None:
    unit, lengths = unit_motion(known_path(5))
    copies = [T.copy() for T in unit]
    chain_scaled_poses(unit, lengths)
    for original, after in zip(copies, unit, strict=True):
        np.testing.assert_array_equal(original, after)


def test_chain_scaled_poses_rejects_different_lengths() -> None:
    unit, lengths = unit_motion(known_path(5))
    with pytest.raises(ValueError):
        chain_scaled_poses(unit, lengths[:-1])
