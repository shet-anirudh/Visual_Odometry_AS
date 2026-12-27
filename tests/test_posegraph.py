"""Synthetic tests for vo/posegraph.py: a square drive with known poses."""

import numpy as np

from vo.geometry import chain_poses, invert_pose, make_pose, rotation_angle, rotation_y
from vo.posegraph import Links, link_errors, optimise_pose_graph


def square_drive(side: int = 20) -> np.ndarray:
    """(4 side + 1, 4, 4) `T_w_k`: 1 m steps, a right turn at each corner, back at the start."""
    ahead = make_pose(np.eye(3), [0, 0, 1.0])
    corner = make_pose(rotation_y(np.pi / 2), [0, 0, 1.0])
    poses = [np.eye(4)]
    for k in range(4 * side):
        poses.append(poses[-1] @ (corner if k % side == side - 1 else ahead))
    return np.array(poses)


def drifting(truth: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The same drive as tracking would report it: a small error and a steady turn per step."""
    steps = []
    for a, b in zip(truth[:-1], truth[1:], strict=True):
        noise = make_pose(rotation_y(0.003 + rng.normal(0, 0.001)), rng.normal(0, 0.01, 3))
        steps.append(invert_pose(invert_pose(a) @ b @ noise))
    return chain_poses(steps)


def links_of(poses: np.ndarray, extra: list[tuple[int, int, np.ndarray]]) -> Links:
    chain = [
        (k, k + 1, invert_pose(poses[k]) @ poses[k + 1]) for k in range(len(poses) - 1)
    ] + extra
    i, j, T = zip(*chain, strict=True)
    n = len(chain)
    return Links(np.array(i), np.array(j), np.array(T), np.full(n, 0.02), np.full(n, 0.002))


def test_link_errors_are_zero_when_poses_agree() -> None:
    truth = square_drive()
    links = links_of(truth, [(0, 80, invert_pose(truth[0]) @ truth[80])])
    np.testing.assert_allclose(link_errors(truth, links), 0, atol=1e-8)


def test_link_error_is_measured_in_deviations() -> None:
    truth = square_drive()[:2]
    links = links_of(truth, [])
    moved = truth.copy()
    moved[1, 2, 3] += 0.04  # 4 cm with sigma 2 cm
    np.testing.assert_allclose(link_errors(moved, links)[0], [0, 0, 2, 0, 0, 0], atol=1e-8)


def test_loop_removes_most_of_the_drift() -> None:
    truth = square_drive()
    tracked = drifting(truth, np.random.default_rng(0))
    loop = (0, 80, invert_pose(truth[0]) @ truth[80])
    fixed = optimise_pose_graph(tracked, links_of(tracked, [loop]))

    def worst(poses: np.ndarray) -> float:
        return float(np.linalg.norm(poses[:, :3, 3] - truth[:, :3, 3], axis=1).max())

    assert worst(tracked) > 3.0
    assert worst(fixed) < worst(tracked) / 5
    np.testing.assert_array_equal(fixed[0], tracked[0])
    # The end meets the start again.
    assert np.linalg.norm(fixed[80, :3, 3] - truth[80, :3, 3]) < 0.1
    assert np.degrees(rotation_angle(fixed[80, :3, :3].T @ truth[80, :3, :3])) < 0.5


def test_without_loops_nothing_moves() -> None:
    tracked = drifting(square_drive(), np.random.default_rng(1))
    np.testing.assert_allclose(
        optimise_pose_graph(tracked, links_of(tracked, [])), tracked, atol=1e-9
    )
