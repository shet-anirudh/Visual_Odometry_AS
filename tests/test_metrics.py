"""Synthetic tests for the KITTI segment error and step lengths. No dataset needed."""

import numpy as np
import pytest

from vo.geometry import make_pose, rotation_y
from vo.metrics import absolute_errors, segment_errors, step_lengths


def straight_path(n: int = 301, step: float = 1.0, turn: float = 0.0) -> np.ndarray:
    """(n, 4, 4) `T_w_c`: `step` metres along z per frame, heading `turn` radians per frame."""
    return np.array([make_pose(rotation_y(turn * k), [0, 0, step * k]) for k in range(n)])


def test_step_lengths() -> None:
    np.testing.assert_allclose(step_lengths(straight_path(5, 0.7)), [0.7] * 4)


def test_perfect_estimate_has_zero_error() -> None:
    path = straight_path(turn=0.01)
    errors = segment_errors(path, path)
    assert set(errors[:, 1]) == {100, 200}  # a 300 m segment needs more than 300 m of path
    np.testing.assert_allclose(errors[:, 2:], 0, atol=1e-12)


def test_wrong_scale_gives_that_percentage() -> None:
    # 2% too long everywhere. A segment ends at the first frame PAST its length, so 101 m
    # of travel counts as a 100 m segment: 2.02%.
    errors = segment_errors(straight_path(step=1.02), straight_path(), lengths=(100,))
    np.testing.assert_allclose(errors[:, 2], 0.02 * 101 / 100, rtol=1e-9)
    np.testing.assert_allclose(errors[:, 3], 0, atol=1e-12)


def test_steady_heading_drift_gives_that_rate() -> None:
    errors = segment_errors(straight_path(turn=1e-4), straight_path(), lengths=(200,))
    np.testing.assert_allclose(errors[:, 3], 1e-4 * 201 / 200, rtol=1e-9)


def test_error_ignores_a_different_starting_pose() -> None:
    moved = make_pose(rotation_y(0.8), [5.0, 1.0, -3.0]) @ straight_path()
    np.testing.assert_allclose(segment_errors(moved, straight_path())[:, 2:], 0, atol=1e-10)


def test_short_path_has_no_segments() -> None:
    assert segment_errors(straight_path(50), straight_path(50)).shape == (0, 4)


def test_rejects_different_lengths() -> None:
    with pytest.raises(ValueError):
        segment_errors(straight_path(10), straight_path(11))


def test_absolute_error_ignores_placement_but_not_scale() -> None:
    path = straight_path(101)
    path[:, 0, 3] = np.sin(np.arange(101) / 10) * 5  # not a straight line, so the fit is unique
    moved = make_pose(rotation_y(0.8), [5.0, 1.0, -3.0]) @ path
    np.testing.assert_allclose(absolute_errors(moved, path), 0, atol=1e-9)
    longer = path.copy()
    longer[:, :3, 3] *= 1.1
    assert absolute_errors(longer, path).max() == pytest.approx(5.0, rel=0.02)  # 10% of 50 m


def test_absolute_error_does_not_mirror_the_path() -> None:
    path = straight_path(101)
    path[:, 0, 3] = np.sin(np.arange(101) / 10) * 5
    path[:, 1, 3] = np.cos(np.arange(101) / 7) * 5
    mirrored = path.copy()
    mirrored[:, 0, 3] *= -1
    assert absolute_errors(mirrored, path).max() > 1.0
