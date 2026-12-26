"""Tests for the helpers of scripts/animate.py."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from animate import keyframe_groups, map_pixels  # noqa: E402


def test_each_frame_is_tracked_against_the_keyframe_before_it() -> None:
    # Frames 2 and 3 became keyframes: frame 3 was tracked against 2, frames 4 and 5 against 3.
    groups = keyframe_groups([False, True, True, False, False])
    assert groups == [(0, [1, 2]), (2, [3]), (3, [4, 5])]


def test_map_has_x_to_the_right_and_forward_up() -> None:
    positions = np.array([[0.0, 0, 0], [10, 0, 0], [0, 5, 10]])  # start, right, forward
    start, right, forward = map_pixels(positions, positions, 400, 300)
    assert right[0] > start[0] and right[1] == start[1]
    assert forward[1] < start[1] and forward[0] == start[0]
    assert right[0] - start[0] == start[1] - forward[1]  # same scale both ways
