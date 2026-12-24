"""Synthetic tests for the KITTI loaders: small files with known contents, no dataset needed."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from vo.dataset import (
    load_ground_truth_poses,
    load_kitti_calibration,
    load_kitti_sequence,
    load_poses,
    read_gray,
    save_poses,
)
from vo.geometry import make_pose, rotation_y

FX, CX, CY, BASELINE = 707.0912, 601.8873, 183.1104, 0.537


def write_calib(path: Path, baseline: float = BASELINE) -> None:
    """A calib.txt laid out like KITTI's, with known values and a Tr line to ignore."""
    K = np.array([[FX, 0, CX], [0, FX, CY], [0, 0, 1]])
    P0 = np.hstack([K, np.zeros((3, 1))])
    P1 = P0.copy()
    P1[0, 3] = -FX * baseline
    lines = [f"P{i}: " + " ".join(f"{x:.12e}" for x in P.ravel()) for i, P in enumerate([P0, P1])]
    lines += ["P2: " + " ".join(["0"] * 12), "P3: " + " ".join(["0"] * 12)]
    lines.append("Tr: " + " ".join(["1"] * 12))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def make_sequence(root: Path, name: str = "07", n: int = 3, n_right: int | None = None) -> None:
    folder = root / "sequences" / name
    for camera, count in [("image_0", n), ("image_1", n if n_right is None else n_right)]:
        (folder / camera).mkdir(parents=True)
        for k in range(count):
            cv2.imwrite(str(folder / camera / f"{k:06d}.png"), np.full((4, 6), k, np.uint8))
    (folder / "times.txt").write_text("\n".join(f"{0.1 * k:.6e}" for k in range(n)) + "\n")
    write_calib(folder / "calib.txt")


# ---------- calibration ----------


def test_calibration_gives_K_and_baseline(tmp_path: Path) -> None:
    write_calib(tmp_path / "calib.txt")
    calib = load_kitti_calibration(tmp_path / "calib.txt")
    np.testing.assert_allclose(calib.K, [[FX, 0, CX], [0, FX, CY], [0, 0, 1]])
    assert calib.baseline == pytest.approx(BASELINE)
    assert calib.P0.shape == calib.P1.shape == (3, 4)


def test_calibration_rejects_missing_P1(tmp_path: Path) -> None:
    path = tmp_path / "calib.txt"
    path.write_text("P0: " + " ".join(["1"] * 12) + "\n")
    with pytest.raises(ValueError, match="P0 and P1"):
        load_kitti_calibration(path)


def test_calibration_rejects_wrong_sign_baseline(tmp_path: Path) -> None:
    # If the right camera were to the left, the sign convention has been misread.
    write_calib(tmp_path / "calib.txt", baseline=-0.5)
    with pytest.raises(ValueError, match="baseline"):
        load_kitti_calibration(tmp_path / "calib.txt")


# ---------- trajectories ----------


def test_poses_round_trip(tmp_path: Path) -> None:
    poses = np.array([make_pose(rotation_y(0.1 * k), [k, -0.5 * k, 2.0 * k]) for k in range(5)])
    save_poses(tmp_path / "out" / "traj.txt", poses)
    loaded = load_poses(tmp_path / "out" / "traj.txt")
    assert loaded.shape == (5, 4, 4)
    assert loaded.dtype == np.float64
    np.testing.assert_allclose(loaded, poses, atol=1e-8)


def test_poses_file_is_row_major_3x4(tmp_path: Path) -> None:
    # The 12 numbers are r11 r12 r13 tx r21 r22 r23 ty r31 r32 r33 tz.
    path = tmp_path / "one.txt"
    path.write_text("1 0 0 5  0 1 0 6  0 0 1 7\n")
    pose = load_poses(path)[0]
    np.testing.assert_array_equal(pose[:3, 3], [5, 6, 7])
    np.testing.assert_array_equal(pose[3], [0, 0, 0, 1])


def test_poses_rejects_wrong_width(tmp_path: Path) -> None:
    path = tmp_path / "bad.txt"
    path.write_text("1 2 3\n")
    with pytest.raises(ValueError, match="12 numbers"):
        load_poses(path)


def test_ground_truth_missing_sequence(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no ground truth"):
        load_ground_truth_poses("11", root=tmp_path)


# ---------- sequences ----------


def test_sequence_lists_matching_images(tmp_path: Path) -> None:
    make_sequence(tmp_path, n=3)
    seq = load_kitti_sequence("07", root=tmp_path)
    assert len(seq) == 3
    assert [p.name for p in seq.left] == ["000000.png", "000001.png", "000002.png"]
    assert [p.parent.name for p in seq.right] == ["image_1"] * 3
    np.testing.assert_allclose(seq.times, [0.0, 0.1, 0.2])
    assert seq.calib.baseline == pytest.approx(BASELINE)
    assert read_gray(seq.left[2]).shape == (4, 6)
    assert read_gray(seq.left[2])[0, 0] == 2


def test_sequence_rejects_count_mismatch(tmp_path: Path) -> None:
    make_sequence(tmp_path, n=3, n_right=2)
    with pytest.raises(ValueError, match="must match"):
        load_kitti_sequence("07", root=tmp_path)


def test_sequence_missing_images(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download"):
        load_kitti_sequence("05", root=tmp_path)


def test_read_gray_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_gray(tmp_path / "nope.png")
