"""End-to-end stereo test on rendered images of a textured wall. No dataset needed."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

import vo.pipeline
from vo.dataset import StereoCalibration
from vo.geometry import invert_pose, make_pose, rotation_y
from vo.pipeline import run_stereo, run_stereo_ba

W, H = 1241, 376
K = np.array([[707.0, 0.0, 620.0], [0.0, 707.0, 188.0], [0.0, 0.0, 1.0]])
B = 0.54
CALIB = StereoCalibration(
    K=K,
    baseline=B,
    P0=np.hstack([K, np.zeros((3, 1))]),
    P1=np.hstack([K, K @ [[-B], [0.0], [0.0]]]),
)
CONFIG = yaml.safe_load((Path(__file__).parents[1] / "configs/stereo.yaml").read_text())
BA_CONFIG = yaml.safe_load((Path(__file__).parents[1] / "configs/stereo_ba.yaml").read_text())
PIXELS_PER_M = 80.0


def render(texture: np.ndarray, T_w_c: np.ndarray) -> np.ndarray:
    """Image of a wall carrying `texture`, seen from camera pose `T_w_c`.

    The wall is slanted: its points are (x, y, 12 + 0.3 x) in the world frame. A plane maps to
    an image by a homography, so the rendering is exact up to interpolation.
    """
    height, width = texture.shape
    # Texture pixel (a, b, 1) -> world point (x, y, z, 1) on the wall.
    s = 1 / PIXELS_PER_M
    x0, y0 = -width * s / 2, -height * s / 2
    wall = np.array([[s, 0, x0], [0, s, y0], [0.3 * s, 0, 12 + 0.3 * x0], [0, 0, 1]])
    H_image_texture = K @ invert_pose(T_w_c)[:3] @ wall
    return cv2.warpPerspective(texture, H_image_texture, (W, H), flags=cv2.INTER_LINEAR)


@pytest.fixture(scope="module")
def rendered(tmp_path_factory: pytest.TempPathFactory) -> tuple[list[Path], list[Path], np.ndarray]:
    """Six stereo frames: 0.3 m forward and 0.5 degrees right per frame. True `T_w_c`."""
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (250, 500), dtype=np.uint8)
    texture = cv2.resize(noise, (3000, 1500), interpolation=cv2.INTER_CUBIC)
    folder = tmp_path_factory.mktemp("wall")
    step = make_pose(rotation_y(np.radians(0.5)), [0.0, 0.0, 0.3])
    poses, left, right = [np.eye(4)], [], []
    for _ in range(5):
        poses.append(poses[-1] @ step)
    for k, T_w_left in enumerate(poses):
        T_w_right = T_w_left @ make_pose(np.eye(3), [B, 0.0, 0.0])
        for name, T, paths in (("l", T_w_left, left), ("r", T_w_right, right)):
            paths.append(folder / f"{name}{k}.png")
            cv2.imwrite(str(paths[-1]), render(texture, T))
    return left, right, np.array(poses)


def test_run_stereo_recovers_metric_path(rendered) -> None:
    left, right, truth = rendered
    poses, rows = run_stereo(left, right, CALIB, CONFIG)
    assert all(r["ok"] for r in rows)
    np.testing.assert_allclose(poses[:, :3, 3], truth[:, :3, 3], atol=0.05)  # 1.5 m path
    np.testing.assert_allclose(poses[:, :3, :3], truth[:, :3, :3], atol=0.005)


def test_run_stereo_repeats_last_motion_on_a_blank_frame(rendered, tmp_path: Path) -> None:
    left, right, _ = rendered
    blank = tmp_path / "blank.png"
    cv2.imwrite(str(blank), np.zeros((H, W), np.uint8))
    poses, rows = run_stereo([*left[:3], blank], right[:4], CALIB, CONFIG)
    assert not rows[2]["ok"] and rows[2]["fallback"] == "repeat last motion"
    before = invert_pose(poses[1]) @ poses[2]
    np.testing.assert_allclose(invert_pose(poses[2]) @ poses[3], before, atol=1e-12)


def test_run_stereo_holds_pose_when_nothing_moves(rendered) -> None:
    left, right, _ = rendered
    poses, rows = run_stereo([left[0]] * 2, [right[0]] * 2, CALIB, CONFIG)
    assert rows[0]["fallback"] == "hold pose"
    np.testing.assert_array_equal(poses[1], np.eye(4))


def test_run_stereo_never_reads_ground_truth(rendered, monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("stereo must not read ground truth")

    monkeypatch.setattr("vo.dataset.load_ground_truth_poses", forbidden)
    monkeypatch.setattr("vo.metrics.load_ground_truth_poses", forbidden)
    left, right, _ = rendered
    run_stereo(left[:2], right[:2], CALIB, CONFIG)
    run_stereo_ba(left[:2], right[:2], CALIB, BA_CONFIG)
    assert not hasattr(vo.pipeline, "load_ground_truth_poses")


# ---------- keyframes and bundle adjustment (M6) ----------


def ba_config(**keyframe) -> dict:
    return {**BA_CONFIG, "keyframe": {**BA_CONFIG["keyframe"], **keyframe}}


def test_run_stereo_ba_recovers_metric_path(rendered) -> None:
    left, right, truth = rendered
    # Every 0.3 m step becomes a keyframe, so the window fills up and slides.
    poses, rows = run_stereo_ba(left, right, CALIB, ba_config(min_translation_m=0.2))
    assert all(r["ok"] and r["keyframe"] for r in rows)
    np.testing.assert_allclose(poses[:, :3, 3], truth[:, :3, 3], atol=0.05)
    np.testing.assert_allclose(poses[:, :3, :3], truth[:, :3, :3], atol=0.005)


def test_run_stereo_ba_between_keyframes(rendered) -> None:
    left, right, truth = rendered
    poses, rows = run_stereo_ba(left, right, CALIB, ba_config(min_translation_m=0.75))
    assert [r["frame"] for r in rows if r["keyframe"]] == [3]
    np.testing.assert_allclose(poses[:, :3, 3], truth[:, :3, 3], atol=0.05)


def test_run_stereo_ba_survives_a_blank_frame(rendered, tmp_path: Path) -> None:
    """The blank frame repeats the last motion, and tracking restarts after it."""
    left, right, truth = rendered
    blank = tmp_path / "blank.png"
    cv2.imwrite(str(blank), np.zeros((H, W), np.uint8))
    left, right = list(left), list(right)
    left[2] = right[2] = blank
    poses, rows = run_stereo_ba(left, right, CALIB, ba_config(min_translation_m=0.2))
    # Frame 3 has no landmarks from the blank keyframe either, so it also repeats.
    assert [r["fallback"] for r in rows[:4]] == ["", "repeat last motion", "repeat last motion", ""]
    np.testing.assert_allclose(poses[:, :3, 3], truth[:, :3, 3], atol=0.1)


def test_run_stereo_ba_stays_put_when_nothing_moves(rendered) -> None:
    left, right, _ = rendered
    poses, rows = run_stereo_ba([left[0]] * 3, [right[0]] * 3, CALIB, BA_CONFIG)
    assert not any(r["keyframe"] for r in rows)
    np.testing.assert_array_equal(poses, np.tile(np.eye(4), (3, 1, 1)))
