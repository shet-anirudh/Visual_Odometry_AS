"""Tests for the phone demo: undistortion, the size check, and a video with a known path."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from vo.dataset import PhoneCamera, iter_undistorted_frames, load_phone_camera
from vo.geometry import invert_pose, make_pose, rotation_angle, rotation_y
from vo.pipeline import run_unknown_scale

ROOT = Path(__file__).parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/phone.yaml").read_text())
SIZE = (540, 960)  # portrait
K = np.array([[710.0, 0.0, 270.0], [0.0, 710.0, 480.0], [0.0, 0.0, 1.0]])
CAMERA = PhoneCamera(K, np.zeros(5), SIZE)


def write_video(path: Path, images: list[np.ndarray]) -> Path:
    height, width = images[0].shape
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (width, height))
    assert writer.isOpened()
    for image in images:
        writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    writer.release()
    return path


def test_saved_calibration_loads() -> None:
    camera = load_phone_camera(ROOT / CONFIG["camera"])
    assert camera.K.shape == (3, 3) and camera.dist.shape == (5,)
    # The image centre and the lens centre are close; swapped width and height would show here.
    np.testing.assert_allclose(camera.K[:2, 2], np.array(camera.size) / 2, atol=100)


def test_undistortion_moves_a_dot_to_its_pinhole_position(tmp_path: Path) -> None:
    camera = PhoneCamera(K, np.array([0.2, -0.1, 0.0, 0.0, 0.0]), SIZE)
    point = np.array([[0.25, 0.45, 1.0]])
    distorted, _ = cv2.projectPoints(point, np.zeros(3), np.zeros(3), K, camera.dist)
    pinhole = (K @ point[0])[:2]
    assert np.linalg.norm(distorted.ravel() - pinhole) > 5  # the lens moves it visibly
    image = np.zeros(SIZE[::-1], np.uint8)
    cv2.circle(image, tuple(int(v) for v in distorted.ravel().round()), 6, 255, -1)
    frame = next(iter_undistorted_frames(write_video(tmp_path / "dot.avi", [image]), camera))
    v, u = np.nonzero(frame > 128)
    np.testing.assert_allclose([u.mean(), v.mean()], pinhole, atol=1.0)


def test_wrong_video_size_is_rejected(tmp_path: Path) -> None:
    landscape = write_video(tmp_path / "wide.avi", [np.zeros((540, 960), np.uint8)])
    with pytest.raises(ValueError, match="calibrated at"):
        next(iter_undistorted_frames(landscape, CAMERA))


def test_video_of_a_corner_gives_the_path_up_to_scale(tmp_path: Path) -> None:
    """Walk 0.25 m per frame towards two walls that meet in a corner, turning right.

    Two planes, because the essential matrix is ambiguous when all points lie on one plane.
    """
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (400, 400), dtype=np.uint8)
    texture = cv2.resize(noise, (2000, 2000), interpolation=cv2.INTER_CUBIC)
    step = make_pose(rotation_y(np.radians(1.0)), [0.0, 0.0, 0.25])
    poses, images = [np.eye(4)], []
    for _ in range(5):
        poses.append(poses[-1] @ step)
    s = 10 / 2000  # metres per texture pixel
    for T_w_c in poses:
        image = np.zeros(SIZE[::-1], np.uint8)
        for side in (-1, 1):  # walls from the corner (0, y, 9) out to (+-10, y, 4)
            wall = np.array([[side * s, 0, 0], [0, s, -5], [-0.5 * s, 0, 9], [0, 0, 1]])
            H = K @ invert_pose(T_w_c)[:3] @ wall
            image = np.maximum(image, cv2.warpPerspective(texture, H, SIZE))
        images.append(image)
    video = write_video(tmp_path / "walk.avi", images)
    result, rows = run_unknown_scale(iter_undistorted_frames(video, CAMERA), K, CONFIG)
    assert all(r["ok"] for r in rows)
    truth = np.array(poses)
    # Over 16 textures and wall angles the largest error was 0.10-0.61 degrees. A path chained
    # without the inverse would be 10 degrees off at the end.
    for est, true in zip(result, truth, strict=True):
        assert np.degrees(rotation_angle(est[:3, :3].T @ true[:3, :3])) < 1.0
    np.testing.assert_allclose(result[:, :3, 3], truth[:, :3, 3] / 0.25, atol=0.3)
