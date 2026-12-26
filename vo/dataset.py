"""Loaders for image sources: phone video and the KITTI odometry dataset.

KITTI layout (see CLAUDE.md):
    data/kitti/sequences/XX/image_0/*.png   left grayscale, already rectified
    data/kitti/sequences/XX/image_1/*.png   right grayscale, already rectified
    data/kitti/sequences/XX/calib.txt       3x4 projection matrices P0..P3
    data/kitti/sequences/XX/times.txt       one timestamp per frame, seconds
    data/kitti/poses/XX.txt                 ground truth, sequences 00-10 only
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

KITTI_ROOT = Path("data/kitti")


def iter_video_frames(path: str | Path, step: int = 1) -> Iterator[tuple[int, np.ndarray]]:
    """Read every `step`-th frame of a video as a grayscale image.

    OpenCV applies the phone's rotation metadata, so frames come out the way the video plays.

    Args:
        path: video file.
        step: keep frames 0, step, 2*step, ...

    Yields:
        (frame_index, image): index in the full video, and an (H, W) uint8 grayscale image
        in pixel coordinates (u = column, v = row).
    """
    if step < 1:
        raise ValueError(f"step must be at least 1, got {step}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        index = 0
        while capture.grab():  # grab() skips decoding work for frames we do not keep
            if index % step == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    break
                yield index, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            index += 1
    finally:
        capture.release()


@dataclass
class PhoneCamera:
    """Calibrated phone camera, as saved by scripts/calibrate.py.

    Attributes:
        K: (3, 3) intrinsics, pixels.
        dist: (5,) OpenCV distortion k1, k2, p1, p2, k3.
        size: (width, height) in pixels of the video it was calibrated on.
    """

    K: np.ndarray
    dist: np.ndarray
    size: tuple[int, int]


def load_phone_camera(path: str | Path) -> PhoneCamera:
    """Read a calibration file such as configs/phone_camera.yaml."""
    data = yaml.safe_load(Path(path).read_text())
    return PhoneCamera(
        K=np.array(data["K"], dtype=np.float64),
        dist=np.array(data["dist_k1_k2_p1_p2_k3"], dtype=np.float64),
        size=(int(data["image_width"]), int(data["image_height"])),
    )


def iter_undistorted_frames(
    path: str | Path, camera: PhoneCamera, step: int = 1
) -> Iterator[np.ndarray]:
    """Read every `step`-th frame of a phone video and remove the lens distortion.

    The output images follow the plain pinhole model with the same K. Raises ValueError if the
    video is not the size the camera was calibrated at, because K would then be wrong.

    Yields:
        (H, W) uint8 grayscale images.
    """
    for _, image in iter_video_frames(path, step):
        size = (image.shape[1], image.shape[0])
        if size != camera.size:
            raise ValueError(
                f"{path} is {size[0]}x{size[1]} but the camera was calibrated at "
                f"{camera.size[0]}x{camera.size[1]}: use the same orientation and resolution"
            )
        yield cv2.undistort(image, camera.K, camera.dist)


# ---------- KITTI calibration ----------


@dataclass
class StereoCalibration:
    """Rectified stereo camera of one KITTI sequence.

    Attributes:
        K: (3, 3) intrinsics shared by the left and right grayscale cameras, pixels.
        baseline: distance between the left and right camera centres, metres (about 0.54).
        P0: (3, 4) projection matrix of the left camera (camera 0), the reference frame.
        P1: (3, 4) projection matrix of the right camera (camera 1), in the left camera frame.
    """

    K: np.ndarray
    baseline: float
    P0: np.ndarray
    P1: np.ndarray


def load_kitti_calibration(calib_path: str | Path) -> StereoCalibration:
    """Read `calib.txt` and return the grayscale stereo pair's intrinsics and baseline.

    The images are already rectified, so there is no distortion. P1 = K [I | t] with
    t = (-baseline, 0, 0), so `P1[0, 3] = -fx * baseline`.

    Args:
        calib_path: path to a sequence's calib.txt.

    Returns:
        K = P0[:, :3] and baseline = -P1[0, 3] / P1[0, 0], in metres.
    """
    matrices = {}
    for line in Path(calib_path).read_text().splitlines():
        if ":" not in line:
            continue
        name, values = line.split(":", 1)
        numbers = np.array(values.split(), dtype=np.float64)
        if numbers.size == 12:
            matrices[name.strip()] = numbers.reshape(3, 4)
    if "P0" not in matrices or "P1" not in matrices:
        raise ValueError(f"{calib_path}: needs P0 and P1 lines with 12 numbers each")
    P0, P1 = matrices["P0"], matrices["P1"]
    K = P0[:, :3].copy()
    baseline = -P1[0, 3] / P1[0, 0]
    if not np.allclose(P1[:, :3], K):
        raise ValueError(f"{calib_path}: left and right intrinsics differ; not rectified?")
    if baseline <= 0:
        raise ValueError(f"{calib_path}: baseline {baseline:.3f} m is not positive")
    return StereoCalibration(K=K, baseline=float(baseline), P0=P0, P1=P1)


# ---------- Trajectory files (KITTI pose format) ----------


def load_poses(path: str | Path) -> np.ndarray:
    """Read a trajectory in KITTI format: one row-major 3x4 `T_w_c` per line, 12 numbers.

    Use this for our own estimated trajectories. For ground truth use
    `load_ground_truth_poses`, so it is clear in the code where ground truth is read.

    Returns:
        (N, 4, 4) float64 poses `T_w_c`, camera k to world (the first camera frame).
    """
    rows = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if rows.shape[1] != 12:
        raise ValueError(f"{path}: expected 12 numbers per line, got {rows.shape[1]}")
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :] = rows.reshape(-1, 3, 4)
    return poses


def save_poses(path: str | Path, poses: np.ndarray) -> None:
    """Write (N, 4, 4) poses `T_w_c` in KITTI format, one row-major 3x4 per line."""
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"poses must have shape (N, 4, 4), got {poses.shape}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, poses[:, :3, :].reshape(-1, 12), fmt="%.9e")


def load_ground_truth_poses(sequence: str, root: str | Path = KITTI_ROOT) -> np.ndarray:
    """Ground-truth `T_w_c` of the left camera for a KITTI sequence 00-10.

    ONLY vo/metrics.py, plotting code and the labelled monocular mode may call this.
    Stereo code must never read ground truth (CLAUDE.md, "Scale").

    Returns:
        (N, 4, 4) float64 poses `T_w_c`; the first is the identity.
    """
    path = Path(root) / "poses" / f"{sequence}.txt"
    if not path.exists():
        raise FileNotFoundError(f"no ground truth for sequence {sequence}: {path}")
    return load_poses(path)


# ---------- KITTI sequences ----------


@dataclass
class KittiSequence:
    """File paths and calibration of one KITTI odometry sequence (no ground truth).

    Attributes:
        name: two-digit sequence id, e.g. "07".
        left: N paths to left images (image_0), in frame order.
        right: N paths to right images (image_1), in frame order.
        times: (N,) float64 timestamps in seconds.
        calib: stereo calibration.
    """

    name: str
    left: list[Path]
    right: list[Path]
    times: np.ndarray
    calib: StereoCalibration

    def __len__(self) -> int:
        return len(self.left)


def load_kitti_sequence(sequence: str, root: str | Path = KITTI_ROOT) -> KittiSequence:
    """Find a sequence's images, timestamps and calibration, and check they agree.

    Raises:
        FileNotFoundError: if the sequence or its images are missing.
        ValueError: if left, right and timestamp counts differ.
    """
    folder = Path(root) / "sequences" / sequence
    left = sorted((folder / "image_0").glob("*.png"))
    right = sorted((folder / "image_1").glob("*.png"))
    if not left:
        raise FileNotFoundError(
            f"no left images in {folder / 'image_0'}: download with scripts/download_kitti.py"
        )
    times = np.loadtxt(folder / "times.txt", dtype=np.float64, ndmin=1)
    if not len(left) == len(right) == len(times):
        raise ValueError(
            f"sequence {sequence}: {len(left)} left, {len(right)} right images and "
            f"{len(times)} timestamps; they must match"
        )
    if [p.name for p in left] != [p.name for p in right]:
        raise ValueError(f"sequence {sequence}: left and right image names differ")
    calib = load_kitti_calibration(folder / "calib.txt")
    return KittiSequence(sequence, left, right, times, calib)


def read_gray(path: str | Path) -> np.ndarray:
    """Read an image as (H, W) uint8 grayscale; raise instead of returning None."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return image
