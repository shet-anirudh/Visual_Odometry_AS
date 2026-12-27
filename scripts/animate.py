"""Animate saved results: a GIF of the path, and a video with the camera view.

    python scripts/animate.py gif --sequence 00     # results/final/00.gif, paths only
    python scripts/animate.py video --sequence 07   # results/07_demo.mp4

Both show a trajectory saved by scripts/run.py with configs/stereo_ba.yaml; nothing is estimated
again. If there is also a run with configs/stereo_slam.yaml, the GIF ends by moving the path to
its position after loop closure (the in-between shapes are only an animation). The tracked points
were not saved, so the video repeats the tracking step for display: each frame is matched to the
keyframe the real run used, with stereo depth from before bundle adjustment. The video contains
KITTI images: credit KITTI, and never commit it.
"""

import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vo.dataset import (  # noqa: E402
    load_ground_truth_poses,
    load_kitti_sequence,
    load_poses,
    read_gray,
)
from vo.features import detect, match  # noqa: E402
from vo.metrics import absolute_errors, step_lengths  # noqa: E402
from vo.motion import pnp_pose  # noqa: E402
from vo.stereo import match_stereo, points_from_disparity  # noqa: E402

WIDTH, PANEL_HEIGHT, MAP_WIDTH = 1280, 560, 800  # video layout, pixels
WHITE, GREY, BLACK = (255, 255, 255), (150, 150, 150), (30, 30, 30)  # colours are BGR
BLUE, GREEN, RED = (200, 110, 20), (80, 200, 60), (60, 60, 230)


def load_paths(sequence: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimated and true (N, 3) positions, distance driven (N,), position error (N,), metres."""
    estimate = load_poses(Path("results") / f"{sequence}_ba.txt")
    truth = load_ground_truth_poses(sequence)
    driven = np.concatenate([[0.0], np.cumsum(step_lengths(truth))])
    est, true = estimate[:, :3, 3], truth[:, :3, 3]
    return est, true, driven, np.linalg.norm(est - true, axis=1)


# ---------- GIF ----------


def make_gif(sequence: str, out: Path, n_images: int, fps: int) -> None:
    """The estimated path drawing itself beside the true one, seen from above."""
    est, true, driven, error = load_paths(sequence)
    truth_poses = load_ground_truth_poses(sequence)
    fig, ax = plt.subplots(figsize=(6, 6), dpi=80)
    both = np.vstack([est, true])[:, [0, 2]]
    margin = 0.05 * np.ptp(both, axis=0).max()
    ax.set_xlim(both[:, 0].min() - margin, both[:, 0].max() + margin)
    ax.set_ylim(both[:, 1].min() - margin, both[:, 1].max() + 4 * margin)  # room for the legend
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x (m, right)")
    ax.set_ylabel("z (m, forward)")
    (true_line,) = ax.plot([], [], "k", lw=1.5, label="ground truth")
    (est_line,) = ax.plot([], [], color="tab:blue", lw=1.5, label="stereo VO + BA")
    (dot,) = ax.plot([], [], "o", color="tab:blue", ms=7)
    ax.legend(loc="upper left")
    title = ax.set_title(" ")

    corrected = Path("results") / f"{sequence}_slam.txt"
    after = load_poses(corrected)[:, :3, 3] if corrected.exists() else est
    rms = 0.0
    if corrected.exists():
        rms = np.sqrt(np.mean(absolute_errors(load_poses(corrected), truth_poses) ** 2))

    def draw(k: float):
        if k > len(est) - 1:  # past the end: loop closure, share runs from 0 to 1
            share = min(k - (len(est) - 1), 1.0)
            path = (1 - share) * est + share * after
            est_line.set_data(path[:, 0], path[:, 2])
            est_line.set_label("stereo SLAM")
            dot.set_data([path[-1, 0]], [path[-1, 2]])
            title.set_text(f"KITTI {sequence}: loops closed, RMS position error {rms:.1f} m")
            ax.legend(loc="upper left")
            return
        k = int(k)
        true_line.set_data(true[: k + 1, 0], true[: k + 1, 2])
        est_line.set_data(est[: k + 1, 0], est[: k + 1, 2])
        dot.set_data([est[k, 0]], [est[k, 2]])
        title.set_text(
            f"KITTI {sequence}: {driven[k]:.0f} m driven, position error {error[k]:.1f} m"
        )

    frames = np.linspace(0, len(est) - 1, n_images).astype(int).tolist()
    frames += [frames[-1]] * fps  # hold the finished path for a second
    if corrected.exists():
        frames += (frames[-1] + np.linspace(0.05, 1, 15)).tolist()
        frames += [frames[-1]] * (3 * fps)
    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, draw, frames=frames).save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"saved: {out} ({out.stat().st_size / 1e6:.1f} MB)")


# ---------- video ----------


def keyframe_groups(is_keyframe: list[bool]) -> list[tuple[int, list[int]]]:
    """Group frames by the keyframe they were tracked against.

    Args:
        is_keyframe: for frames 1, 2, ..., whether the run made it a keyframe. Frame 0 always is.

    Returns:
        (keyframe, frames tracked against it). A new keyframe was itself tracked against the
        previous one, so it ends that group.
    """
    groups, current, frames = [], 0, []
    for k, flag in enumerate(is_keyframe, start=1):
        frames.append(k)
        if flag:
            groups.append((current, frames))
            current, frames = k, []
    if frames:
        groups.append((current, frames))
    return groups


def track_group(job: tuple) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Track one keyframe's points: (frame, pixels in keyframe, pixels now, kept) per frame."""
    seq, config, keyframe, frames = job
    cv2.setNumThreads(1)  # the work is already spread over processes
    cv2.setRNGSeed(config["seed"])
    feat, ste, pnp, weak = (config[k] for k in ("features", "stereo", "pnp", "weak_frame"))
    n, grid, ratio = feat["n_features"], tuple(feat["grid"]), feat["ratio"]
    left = detect(read_gray(seq.left[keyframe]), n, grid)
    right = detect(read_gray(seq.right[keyframe]), n, grid)
    disparity = match_stereo(left, right, ratio, ste["max_row_diff_px"], ste["min_disparity_px"])
    points = points_from_disparity(left.points, disparity, seq.calib)  # keyframe camera frame
    result = []
    for k in frames:
        curr = detect(read_gray(seq.left[k]), n, grid)
        pairs = match(left.descriptors, curr.descriptors, ratio)
        pairs = pairs[np.isfinite(disparity[pairs[:, 0]])]
        before, now = left.points[pairs[:, 0]], curr.points[pairs[:, 1]]
        est = pnp_pose(
            points[pairs[:, 0]],
            before,
            now,
            seq.calib.K,
            threshold_px=pnp["ransac_threshold_px"],
            confidence=pnp["confidence"],
            max_iterations=pnp["max_iterations"],
            min_inliers=weak["min_inliers"],
            min_flow_px=weak["min_median_flow_px"],
        )
        # At a standstill PnP is skipped and every point agrees: nothing has moved.
        kept = np.ones(len(now), bool) if est.standstill else est.inliers
        result.append((k, before, now, kept))
    return result


def map_pixels(positions: np.ndarray, everything: np.ndarray, width: int, height: int):
    """World positions -> pixels of a map seen from above: x to the right, z up the image.

    Args:
        positions: (N, 3) positions to draw, metres.
        everything: (M, 3) positions that must all fit.
        width, height: map size, pixels.

    Returns:
        (N, 2) float pixels (u, v), with the same scale in both directions.
    """
    low, high = everything[:, [0, 2]].min(axis=0), everything[:, [0, 2]].max(axis=0)
    scale = min((width - 60) / (high[0] - low[0]), (height - 60) / (high[1] - low[1]))
    offset = positions[:, [0, 2]] - (low + high) / 2
    return np.column_stack([width / 2 + scale * offset[:, 0], height / 2 - scale * offset[:, 1]])


def text(image: np.ndarray, words: str, at: tuple[int, int], size: float, colour, bold: int = 1):
    cv2.putText(image, words, at, cv2.FONT_HERSHEY_SIMPLEX, size, colour, bold, cv2.LINE_AA)


def draw_camera(image: np.ndarray, before: np.ndarray, now: np.ndarray, kept: np.ndarray):
    """Camera image, scaled to the video width, with a trail from each point's keyframe pixel."""
    scale = WIDTH / image.shape[1]
    view = cv2.resize(image, (WIDTH, 2 * round(image.shape[0] * scale / 2)))
    view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
    for flag, colour in ((True, GREEN), (False, RED)):
        for a, b in zip(before[kept == flag] * scale, now[kept == flag] * scale, strict=True):
            start, end = (
                tuple(a.round().astype(int).tolist()),
                tuple(b.round().astype(int).tolist()),
            )
            cv2.line(view, start, end, colour, 1, cv2.LINE_AA)
            cv2.circle(view, end, 3, colour, -1, cv2.LINE_AA)
    return view


def make_video(sequence: str, config: dict, out: Path, fps: int) -> None:
    """Camera view with tracked points above, map and numbers below."""
    est, true, driven, error = load_paths(sequence)
    seq = load_kitti_sequence(sequence)
    with (Path("results") / f"{sequence}_ba_frames.csv").open() as f:
        flags = [row["keyframe"] == "True" for row in csv.DictReader(f)]
    jobs = [(seq, config, keyframe, frames) for keyframe, frames in keyframe_groups(flags)]

    everything = np.vstack([est, true])
    est_px, true_px = (
        (map_pixels(p, everything, MAP_WIDTH, PANEL_HEIGHT) * 16).round().astype(np.int32)
        for p in (est, true)
    )  # 1/16 pixel units, for smooth lines
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder, Pool() as pool:
        raw, writer = Path(folder) / "raw.mp4", None
        for group in pool.imap(track_group, jobs):
            for k, before, now, kept in group:
                view = draw_camera(read_gray(seq.left[k]), before, now, kept)
                panel = np.full((PANEL_HEIGHT, WIDTH, 3), 255, np.uint8)
                for pixels, colour in ((true_px, BLACK), (est_px, BLUE)):
                    cv2.polylines(panel, [pixels[: k + 1]], False, colour, 2, cv2.LINE_AA, 4)
                cv2.circle(panel, tuple((est_px[k] // 16).tolist()), 7, BLUE, -1, cv2.LINE_AA)
                x = MAP_WIDTH + 20
                text(panel, "Stereo visual odometry", (x, 60), 0.95, BLACK, 2)
                text(panel, f"KITTI {sequence}, frame {k} of {len(est) - 1}", (x, 95), 0.6, GREY)
                text(panel, "ground truth", (x, 150), 0.7, BLACK, 2)
                text(panel, "estimate (no ground truth used)", (x, 180), 0.7, BLUE, 2)
                text(panel, f"driven          {driven[k]:.0f} m", (x, 250), 0.8, BLACK)
                text(panel, f"position error  {error[k]:.1f} m", (x, 290), 0.8, BLACK)
                text(panel, f"{kept.sum()} points kept", (x, 360), 0.7, GREEN, 2)
                text(panel, f"{(~kept).sum()} points rejected", (x, 390), 0.7, RED, 2)
                text(panel, "Images: KITTI Vision Benchmark Suite,", (x, 510), 0.5, GREY)
                text(panel, f"CC BY-NC-SA 3.0. Shown at {fps / 10:g}x speed.", (x, 532), 0.5, GREY)
                frame = np.vstack([view, panel])
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                    if not writer.isOpened():
                        sys.exit("OpenCV cannot write MP4 video here")
                writer.write(frame)
        writer.release()
        if shutil.which("ffmpeg"):
            # H.264 plays in browsers and on LinkedIn; OpenCV's own MPEG-4 often does not.
            command = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264"]
            command += ["-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
            subprocess.run(command, check=True)
        else:
            shutil.copyfile(raw, out)
            print("ffmpeg not found: saved as MPEG-4, which some browsers cannot play")
    print(f"saved: {out} ({out.stat().st_size / 1e6:.1f} MB, {(len(est) - 1) / fps:.0f} s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=("gif", "video"))
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--out", type=Path, help="default: see the top of this file")
    args = parser.parse_args()
    if args.kind == "gif":
        out = args.out or Path("results/final") / f"{args.sequence}.gif"
        make_gif(args.sequence, out, n_images=120, fps=12)
    else:
        config = yaml.safe_load((Path("results") / f"{args.sequence}_ba.yaml").read_text())
        out = args.out or Path("results") / f"{args.sequence}_demo.mp4"
        make_video(args.sequence, config, out, fps=20)


if __name__ == "__main__":
    main()
