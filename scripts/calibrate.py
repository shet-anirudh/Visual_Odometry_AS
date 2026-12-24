"""Calibrate the phone camera from a video of a printed checkerboard (milestone M1).

    python scripts/calibrate.py --video data/phone/calibration.mp4
    python scripts/calibrate.py --video data/phone/calibration.mp4 --verbose   # every frame

Writes the camera model (K, distortion, error) to the YAML file named in the config, and one
before/after undistortion image for a visual check.
"""

import argparse
import datetime
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vo.calibration import board_points, calibrate_with_rejection, find_corners  # noqa: E402
from vo.dataset import iter_video_frames  # noqa: E402

log = logging.getLogger("calibrate")
TARGET_RMS_PX = 0.5  # M1 goal from CLAUDE.md


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/calibration.yaml"))
    parser.add_argument("--output", type=Path, help="override the output path in the config")
    parser.add_argument("--verbose", action="store_true", help="log every frame")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")

    config = yaml.safe_load(args.config.read_text())
    cv2.setRNGSeed(config["seed"])
    inner = tuple(config["board"]["inner_corners"])
    square = config["board"]["square_size_m"]
    max_edge = config["frames"]["max_edge_width_px"]
    output = args.output or Path(config["output"])

    # 1. Find the board in every step-th frame; keep only sharp, complete detections.
    found, image_size, example = [], None, None
    n_read = n_missing = n_blurry = 0
    for index, image in iter_video_frames(args.video, config["frames"]["step"]):
        n_read += 1
        size = (image.shape[1], image.shape[0])
        if image_size is None:
            image_size, example = size, image
        elif size != image_size:
            sys.exit(f"frame {index} is {size}, earlier frames are {image_size}")
        result = find_corners(image, inner)
        if result is None:
            n_missing += 1
            log.debug("frame %5d: board not found", index)
            continue
        corners, edge_width = result
        if edge_width > max_edge:
            n_blurry += 1
            log.debug("frame %5d: blurry, edge width %.2f px > %.1f", index, edge_width, max_edge)
            continue
        log.debug("frame %5d: ok, edge width %.2f px", index, edge_width)
        found.append((index, corners))
    if image_size is None:
        sys.exit(f"no frames could be read from {args.video}")
    log.info(
        "frames read %d | board not found %d | too blurry %d | usable %d",
        n_read,
        n_missing,
        n_blurry,
        len(found),
    )

    # 2. Take up to max_views, evenly spread over the video so the views differ.
    max_views = config["calibration"]["max_views"]
    if len(found) > max_views:
        picks = np.linspace(0, len(found) - 1, max_views).round().astype(int)
        found = [found[i] for i in picks]
    frame_ids = [index for index, _ in found]
    obj = [board_points(inner, square)] * len(found)
    img = [corners for _, corners in found]

    # 3. Calibrate, dropping views that fit far worse than the rest.
    try:
        calib, kept = calibrate_with_rejection(
            obj,
            img,
            image_size,
            outlier_factor=config["calibration"]["outlier_factor"],
            min_views=config["calibration"]["min_views"],
        )
    except ValueError as error:
        sys.exit(str(error))
    dropped = sorted(set(frame_ids) - {frame_ids[i] for i in kept})

    # 4. Report the real numbers.
    met = calib.rms < TARGET_RMS_PX
    print(f"\nvideo:        {args.video}  ({image_size[0]} x {image_size[1]})")
    print(f"views used:   {len(kept)}  (dropped as outliers: {dropped or 'none'})")
    print(
        f"RMS error:    {calib.rms:.3f} px   target < {TARGET_RMS_PX} px: "
        f"{'MET' if met else 'NOT MET'}"
    )
    errors = calib.view_errors
    print(f"view errors:  median {np.median(errors):.3f}, worst {errors.max():.3f} px")
    fx, fy, cx, cy = calib.K[0, 0], calib.K[1, 1], calib.K[0, 2], calib.K[1, 2]
    print(f"K:            fx {fx:.1f}  fy {fy:.1f}  cx {cx:.1f}  cy {cy:.1f}")
    print(f"distortion:   k1 k2 p1 p2 k3 = {np.array2string(calib.dist, precision=4)}")

    # 5. Save the camera model.
    output.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "created": datetime.date.today().isoformat(),
        "video": args.video.name,
        "image_width": image_size[0],
        "image_height": image_size[1],
        "K": calib.K.round(4).tolist(),
        "dist_k1_k2_p1_p2_k3": calib.dist.round(6).tolist(),
        "rms_reprojection_error_px": round(calib.rms, 4),
        "views_used": len(kept),
        "frames_used": [frame_ids[i] for i in kept],
        "frames_dropped_as_outliers": dropped,
        "config": str(args.config),
    }
    output.write_text(yaml.safe_dump(record, sort_keys=False))
    print(f"saved:        {output}")

    # 6. One before/after picture: straight edges in the scene should look straight after.
    example_path = Path(config["example_image"])
    example_path.parent.mkdir(parents=True, exist_ok=True)
    undistorted = cv2.undistort(example, calib.K, calib.dist)
    cv2.imwrite(str(example_path), np.hstack([example, undistorted]))
    print(f"example:      {example_path}  (left: original, right: undistorted)")


if __name__ == "__main__":
    main()
