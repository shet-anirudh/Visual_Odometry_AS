"""ORB feature detection spread over an image grid, and descriptor matching with a ratio test."""

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Features:
    """Keypoints of one image.

    Attributes:
        points: (N, 2) float64 pixel positions (u, v) = (column, row).
        descriptors: (N, 32) uint8 ORB descriptors, 256 bits each, row i belongs to points[i].
    """

    points: np.ndarray
    descriptors: np.ndarray

    def __len__(self) -> int:
        return len(self.points)


def detect(image: np.ndarray, n_features: int = 2000, grid: tuple[int, int] = (4, 8)) -> Features:
    """Detect ORB keypoints spread evenly over the image.

    Plain ORB keeps the strongest corners anywhere, so busy areas (trees, parked cars) take
    most of the budget and the rest of the image gets none. Here the image is split into a
    grid of cells and each cell keeps at most its share of the strongest corners. Cells with
    little texture may keep fewer, so the total can be below n_features.

    Args:
        image: (H, W) uint8 grayscale image.
        n_features: total feature budget.
        grid: (rows, columns) of cells.

    Returns:
        Features with points in pixels (u, v).
    """
    rows, cols = grid
    per_cell = math.ceil(n_features / (rows * cols))
    orb = cv2.ORB_create(nfeatures=4 * n_features)  # over-detect, then thin out per cell
    keypoints = orb.detect(image, None)
    height, width = image.shape[:2]
    cells: dict[tuple[int, int], list] = {}
    for kp in keypoints:
        u, v = kp.pt
        cell = (min(int(v * rows / height), rows - 1), min(int(u * cols / width), cols - 1))
        cells.setdefault(cell, []).append(kp)
    kept = []
    for cell_keypoints in cells.values():
        cell_keypoints.sort(key=lambda kp: kp.response, reverse=True)
        kept.extend(cell_keypoints[:per_cell])
    kept, descriptors = orb.compute(image, kept)
    if descriptors is None or not kept:
        return Features(np.zeros((0, 2)), np.zeros((0, 32), np.uint8))
    points = np.array([kp.pt for kp in kept], dtype=np.float64)
    return Features(points, descriptors)


def match(
    desc_a: np.ndarray,
    desc_b: np.ndarray,
    ratio: float = 0.75,
    allowed: np.ndarray | None = None,
) -> np.ndarray:
    """Match descriptors by Hamming distance, keeping only clear winners (Lowe's ratio test).

    For each descriptor in a, find its two nearest descriptors in b. Keep the match only if
    the best is clearly closer than the second best: best < ratio * second. This removes
    ambiguous matches such as one window among a row of identical windows.

    Args:
        desc_a: (Na, 32) uint8 descriptors of the first image (e.g. previous frame).
        desc_b: (Nb, 32) uint8 descriptors of the second image (e.g. current frame).
        ratio: the ratio-test threshold.
        allowed: optional (Na, Nb) bool; only pairs marked True are considered. A descriptor
            with fewer than two allowed candidates gets no match: nothing to compare it with.

    Returns:
        (M, 2) int array of index pairs (i, j): desc_a[i] matches desc_b[j].
    """
    if len(desc_a) == 0 or len(desc_b) < 2:
        return np.zeros((0, 2), dtype=int)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = []
    mask = None if allowed is None else allowed.astype(np.uint8)
    for candidates in matcher.knnMatch(desc_a, desc_b, k=2, mask=mask):
        if len(candidates) == 2 and candidates[0].distance < ratio * candidates[1].distance:
            pairs.append((candidates[0].queryIdx, candidates[0].trainIdx))
    return np.array(pairs, dtype=int).reshape(-1, 2)
