"""Keyframes and the 3D points (landmarks) they share."""

from dataclasses import dataclass, field

import numpy as np

from vo.features import Features
from vo.geometry import invert_pose, rotation_angle


@dataclass
class Keyframe:
    """A selected frame whose pose is refined by bundle adjustment.

    Attributes:
        frame: index in the sequence.
        T_w_c: (4, 4) pose, left camera to world.
        features: N features of the left image.
        disparity: (N,) pixels, NaN where the feature has no stereo match.
        landmark_ids: (N,) int, the landmark each feature observes, or -1.
        linked: False if tracking failed here, so it shares no landmarks with earlier keyframes.
    """

    frame: int
    T_w_c: np.ndarray
    features: Features
    disparity: np.ndarray
    landmark_ids: np.ndarray
    linked: bool


@dataclass
class Map:
    """All keyframes and landmarks. `points[i]` is landmark i, (3,) in the world frame, metres."""

    keyframes: list[Keyframe] = field(default_factory=list)
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))


def transform(T_a_b: np.ndarray, points_b: np.ndarray) -> np.ndarray:
    """Map (N, 3) points from frame b to frame a."""
    return points_b @ T_a_b[:3, :3].T + T_a_b[:3, 3]


def is_keyframe(
    T_kf_c: np.ndarray, n_inliers: int, min_translation_m: float, min_rotation: float, min_inl: int
) -> bool:
    """Decide whether the current frame should become a keyframe.

    Args:
        T_kf_c: (4, 4) current camera to last keyframe, metres.
        n_inliers: landmarks of the last keyframe still tracked.
        min_translation_m, min_rotation (radians): motion that triggers a keyframe.
        min_inl: fewer tracked landmarks than this triggers a keyframe.
    """
    return bool(
        np.linalg.norm(T_kf_c[:3, 3]) >= min_translation_m
        or rotation_angle(T_kf_c[:3, :3]) >= min_rotation
        or n_inliers < min_inl
    )


def add_keyframe(
    world: Map,
    frame: int,
    T_w_c: np.ndarray,
    features: Features,
    disparity: np.ndarray,
    points_c: np.ndarray,
    matches: np.ndarray,
    linked: bool,
) -> Keyframe:
    """Append a keyframe: matched features keep their landmark, other stereo features start one.

    Args:
        world: the map, changed in place.
        frame: index in the sequence.
        T_w_c: (4, 4) initial pose of the left camera.
        features: N features of the left image.
        disparity: (N,) pixels, NaN without a stereo match.
        points_c: (N, 3) stereo points in this camera's frame, NaN without a stereo match.
        matches: (M, 2) index pairs (feature in the last keyframe, feature here), inliers only.
        linked: False if tracking failed for this frame.
    """
    ids = np.full(len(features), -1)
    if len(matches):
        # Two old features may match the same new one; keep the first so a landmark is seen once.
        _, first = np.unique(matches[:, 1], return_index=True)
        matches = matches[first]
        ids[matches[:, 1]] = world.keyframes[-1].landmark_ids[matches[:, 0]]
    new = (ids < 0) & np.isfinite(disparity)
    ids[new] = len(world.points) + np.arange(new.sum())
    world.points = np.vstack([world.points, transform(T_w_c, points_c[new])])
    keyframe = Keyframe(frame, T_w_c, features, disparity, ids, linked)
    world.keyframes.append(keyframe)
    return keyframe


def landmarks_in_keyframe(world: Map, keyframe: Keyframe) -> np.ndarray:
    """(N, 3) landmark of each feature in the keyframe's camera frame; NaN if it has none."""
    points = np.full((len(keyframe.features), 3), np.nan)
    seen = keyframe.landmark_ids >= 0
    points[seen] = transform(invert_pose(keyframe.T_w_c), world.points[keyframe.landmark_ids[seen]])
    return points


@dataclass
class Window:
    """The bundle adjustment problem for the latest keyframes.

    Attributes:
        keyframes: K keyframes, oldest first.
        landmark_ids: (M,) indices into `Map.points`, each seen by at least two of them.
        cam_index, point_index: (N,) which keyframe and which landmark each observation joins.
        observed: (N, 3) pixels (u_left, v, u_right); u_right is NaN without a stereo match.
    """

    keyframes: list[Keyframe]
    landmark_ids: np.ndarray
    cam_index: np.ndarray
    point_index: np.ndarray
    observed: np.ndarray


def latest_window(world: Map, size: int) -> Window:
    """Collect the last `size` keyframes and the landmarks at least two of them share.

    The window never reaches back past a keyframe where tracking failed: with no shared
    landmarks across that gap, nothing would hold the two sides together.
    """
    keyframes: list[Keyframe] = []
    for keyframe in reversed(world.keyframes[-size:]):
        keyframes.insert(0, keyframe)
        if not keyframe.linked:
            break
    cams, ids, observed = [], [], []
    for c, kf in enumerate(keyframes):
        seen = np.flatnonzero(kf.landmark_ids >= 0)
        uv = kf.features.points[seen]
        cams.append(np.full(len(seen), c))
        ids.append(kf.landmark_ids[seen])
        observed.append(np.column_stack([uv, uv[:, 0] - kf.disparity[seen]]))
    cam_index, all_ids = np.concatenate(cams), np.concatenate(ids)
    unique, inverse, counts = np.unique(all_ids, return_inverse=True, return_counts=True)
    shared = counts >= 2
    keep = shared[inverse]
    new_index = np.cumsum(shared) - 1  # position of each kept landmark among the kept ones
    return Window(
        keyframes,
        unique[shared],
        cam_index[keep],
        new_index[inverse[keep]],
        np.concatenate(observed)[keep],
    )


def apply_refinement(world: Map, window: Window, T_w_c: np.ndarray, points_w: np.ndarray) -> None:
    """Write the result of bundle adjustment back into the map.

    Landmarks seen by only one keyframe of the window were not part of the problem, but they
    were measured relative to that keyframe. When it moves they must move with it; otherwise
    its landmarks no longer fit together and the next PnP is pulled two ways.

    Args:
        world: the map, changed in place.
        window: the window that was optimised.
        T_w_c: (K, 4, 4) refined poses of its keyframes.
        points_w: (M, 3) refined positions of `window.landmark_ids`.
    """
    refined = np.zeros(len(world.points), bool)
    refined[window.landmark_ids] = True
    for keyframe, T_new in zip(window.keyframes, T_w_c, strict=True):
        ids = keyframe.landmark_ids[keyframe.landmark_ids >= 0]
        single = ids[~refined[ids]]
        shift = T_new @ invert_pose(keyframe.T_w_c)  # old world position -> new one
        world.points[single] = transform(shift, world.points[single])
        keyframe.T_w_c = T_new
    world.points[window.landmark_ids] = points_w
