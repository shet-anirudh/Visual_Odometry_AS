"""Loop closure: recognise places seen before, verify them, and correct the keyframe poses."""

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from vo.dataset import StereoCalibration
from vo.features import match
from vo.geometry import invert_pose, rotation_angle
from vo.mapping import Keyframe
from vo.motion import pnp_pose
from vo.posegraph import Links, link_errors, optimise_pose_graph
from vo.stereo import points_from_disparity

log = logging.getLogger(__name__)


@dataclass
class Loop:
    """A verified return to an earlier place.

    Attributes:
        old, new: keyframe indices, old < new.
        T_old_new: (4, 4) pose of the new camera in the old camera's frame, metres.
        inliers: matches that agree with it.
        score: visual similarity, 0 to 1.
        kept: False if the pose graph rejected it as inconsistent with the rest.
    """

    old: int
    new: int
    T_old_new: np.ndarray
    inliers: int
    score: float
    kept: bool = True


# ---------- recognise ----------


def similarity(descriptors: list[np.ndarray], n_words: int, seed: int) -> np.ndarray:
    """How alike the images look, from bags of visual words.

    A visual word is a typical corner. Here the words are corners sampled at random from the
    images themselves. Each image becomes a histogram of its corners' nearest words. Words
    found in most images say little about the place, so they count less (tf-idf weights).

    Args:
        descriptors: K arrays (N_k, 32) uint8, the ORB descriptors of each keyframe.
        n_words: size of the vocabulary.
        seed: for the random sample.

    Returns:
        (K, K) cosine similarities: 1 means the same mix of words, 0 nothing in common.
    """
    everything = np.vstack(descriptors)
    rng = np.random.default_rng(seed)
    n_words = min(n_words, len(everything))
    words = everything[rng.choice(len(everything), n_words, replace=False)]
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    counts = np.zeros((len(descriptors), n_words))
    for k, desc in enumerate(descriptors):
        nearest = [m.trainIdx for m in matcher.match(desc, words)] if len(desc) else []
        np.add.at(counts[k], nearest, 1)
    idf = np.log(len(descriptors) / np.maximum((counts > 0).sum(axis=0), 1))
    bags = counts * idf
    bags /= np.maximum(np.linalg.norm(bags, axis=1, keepdims=True), 1e-12)
    return bags @ bags.T


def candidates(
    scores: np.ndarray, travelled: np.ndarray, new: int, min_travel_m: float, min_rel: float, n: int
) -> list[int]:
    """Older keyframes that may show the same place as keyframe `new`, most alike first.

    Args:
        scores: (K, K) similarities.
        travelled: (K,) estimated distance driven up to each keyframe, metres.
        new: keyframe index.
        min_travel_m: skip keyframes driven past more recently than this.
        min_rel: required similarity, relative to that between `new` and the keyframe before it.
            Some places look alike everywhere, so an absolute limit would not suit them all.
        n: largest number of candidates.
    """
    old = np.flatnonzero(travelled <= travelled[new] - min_travel_m)
    if new == 0 or len(old) == 0:
        return []
    old = old[scores[new, old] >= min_rel * scores[new, new - 1]]
    return old[np.argsort(-scores[new, old])][:n].tolist()


# ---------- verify ----------


def verify(
    a: Keyframe, b: Keyframe, calib: StereoCalibration, ratio: float, config: dict
) -> tuple[np.ndarray, int] | None:
    """Check with geometry that two keyframes see the same place.

    PnP is solved twice from separate stereo measurements: a's 3D points seen in b, and b's 3D
    points seen in a. A chance match will not give the same motion both ways.

    Returns:
        (4, 4) `T_a_b` in metres and the smaller inlier count, or None if the check fails.
    """
    pairs = match(a.features.descriptors, b.features.descriptors, ratio)
    motions, inliers = [], []
    for source, target, idx in ((a, b, pairs), (b, a, pairs[:, ::-1])):
        # 3D points in the SOURCE CAMERA frame, so PnP returns T_target_source.
        idx = idx[np.isfinite(source.disparity[idx[:, 0]])]
        pixels = source.features.points[idx[:, 0]]
        est = pnp_pose(
            points_from_disparity(pixels, source.disparity[idx[:, 0]], calib),
            pixels,
            target.features.points[idx[:, 1]],
            calib.K,
            threshold_px=config["ransac_threshold_px"],
            confidence=config["confidence"],
            max_iterations=config["max_iterations"],
            min_inliers=config["min_inliers"],
            min_flow_px=0.0,  # the same view again is a perfect loop, not a weak frame
        )
        if not est.ok:
            return None
        motions.append(est.T_curr_prev)
        inliers.append(est.n_inliers)
    T_b_a, T_a_b = motions
    disagreement = T_b_a @ T_a_b
    if (
        np.linalg.norm(disagreement[:3, 3]) > config["max_disagreement_m"]
        or np.degrees(rotation_angle(disagreement[:3, :3])) > config["max_disagreement_deg"]
    ):
        return None
    return T_a_b, min(inliers)


def find_loops(
    keyframes: list[Keyframe], calib: StereoCalibration, ratio: float, config: dict
) -> list[Loop]:
    """Look for an earlier view of the same place for every keyframe; keep the best verified one.

    Args:
        keyframes: K keyframes in order. Their poses are used only for distance driven.
        calib: K and baseline.
        ratio: ratio-test threshold for matching.
        config: parsed configs/stereo_slam.yaml.
    """
    cv2.setRNGSeed(config["seed"])
    rec = config["recognition"]
    scores = similarity([k.features.descriptors for k in keyframes], rec["n_words"], config["seed"])
    centres = np.array([k.T_w_c[:3, 3] for k in keyframes])
    steps = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    travelled = np.concatenate([[0.0], np.cumsum(steps)])
    loops = []
    for new in range(len(keyframes)):
        best = None
        for old in candidates(
            scores,
            travelled,
            new,
            rec["min_travel_m"],
            rec["min_relative_score"],
            rec["candidates"],
        ):
            found = verify(keyframes[old], keyframes[new], calib, ratio, config["verification"])
            if found and (best is None or found[1] > best.inliers):
                best = Loop(old, new, *found, float(scores[new, old]))
        if best:
            loops.append(best)
            log.info("loop: keyframe %d sees %d, %d inliers", new, best.old, best.inliers)
    return loops


# ---------- correct ----------


def correct_poses(T_w_c: np.ndarray, loops: list[Loop], config: dict) -> np.ndarray:
    """Pose graph over all keyframes: tracking links neighbours, loops link distant ones.

    After the first fit, a loop that is still far off contradicts the others and is probably
    false: the worst are dropped (`kept` is set to False) and the graph is fitted again.

    Args:
        T_w_c: (K, 4, 4) tracked keyframe poses. Not modified.
        loops: verified loops; `kept` is updated.
        config: the `pose_graph` section of configs/stereo_slam.yaml.

    Returns:
        (K, 4, 4) corrected poses; the first is unchanged. Equal to the input without loops.
    """
    before = np.array([invert_pose(a) @ b for a, b in zip(T_w_c[:-1], T_w_c[1:], strict=True)])
    chain = np.arange(len(T_w_c) - 1)
    while kept := [loop for loop in loops if loop.kept]:
        n, m = len(chain), len(kept)
        links = Links(
            i=np.concatenate([chain, [loop.old for loop in kept]]),
            j=np.concatenate([chain + 1, [loop.new for loop in kept]]),
            T_i_j=np.concatenate([before, [loop.T_old_new for loop in kept]]),
            sigma_m=np.repeat([config["tracking_sigma_m"], config["loop_sigma_m"]], [n, m]),
            sigma_rad=np.radians(
                np.repeat([config["tracking_sigma_deg"], config["loop_sigma_deg"]], [n, m])
            ),
        )
        corrected = optimise_pose_graph(T_w_c, links, config["iterations"])
        # Largest of the two errors, each as a number of standard deviations.
        error = link_errors(corrected, links)[n:].reshape(m, 2, 3)
        error = np.linalg.norm(error, axis=2).max(axis=1)
        limit = max(config["max_loop_error"], error.max() / 2)
        bad = np.flatnonzero(error > limit) if error.max() > config["max_loop_error"] else []
        if len(bad) == 0:
            return corrected
        for index in bad:
            kept[index].kept = False
            log.info(
                "loop %d-%d dropped: %.1f deviations off",
                kept[index].old,
                kept[index].new,
                error[index],
            )
    return np.array(T_w_c, dtype=np.float64)
