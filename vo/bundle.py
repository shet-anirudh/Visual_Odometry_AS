"""Sliding-window bundle adjustment: refine camera poses and 3D points together."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial.transform import Rotation

from vo.dataset import StereoCalibration
from vo.geometry import invert_pose

MIN_DEPTH_M = 0.1  # keeps the projection finite if a step puts a point behind the camera


@dataclass
class BundleResult:
    """Refined window.

    Attributes:
        T_w_c: (K, 4, 4) refined camera-to-world poses; the first is unchanged.
        points_w: (M, 3) refined landmarks, world frame, metres.
        median_px_before, median_px_after: median left-image reprojection error, pixels.
        evaluations: residual evaluations used by the solver (not counting the Jacobian's).
    """

    T_w_c: np.ndarray
    points_w: np.ndarray
    median_px_before: float
    median_px_after: float
    evaluations: int


def stereo_residuals(
    R_c_w: np.ndarray,
    t_c_w: np.ndarray,
    points_w: np.ndarray,
    observed: np.ndarray,
    calib: StereoCalibration,
) -> np.ndarray:
    """Predicted minus measured pixels, one row per observation.

    A landmark is moved into the camera frame, p_c = R p_w + t, and projected into both images:
        u_left = fx X/Z + cx,   v = fy Y/Z + cy,   u_right = u_left - fx B / Z
    The baseline B is a known length, so u_right pins down Z in metres. Without it the window
    could shrink or grow with no change in the residuals, and scale would drift.

    Args:
        R_c_w: (N, 3, 3), t_c_w: (N, 3): world-to-camera transform of each observation's camera.
        points_w: (N, 3) landmark of each observation, world frame, metres.
        observed: (N, 3) measured (u_left, v, u_right), pixels; u_right may be NaN.
        calib: K and baseline.

    Returns:
        (N, 3) residuals in pixels; 0 where u_right was not measured.
    """
    K = calib.K
    p = np.einsum("nij,nj->ni", R_c_w, points_w) + t_c_w
    Z = np.maximum(p[:, 2], MIN_DEPTH_M)
    u_left = K[0, 0] * p[:, 0] / Z + K[0, 2]
    v = K[1, 1] * p[:, 1] / Z + K[1, 2]
    u_right = u_left - K[0, 0] * calib.baseline / Z
    residuals = np.column_stack([u_left, v, u_right]) - observed
    residuals[np.isnan(observed)] = 0.0
    return residuals


def jacobian_sparsity(
    cam_index: np.ndarray, point_index: np.ndarray, n_cams: int, n_points: int
) -> csr_matrix:
    """Which unknowns can affect which residuals.

    Each observation depends only on its own camera (6 numbers) and its own landmark (3), so
    nearly all of the Jacobian is zero. The first camera is fixed and has no columns.

    Returns:
        (3 N, 6 (n_cams - 1) + 3 n_points) sparse matrix with 1 where a residual depends on an
        unknown.
    """
    obs = np.arange(len(cam_index))
    free = cam_index > 0
    rows, cols = [], []
    for axis in range(3):  # u_left, v, u_right
        for j in range(6):
            rows.append(3 * obs[free] + axis)
            cols.append(6 * (cam_index[free] - 1) + j)
        for j in range(3):
            rows.append(3 * obs + axis)
            cols.append(6 * (n_cams - 1) + 3 * point_index + j)
    r, c = np.concatenate(rows), np.concatenate(cols)
    shape = (3 * len(obs), 6 * (n_cams - 1) + 3 * n_points)
    return coo_matrix((np.ones(len(r)), (r, c)), shape=shape).tocsr()


def bundle_adjust(
    T_w_c: np.ndarray,
    points_w: np.ndarray,
    cam_index: np.ndarray,
    point_index: np.ndarray,
    observed: np.ndarray,
    calib: StereoCalibration,
    huber_px: float = 1.0,
    rounds: int = 3,
    max_evaluations: int = 5,
) -> BundleResult:
    """Move poses and landmarks so that landmarks project where they were seen.

    Unknowns: for every camera but the first, a small rotation vector and a translation change
    applied to its world-to-camera pose; for every landmark, its position. The first camera is
    fixed: moving everything together would not change any residual, so without an anchor the
    answer would not be unique.

    The Huber loss counts errors above `huber_px` linearly instead of squared, so a wrong match
    cannot dominate. It is applied as weights: an observation with error e > huber_px gets
    weight huber_px / e, a weighted least-squares problem is solved, and the weights are
    recomputed, for a few rounds. (SciPy's own loss="huber" stalls here: it gives errors beyond
    the threshold almost no slope, and at the start most errors are beyond it.)

    Args:
        T_w_c: (K, 4, 4) initial camera-to-world poses. Not modified.
        points_w: (M, 3) initial landmarks, world frame, metres. Not modified.
        cam_index, point_index: (N,) camera and landmark of each observation.
        observed: (N, 3) measured (u_left, v, u_right), pixels; u_right may be NaN.
        calib: K and baseline.
        huber_px: error in pixels where the loss becomes linear.
        rounds: how many times the Huber weights are recomputed.
        max_evaluations: limit on solver steps in each round.

    Returns:
        BundleResult with refined copies.
    """
    n_cams, n_points = len(T_w_c), len(points_w)
    n_pose = 6 * (n_cams - 1)
    T_c_w = np.array([invert_pose(T) for T in T_w_c])

    def unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        delta = np.vstack([np.zeros(6), x[:n_pose].reshape(-1, 6)])  # first camera: no change
        dR = Rotation.from_rotvec(delta[:, :3]).as_matrix()
        # Rotating about the camera centre keeps the rotation and position unknowns separate.
        R = dR @ T_c_w[:, :3, :3]
        t = (dR @ T_c_w[:, :3, 3:])[..., 0] + delta[:, 3:]
        return R, t, points_w + x[n_pose:].reshape(-1, 3)

    def residuals(x: np.ndarray) -> np.ndarray:
        R, t, points = unpack(x)
        return stereo_residuals(
            R[cam_index], t[cam_index], points[point_index], observed, calib
        ).ravel()

    def median_px(x: np.ndarray) -> float:
        return float(np.median(np.linalg.norm(residuals(x).reshape(-1, 3)[:, :2], axis=1)))

    def huber_weights(x: np.ndarray) -> np.ndarray:
        """(3 N,) square roots of the weights, the same for the 3 residuals of an observation."""
        error = np.linalg.norm(residuals(x).reshape(-1, 3), axis=1)
        return np.repeat(np.sqrt(huber_px / np.maximum(error, huber_px)), 3)

    start = np.zeros(n_pose + 3 * n_points)
    sparsity = jacobian_sparsity(cam_index, point_index, n_cams, n_points)
    x, evaluations = start, 0
    for _ in range(rounds):
        weights = huber_weights(x)
        solution = least_squares(
            lambda y, w=weights: w * residuals(y),
            x,
            jac_sparsity=sparsity,
            x_scale="jac",  # radians, near metres and far metres have very different effects
            ftol=1e-4,
            max_nfev=max_evaluations,
        )
        x = solution.x
        evaluations += solution.nfev
    R, t, points = unpack(x)
    refined = np.tile(np.eye(4), (n_cams, 1, 1))
    refined[:, :3, :3], refined[:, :3, 3] = R, t
    refined = np.array([invert_pose(T) for T in refined])
    refined[0] = T_w_c[0]
    return BundleResult(refined, points, median_px(start), median_px(x), evaluations)
