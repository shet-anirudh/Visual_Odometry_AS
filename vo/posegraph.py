"""Pose graph optimisation: spread the error around a loop over all the poses in it."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from vo.geometry import invert_pose


@dataclass
class Links:
    """Measured motions between pairs of poses.

    Attributes:
        i, j: (M,) int, the two poses each link joins.
        T_i_j: (M, 4, 4) measured pose of j in the frame of i.
        sigma_m, sigma_rad: (M,) expected error of the translation and of the rotation.
    """

    i: np.ndarray
    j: np.ndarray
    T_i_j: np.ndarray
    sigma_m: np.ndarray
    sigma_rad: np.ndarray


def link_errors(T_w: np.ndarray, links: Links) -> np.ndarray:
    """How far each link is from the current poses, in standard deviations.

    The poses predict T_i_j = inv(T_w_i) @ T_w_j. What is left after removing the measurement,
    inv(measured) @ predicted, is the identity when they agree.

    Args:
        T_w: (N, 4, 4) poses `T_w_k`.
        links: M measured motions.

    Returns:
        (M, 6) translation error / sigma_m, then rotation vector / sigma_rad.
    """
    left = np.array([invert_pose(T) for T in links.T_i_j])
    Ti, Tj = T_w[links.i], T_w[links.j]
    Ri_T = Ti[:, :3, :3].transpose(0, 2, 1)
    R = Ri_T @ Tj[:, :3, :3]
    t = np.einsum("nij,nj->ni", Ri_T, Tj[:, :3, 3] - Ti[:, :3, 3])
    dt = np.einsum("nij,nj->ni", left[:, :3, :3], t) + left[:, :3, 3]
    dR = Rotation.from_matrix(left[:, :3, :3] @ R).as_rotvec()
    return np.hstack([dt / links.sigma_m[:, None], dR / links.sigma_rad[:, None]])


def move(T_w: np.ndarray, step: np.ndarray) -> np.ndarray:
    """Apply (N, 6) small steps (translation, rotation vector), each in its pose's own frame."""
    result = T_w.copy()
    result[:, :3, 3] += np.einsum("nij,nj->ni", T_w[:, :3, :3], step[:, :3])
    result[:, :3, :3] = T_w[:, :3, :3] @ Rotation.from_rotvec(step[:, 3:]).as_matrix()
    return result


def optimise_pose_graph(T_w: np.ndarray, links: Links, iterations: int = 30) -> np.ndarray:
    """Find the poses that agree best with all links (weighted least squares).

    Gauss-Newton: linearise the errors, solve for a step, repeat until the step is tiny. An
    error depends only on the two poses it joins, so the equations are very sparse and are
    solved directly, even for thousands of poses. The first pose is fixed, because moving
    everything together changes no error.

    Args:
        T_w: (N, 4, 4) starting poses `T_w_k`. Not modified.
        links: measured motions; every pose must be reachable from pose 0 through them.
        iterations: limit on Gauss-Newton steps.

    Returns:
        (N, 4, 4) optimised poses; the first is unchanged.
    """
    T_w = np.array(T_w, dtype=np.float64)
    n, m, h = len(T_w), len(links.i), 1e-6
    rows = np.repeat(np.arange(6 * m), 6)  # each error row has 6 columns per pose
    first = np.arange(6)
    for _ in range(iterations):
        error = link_errors(T_w, links)
        J = np.zeros((2, m, 6, 6))  # derivative by pose i, then by pose j
        for axis in range(6):
            step = np.zeros((n, 6))
            step[:, axis] = h
            moved = move(T_w, step)
            for side in range(2):
                # Stack old and moved poses, so only one end of each link moves.
                both = np.concatenate([T_w, moved])
                i = links.i + (n if side == 0 else 0)
                j = links.j + (n if side == 1 else 0)
                changed = Links(i, j, links.T_i_j, links.sigma_m, links.sigma_rad)
                J[side, :, :, axis] = (link_errors(both, changed) - error) / h
        columns = [np.repeat(6 * end[:, None] + first, 6, axis=0) for end in (links.i, links.j)]
        jacobian = coo_matrix(
            (
                np.concatenate([J[0].ravel(), J[1].ravel()]),
                (np.concatenate([rows, rows]), np.concatenate([c.ravel() for c in columns])),
            ),
            shape=(6 * m, 6 * n),
        ).tocsc()[:, 6:]  # drop the fixed first pose
        step = spsolve((jacobian.T @ jacobian).tocsc(), -jacobian.T @ error.ravel())
        T_w = move(T_w, np.vstack([np.zeros(6), step.reshape(-1, 6)]))
        if np.abs(step).max() < 1e-6:
            break
    return T_w
