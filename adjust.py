"""Bundle adjustment for any number of photos.

bundle.py hands the whole problem to SciPy. With 11 cameras and 20,000 points
that means 60,000 unknowns, so this uses a shortcut: a point only affects the
photos that saw it, never another point. That lets us solve for the cameras
first (6 unknowns each), then work out each point on its own.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def many_errors(Rs, ts, X, K, photo, point, x):
    """How far each sighting misses, and the points as that camera sees them.

    Sighting i says: photo[i] saw 3D point point[i] at the pixel x[i].
    """
    seen = np.einsum("nij,nj->ni", Rs[photo], X[point]) + ts[photo]
    pixels = seen @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return pixels[:, :2] / pixels[:, 2:] - x, seen


def total_cost(errors, seen):
    """The soft_l1 total, as in bundle.py. Points behind a camera aren't allowed."""
    if not (seen[:, 2] > 0).all():
        return np.inf
    return np.sum(np.sqrt(1 + (errors**2).sum(axis=1)) - 1)


def adjust_all(Rs, ts, X, K, photo, point, x, fixed=0, most_steps=50):
    """Move all the cameras and points to shrink the misses.

    Camera `fixed` stays still. Returns the new Rs, ts and X.
    """
    M, N = len(Rs), len(X)
    errors, seen = many_errors(Rs, ts, X, K, photo, point, x)
    cost = total_cost(errors, seen)
    if not np.isfinite(cost):
        raise ValueError("every point must be in front of the cameras that saw it")

    caution = 1e-3  # small: take bold steps. Big: take short, safe ones.
    for _ in range(most_steps):
        # How each miss changes as its camera shifts, turns, or its point moves.
        fx, fy = K[0, 0], K[1, 1]
        a, b, z = seen.T
        shift = np.zeros((len(z), 2, 3))
        shift[:, 0, 0], shift[:, 0, 2] = fx / z, -fx * a / z**2
        shift[:, 1, 1], shift[:, 1, 2] = fy / z, -fy * b / z**2
        turned = seen - ts[photo]  # R @ X
        turn = np.cross(turned[:, None, :], shift)
        by_camera = np.concatenate([turn, shift], axis=2)
        by_point = shift @ Rs[photo]

        # Big misses count less, which is what soft_l1 means.
        weight = 1 / np.sqrt(1 + (errors**2).sum(axis=1))
        weighted_camera = by_camera * weight[:, None, None]
        weighted_point = by_point * weight[:, None, None]

        # Add up the equations for each camera (A), each point (B), and the
        # ones that link the two (C).
        A, B = np.zeros((M, 6, 6)), np.zeros((N, 3, 3))
        C = np.zeros((N, M, 6, 3))
        goal_camera, goal_point = np.zeros((M, 6)), np.zeros((N, 3))
        np.add.at(A, photo, weighted_camera.transpose(0, 2, 1) @ by_camera)
        np.add.at(B, point, weighted_point.transpose(0, 2, 1) @ by_point)
        np.add.at(C, (point, photo), weighted_camera.transpose(0, 2, 1) @ by_point)
        np.add.at(goal_camera, photo, -np.einsum("nki,nk->ni", weighted_camera, errors))
        np.add.at(goal_point, point, -np.einsum("nki,nk->ni", weighted_point, errors))
        C[:, fixed] = 0

        while True:
            more = 1 + caution
            A_now = A * np.where(np.eye(6), more, 1)
            B_inv = np.linalg.inv(B * np.where(np.eye(3), more, 1) + 1e-12 * np.eye(3))

            # Remove the points from the cameras' equations, then solve them.
            links = C.reshape(N, 6 * M, 3)
            shared = links @ B_inv
            S = -np.tensordot(shared, links, axes=([0, 2], [0, 2]))
            for m in range(M):
                S[6 * m:6 * m + 6, 6 * m:6 * m + 6] += np.eye(6) if m == fixed else A_now[m]
            goal = goal_camera.copy()
            goal[fixed] = 0
            goal = goal.ravel() - np.einsum("nij,nj->i", shared, goal_point)
            camera_step = np.linalg.solve(S, goal)

            # With the cameras known, each point has its own 3 equations.
            left = goal_point - np.einsum("nij,i->nj", links, camera_step)
            X_new = X + np.einsum("nij,nj->ni", B_inv, left)
            camera_step = camera_step.reshape(M, 6)
            Rs_new = Rotation.from_rotvec(camera_step[:, :3]).as_matrix() @ Rs
            ts_new = ts + camera_step[:, 3:]

            errors_new, seen_new = many_errors(Rs_new, ts_new, X_new, K, photo, point, x)
            cost_new = total_cost(errors_new, seen_new)
            if cost_new < cost:
                break
            caution *= 10
            if caution > 1e8:
                return Rs, ts, X  # no step helps any more

        done = cost - cost_new < 1e-6 * cost
        Rs, ts, X, errors, seen, cost = Rs_new, ts_new, X_new, errors_new, seen_new, cost_new
        caution = max(caution / 10, 1e-9)
        if done:
            break
    return Rs, ts, X
