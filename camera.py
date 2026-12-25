"""The pinhole camera model: where does a 3D point land in a photo?"""

import numpy as np


def project(K, R, t, X):
    """Project N×3 world points X to N×2 pixel positions.

    The camera maps a world point to R @ x + t, and K turns that into pixels.
    Points must be in front of the camera (positive depth).
    """
    X_cam = X @ R.T + t                 # world -> camera coordinates
    x_hom = X_cam @ K.T                 # rows of (u * depth, v * depth, depth)
    return x_hom[:, :2] / x_hom[:, 2:]  # divide by depth: far things look small
