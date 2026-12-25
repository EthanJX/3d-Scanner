"""A made-up scene where we know every right answer.

Run `python scene.py` to plot what both cameras see.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from camera import project

WIDTH, HEIGHT = 640, 480
K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])

# Camera 1 is at the origin, looking straight ahead.
R1, t1 = np.eye(3), np.zeros(3)

# Camera 2 is 0.5 to the right, looking the same way.
R2 = np.eye(3)
C2 = np.array([0.5, 0.0, 0.0])
t2 = -R2 @ C2


def make_points(n=100, seed=0):
    """Return n random 3D points (n×3): x and y in [-1, 1], z in [4, 8]."""
    rng = np.random.default_rng(seed)  # same seed, same points every time
    return rng.uniform([-1, -1, 4], [1, 1, 8], size=(n, 3))


def plot_views(X, path):
    """Save what each camera sees, side by side. Darker points are nearer."""
    x1 = project(K, R1, t1, X)
    x2 = project(K, R2, t2, X)
    near_to_far = LinearSegmentedColormap.from_list("depth", ["#0d366b", "#86b6ef"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, layout="constrained")
    # Grey trails run from where camera 1 saw each point to where camera 2 does.
    axes[1].plot([x1[:, 0], x2[:, 0]], [x1[:, 1], x2[:, 1]], color="#c3c2b7", lw=1, zorder=1)
    titles = ["Camera 1", "Camera 2, 0.5 to the right (trails: shift from camera 1)"]
    for ax, x, title in zip(axes, [x1, x2], titles):
        dots = ax.scatter(x[:, 0], x[:, 1], c=X[:, 2], cmap=near_to_far, vmin=4, vmax=8,
                          s=45, edgecolors="white", zorder=2)
        # The y axis runs from HEIGHT up to 0 because y points down in a photo.
        ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal", xlabel="x (pixels)")
        ax.set_title(title, loc="left", fontsize=11)
    axes[0].set_ylabel("y (pixels)")
    fig.colorbar(dots, ax=axes, label="depth z", shrink=0.8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    output = Path(__file__).parent / "output"
    output.mkdir(exist_ok=True)
    plot_views(make_points(), output / "views.png")
    print(f"Saved {output / 'views.png'}")
