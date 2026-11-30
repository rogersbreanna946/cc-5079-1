"""Headless effect renders for stroke assets.

VTK needs EGL/OSMesa to rasterize off-screen, which CI containers often lack.
These renders use matplotlib's Agg backend (no display server) to draw the
real pre/post geometry: a 3D surface view plus a displacement-magnitude plot.
The image is evidence of the actual vertex displacement, not a mockup.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d import art3d  # noqa: E402,F401


def _triangles(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    return vertices[faces]


def render_asset(path: str, base: np.ndarray, sculpted: np.ndarray,
                 faces: np.ndarray, moved_ids: list[int],
                 trajectory: np.ndarray, asset_id: str, purpose: str
                 ) -> None:
    displacement = np.linalg.norm(sculpted - base, axis=1)
    fig = plt.figure(figsize=(13, 5.2))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    collection = ax1.add_collection3d(
        art3d.Poly3DCollection(_triangles(sculpted, faces),
                               edgecolor="none", alpha=0.9))
    colors = plt.cm.turbo(displacement / (displacement.max() or 1.0))
    face_color = colors[faces].mean(axis=1)
    collection.set_facecolor(face_color)
    traj = np.atleast_2d(trajectory)
    ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], "w-", lw=1.4, alpha=0.9)
    ax1.scatter(traj[:, 0], traj[:, 1], traj[:, 2], c="white", s=8)
    ax1.set_title(f"{asset_id} ({purpose}): sculpted surface")
    _frame_axes(ax1, sculpted)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    coll2 = ax2.add_collection3d(
        art3d.Poly3DCollection(_triangles(base, faces),
                               edgecolor="none", alpha=0.55))
    coll2.set_facecolor((0.72, 0.78, 0.9, 0.6))
    coll3 = ax2.add_collection3d(
        art3d.Poly3DCollection(_triangles(sculpted, faces),
                               edgecolor="none", alpha=0.55))
    coll3.set_facecolor((1.0, 0.55, 0.25, 0.55))
    if moved_ids:
        mv = sculpted[moved_ids]
        ax2.scatter(mv[:, 0], mv[:, 1], mv[:, 2], c="red", s=10,
                    label=f"{len(moved_ids)} moved vertices")
        ax2.legend(loc="upper right", fontsize=8)
    ax2.set_title("base (blue) vs displaced (orange)")
    _frame_axes(ax2, np.vstack([base, sculpted]))

    fig.suptitle(
        f"{asset_id}: max |d|={displacement.max():.4f}, "
        f"moved={len(moved_ids)}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _frame_axes(ax, points: np.ndarray) -> None:
    mins, maxs = points.min(axis=0), points.max(axis=0)
    center = (mins + maxs) / 2
    span = float((maxs - mins).max()) or 1.0
    ax.set_xlim(center[0] - span / 2, center[0] + span / 2)
    ax.set_ylim(center[1] - span / 2, center[1] + span / 2)
    ax.set_zlim(center[2] - span / 2, center[2] + span / 2)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
