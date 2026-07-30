"""Plots for ground truth obstacles, learned occupancy, and exploration metrics."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_exploration_summary(
    output_dir,
    world,
    occupancy_grid,
    trajectory,
    rewards,
    collision_locations,
    coverage,
    prefix="episode",
):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{prefix}_exploration_summary.png"

    trajectory = np.asarray(trajectory, dtype=np.float32)
    rewards = np.asarray(rewards, dtype=np.float32)
    collision_locations = np.asarray(collision_locations, dtype=np.float32)
    coverage = np.asarray(coverage, dtype=np.float32)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    _plot_ground_truth(axes[0, 0], world)
    _plot_occupancy(axes[0, 1], occupancy_grid)
    _plot_trajectory(axes[0, 2], world, trajectory, collision_locations)
    _plot_curve(axes[1, 0], coverage, "Exploration coverage", "Coverage")
    _plot_curve(axes[1, 1], rewards, "Reward curve", "Reward")
    _plot_collision_histogram(axes[1, 2], collision_locations)

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close(fig)
    return str(path)


def _plot_ground_truth(ax, world):
    _draw_obstacles(ax, world)
    ax.set_title("Ground-truth obstacle map")
    _finish_map_axis(ax, world)


def _plot_occupancy(ax, occupancy_grid):
    if occupancy_grid is None:
        ax.text(0.5, 0.5, "Mapping disabled", ha="center", va="center")
        ax.set_axis_off()
        return

    extent = [occupancy_grid.xmin, occupancy_grid.xmax, occupancy_grid.ymin, occupancy_grid.ymax]
    image = ax.imshow(
        occupancy_grid.probability(),
        origin="lower",
        extent=extent,
        vmin=0.0,
        vmax=1.0,
        cmap="magma",
        aspect="equal",
    )
    ax.set_title("Learned occupancy probability")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def _plot_trajectory(ax, world, trajectory, collision_locations):
    _draw_obstacles(ax, world)
    if trajectory.size:
        ax.plot(trajectory[:, 0], trajectory[:, 1], color="tab:blue", linewidth=1.8, label="Trajectory")
        ax.scatter(trajectory[0, 0], trajectory[0, 1], color="green", s=50, label="Start")
        ax.scatter(trajectory[-1, 0], trajectory[-1, 1], color="tab:blue", s=35, label="End")
    if collision_locations.size:
        ax.scatter(
            collision_locations[:, 0],
            collision_locations[:, 1],
            color="red",
            marker="x",
            s=70,
            label="Collision",
        )
    ax.set_title("Drone trajectory and collisions")
    ax.legend(loc="best")
    _finish_map_axis(ax, world)


def _plot_curve(ax, values, title, ylabel):
    if values.size:
        ax.plot(np.arange(values.size), values, color="tab:purple", linewidth=1.6)
    ax.set_title(title)
    ax.set_xlabel("Step")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)


def _plot_collision_histogram(ax, collision_locations):
    count = int(len(collision_locations))
    ax.bar(["Collisions"], [count], color="tab:red")
    ax.set_title("Collision statistics")
    ax.set_ylim(0, max(1, count))
    ax.grid(True, axis="y", alpha=0.25)


def _draw_obstacles(ax, world):
    for obstacle in world.get_obstacles():
        obs_type = obstacle["type"]
        pos = np.asarray(obstacle["position"], dtype=np.float32)
        dims = np.asarray(obstacle["dims"], dtype=np.float32)
        if obs_type == "cylinder":
            patch = plt.Circle((pos[0], pos[1]), radius=float(dims[0]), color="gray", alpha=0.75)
            ax.add_patch(patch)
        else:
            color = "navy" if obs_type == "wall" else "gray"
            patch = plt.Rectangle(
                (pos[0] - dims[0] / 2.0, pos[1] - dims[1] / 2.0),
                dims[0],
                dims[1],
                linewidth=1,
                edgecolor="black",
                facecolor=color,
                alpha=0.7,
            )
            ax.add_patch(patch)


def _finish_map_axis(ax, world):
    config = world.obstacle_config
    room_x = float(config.get("room_x", 3.0))
    room_y = float(config.get("room_y", 3.0))
    ax.set_xlim(-room_x / 2.0, room_x / 2.0)
    ax.set_ylim(-room_y / 2.0, room_y / 2.0)
    ax.set_aspect("equal")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.grid(True, alpha=0.2)
