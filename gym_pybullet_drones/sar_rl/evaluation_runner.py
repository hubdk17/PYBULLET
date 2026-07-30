"""
Modular SAR-RL evaluation runner for obstacle-heavy path evaluation.

This runner keeps the existing gym environment and drone control stack intact.
It executes multiple independent simulations, each with a new obstacle layout and
random goal, logs metrics, and saves top-down plots.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import gym_pybullet_drones.sar_rl.config as cfg
cfg.GUI = False

from gym_pybullet_drones.sar_rl.config import CTRL_FREQ, EPISODE_TIME, START_POS
from gym_pybullet_drones.sar_rl.environment.gym_env import SARRLEnv


@dataclass
class SimulationMetrics:
    run_id: int
    time_to_goal: float | None
    goal_reached: bool
    collision_count: int
    min_clearance: float
    distance_traveled: float
    target_position: np.ndarray
    start_position: np.ndarray
    trajectory_csv: str
    plot_path: str


class PathEvaluationRunner:

    def __init__(self, output_dir: str = "results/sar_rl_eval"):

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_simulation(self, run_id: int, obstacle_config=None):

        env = SARRLEnv(render_mode="rgb_array", camera_mode="top", obstacle_config=obstacle_config, gui=False)
        obs, _ = env.reset(seed=run_id)

        start_position = np.asarray(obs["position"], dtype=np.float32).copy()
        target_position = np.asarray(obs["target_position"], dtype=np.float32).copy()
        goal_radius = 0.25

        trajectory = []
        collision_count = 0
        min_clearance = float("inf")
        distance_traveled = 0.0
        time_to_goal = None
        reached_goal = False
        current_position = start_position.copy()

        total_steps = int(EPISODE_TIME * CTRL_FREQ)

        for step in range(total_steps):

            lidar = np.asarray(obs["lidar"], dtype=np.float32)
            clearance = float(np.min(lidar)) if lidar.size else float("inf")
            min_clearance = min(min_clearance, clearance)

            if clearance < 0.20:
                collision_count += 1

            target_detected = bool(np.asarray(obs["target_detected"]).reshape(-1)[0] > 0.5)
            if target_detected:
                target_position = np.asarray(obs["target_position"], dtype=np.float32).copy()
                delta = target_position - current_position
                heading = math.atan2(delta[1], delta[0])
                current_yaw = float(obs["attitude"][2])
                yaw_error = ((heading - current_yaw + math.pi) % (2.0 * math.pi)) - math.pi
                action = np.array([
                    np.clip(np.tanh(delta[0] * 0.75), -1.0, 1.0),
                    np.clip(np.tanh(delta[1] * 0.75), -1.0, 1.0),
                    np.clip(np.tanh(delta[2] * 2.0), -0.8, 0.8),
                    np.clip(yaw_error * 0.6, -1.0, 1.0)
                ], dtype=np.float32)
            else:
                action = np.array([
                    np.random.uniform(-1.0, 1.0),
                    np.random.uniform(-1.0, 1.0),
                    np.random.uniform(-0.2, 0.2),
                    np.random.uniform(-0.6, 0.6)
                ], dtype=np.float32)

            obs, reward, terminated, truncated, info = env.step(action)
            next_position = np.asarray(obs["position"], dtype=np.float32).copy()
            distance_traveled += float(np.linalg.norm(next_position[:2] - current_position[:2]))
            current_position = next_position
            trajectory.append(current_position.copy())

            if np.linalg.norm(current_position[:2] - target_position[:2]) < goal_radius:
                reached_goal = True
                time_to_goal = step / float(CTRL_FREQ)
                break

            if terminated or truncated:
                break

        trajectory = np.asarray(trajectory, dtype=np.float32)
        trajectory_path = self.output_dir / f"run_{run_id:02d}_trajectory.csv"
        self._save_trajectory_csv(trajectory_path, trajectory, target_position, start_position)

        plot_path = self.output_dir / f"run_{run_id:02d}_topdown.png"
        self._save_topdown_plot(plot_path, run_id, trajectory, target_position, start_position, env.world)

        metrics = SimulationMetrics(
            run_id=run_id,
            time_to_goal=time_to_goal,
            goal_reached=reached_goal,
            collision_count=collision_count,
            min_clearance=min_clearance,
            distance_traveled=distance_traveled,
            target_position=target_position,
            start_position=start_position,
            trajectory_csv=str(trajectory_path),
            plot_path=str(plot_path),
        )

        env.close()
        return metrics

    def _save_trajectory_csv(self, path: Path, trajectory: np.ndarray, target_position: np.ndarray, start_position: np.ndarray):

        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "time_s", "x", "y", "z", "target_x", "target_y", "target_z", "start_x", "start_y", "start_z"])
            for idx, pos in enumerate(trajectory):
                writer.writerow([
                    idx,
                    idx / float(CTRL_FREQ),
                    float(pos[0]),
                    float(pos[1]),
                    float(pos[2]),
                    float(target_position[0]),
                    float(target_position[1]),
                    float(target_position[2]),
                    float(start_position[0]),
                    float(start_position[1]),
                    float(start_position[2]),
                ])

    def _save_topdown_plot(self, path: Path, run_id: int, trajectory: np.ndarray, target_position: np.ndarray, start_position: np.ndarray, world):

        plt.figure(figsize=(6, 6))
        ax = plt.gca()

        for obstacle in world.get_obstacles():
            obs_type = obstacle["type"]
            pos = np.asarray(obstacle["position"], dtype=np.float32)
            dims = np.asarray(obstacle["dims"], dtype=np.float32)
            if obs_type == "box":
                ax.add_patch(plt.Rectangle(
                    (pos[0] - dims[0] / 2.0, pos[1] - dims[1] / 2.0),
                    dims[0],
                    dims[1],
                    linewidth=1,
                    edgecolor="black",
                    facecolor="gray",
                    alpha=0.8
                ))
            elif obs_type == "cylinder":
                ax.add_patch(plt.Circle((pos[0], pos[1]), radius=float(dims[0]), color="gray", alpha=0.7))
            else:
                ax.add_patch(plt.Rectangle(
                    (pos[0] - dims[0] / 2.0, pos[1] - dims[1] / 2.0),
                    dims[0],
                    dims[1],
                    linewidth=1,
                    edgecolor="black",
                    facecolor="navy",
                    alpha=0.7
                ))

        if trajectory.size:
            ax.plot(trajectory[:, 0], trajectory[:, 1], color="tab:blue", linewidth=1.6, marker="o", markevery=max(1, len(trajectory) // 20))

        ax.scatter([start_position[0]], [start_position[1]], color="green", s=70, label="Start")
        ax.scatter([target_position[0]], [target_position[1]], color="red", s=70, label="Goal")
        ax.set_aspect("equal")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_title(f"SAR-RL path evaluation run {run_id}")
        ax.grid(True, alpha=0.25)
        ax.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=180)
        plt.close()

    def run(self, num_runs: int = 10, obstacle_config=None):

        metrics_list = []

        for run_id in range(num_runs):
            metrics = self.run_simulation(run_id=run_id, obstacle_config=obstacle_config)
            metrics_list.append(metrics)

        metrics_path = self.output_dir / "simulation_metrics.csv"
        with metrics_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "run_id",
                "time_to_goal_s",
                "goal_reached",
                "collision_count",
                "min_clearance",
                "distance_traveled",
                "target_x",
                "target_y",
                "target_z",
                "start_x",
                "start_y",
                "start_z",
                "trajectory_csv",
                "plot_path",
            ])
            for metrics in metrics_list:
                writer.writerow([
                    metrics.run_id,
                    metrics.time_to_goal,
                    metrics.goal_reached,
                    metrics.collision_count,
                    metrics.min_clearance,
                    metrics.distance_traveled,
                    metrics.target_position[0],
                    metrics.target_position[1],
                    metrics.target_position[2],
                    metrics.start_position[0],
                    metrics.start_position[1],
                    metrics.start_position[2],
                    metrics.trajectory_csv,
                    metrics.plot_path,
                ])

        return metrics_list


def run_evaluation(num_runs: int = 10, episode_time: int = EPISODE_TIME, output_dir: str = "results/sar_rl_eval"):

    runner = PathEvaluationRunner(output_dir=output_dir)
    obstacle_config = {
        "num_obstacles": 12,
        "min_clearance": 0.35,
        "room_x": 3.0,
        "room_y": 3.0,
        "goal_margin": 0.5,
        "start_margin": 0.8,
    }
    metrics = runner.run(num_runs=num_runs, obstacle_config=obstacle_config)
    return metrics


if __name__ == "__main__":
    run_evaluation(num_runs=10)
