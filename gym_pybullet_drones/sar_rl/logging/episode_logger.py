"""Episode-level metric logging for exploration experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from gym_pybullet_drones.sar_rl.config import CTRL_FREQ


class EpisodeLogger:
    def __init__(self):
        self.rows = []

    def record(self, step, position, reward, collision=False, coverage=None, uncertainty=None):
        position = np.asarray(position, dtype=np.float32).reshape(3)
        self.rows.append({
            "step": int(step),
            "time_s": float(step) / float(CTRL_FREQ),
            "x": float(position[0]),
            "y": float(position[1]),
            "z": float(position[2]),
            "reward": float(reward),
            "collision": bool(collision),
            "coverage": None if coverage is None else float(coverage),
            "uncertainty": None if uncertainty is None else float(uncertainty),
        })

    @property
    def trajectory(self) -> np.ndarray:
        if not self.rows:
            return np.zeros((0, 3), dtype=np.float32)
        return np.array([[r["x"], r["y"], r["z"]] for r in self.rows], dtype=np.float32)

    @property
    def rewards(self) -> np.ndarray:
        return np.array([r["reward"] for r in self.rows], dtype=np.float32)

    @property
    def coverage(self) -> np.ndarray:
        return np.array([
            0.0 if r["coverage"] is None else r["coverage"]
            for r in self.rows
        ], dtype=np.float32)

    @property
    def collision_locations(self) -> np.ndarray:
        points = [[r["x"], r["y"], r["z"]] for r in self.rows if r["collision"]]
        return np.asarray(points, dtype=np.float32) if points else np.zeros((0, 3), dtype=np.float32)

    def summary(self) -> dict:
        rewards = self.rewards
        coverage = self.coverage
        collisions = self.collision_locations
        return {
            "steps": len(self.rows),
            "total_reward": float(np.sum(rewards)) if rewards.size else 0.0,
            "mean_reward": float(np.mean(rewards)) if rewards.size else 0.0,
            "final_coverage": float(coverage[-1]) if coverage.size else 0.0,
            "collision_count": int(len(collisions)),
        }

    def save(self, output_dir, prefix="episode") -> dict[str, str]:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        csv_path = output / f"{prefix}_steps.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            fieldnames = ["step", "time_s", "x", "y", "z", "reward", "collision", "coverage", "uncertainty"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)

        summary_path = output / f"{prefix}_summary.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(self.summary(), f, indent=2)

        return {
            "steps_csv": str(csv_path),
            "summary_json": str(summary_path),
        }
