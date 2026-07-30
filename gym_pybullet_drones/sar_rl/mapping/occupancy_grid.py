"""
Bayesian occupancy grid updated from planar LiDAR observations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MappingUpdateStats:
    newly_observed_cells: int
    free_updates: int
    occupied_updates: int
    coverage_before: float
    coverage_after: float
    uncertainty_before: float
    uncertainty_after: float
    current_cell_visits: int

    @property
    def coverage_delta(self) -> float:
        return self.coverage_after - self.coverage_before

    @property
    def uncertainty_delta(self) -> float:
        return self.uncertainty_before - self.uncertainty_after

    def as_dict(self) -> dict[str, float | int]:
        return {
            "newly_observed_cells": self.newly_observed_cells,
            "free_updates": self.free_updates,
            "occupied_updates": self.occupied_updates,
            "coverage_before": self.coverage_before,
            "coverage_after": self.coverage_after,
            "coverage_delta": self.coverage_delta,
            "uncertainty_before": self.uncertainty_before,
            "uncertainty_after": self.uncertainty_after,
            "uncertainty_delta": self.uncertainty_delta,
            "current_cell_visits": self.current_cell_visits,
        }


class OccupancyGrid:
    """Agent-side probabilistic obstacle map.

    The grid stores log-odds internally and exposes probabilities in [0, 1].
    Unknown cells begin at the prior probability, normally 0.5.
    """

    def __init__(
        self,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        resolution: float = 0.15,
        prior: float = 0.5,
        log_odds_free: float = -0.45,
        log_odds_occupied: float = 0.9,
        min_log_odds: float = -5.0,
        max_log_odds: float = 5.0,
    ):
        if not 0.0 < prior < 1.0:
            raise ValueError("prior must be in (0, 1)")
        if resolution <= 0.0:
            raise ValueError("resolution must be positive")

        self.xmin = float(xmin)
        self.xmax = float(xmax)
        self.ymin = float(ymin)
        self.ymax = float(ymax)
        self.resolution = float(resolution)
        self.prior = float(prior)
        self.log_odds_free = float(log_odds_free)
        self.log_odds_occupied = float(log_odds_occupied)
        self.min_log_odds = float(min_log_odds)
        self.max_log_odds = float(max_log_odds)

        self.cols = int(np.ceil((self.xmax - self.xmin) / self.resolution))
        self.rows = int(np.ceil((self.ymax - self.ymin) / self.resolution))
        prior_log_odds = np.log(self.prior / (1.0 - self.prior))

        self.log_odds = np.full((self.rows, self.cols), prior_log_odds, dtype=np.float32)
        self.observed = np.zeros((self.rows, self.cols), dtype=bool)
        self.visits = np.zeros((self.rows, self.cols), dtype=np.int32)
        self.last_stats = MappingUpdateStats(0, 0, 0, 0.0, 0.0, 1.0, 1.0, 0)

    def reset(self):
        prior_log_odds = np.log(self.prior / (1.0 - self.prior))
        self.log_odds.fill(prior_log_odds)
        self.observed.fill(False)
        self.visits.fill(0)
        self.last_stats = MappingUpdateStats(0, 0, 0, 0.0, 0.0, 1.0, 1.0, 0)

    def world_to_grid(self, position, clip: bool = True) -> tuple[int, int] | None:
        pos = np.asarray(position, dtype=np.float32)
        col = int(np.floor((float(pos[0]) - self.xmin) / self.resolution))
        row = int(np.floor((float(pos[1]) - self.ymin) / self.resolution))

        if clip:
            row = int(np.clip(row, 0, self.rows - 1))
            col = int(np.clip(col, 0, self.cols - 1))
            return row, col

        if row < 0 or row >= self.rows or col < 0 or col >= self.cols:
            return None
        return row, col

    def grid_to_world(self, row: int, col: int) -> np.ndarray:
        x = self.xmin + (float(col) + 0.5) * self.resolution
        y = self.ymin + (float(row) + 0.5) * self.resolution
        return np.array([x, y], dtype=np.float32)

    def probability(self) -> np.ndarray:
        return (1.0 / (1.0 + np.exp(-self.log_odds))).astype(np.float32)

    def uncertainty(self) -> np.ndarray:
        p = np.clip(self.probability(), 1e-6, 1.0 - 1e-6)
        entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
        return entropy.astype(np.float32)

    def mean_uncertainty(self) -> float:
        return float(np.mean(self.uncertainty()))

    def coverage(self) -> float:
        return float(np.mean(self.observed))

    def update_from_lidar(
        self,
        position,
        lidar_distances,
        max_distance: float,
        ray_angle_offset: float = 0.0,
    ) -> MappingUpdateStats:
        position = np.asarray(position, dtype=np.float32).reshape(3)
        distances = np.asarray(lidar_distances, dtype=np.float32).reshape(-1)
        max_distance = float(max_distance)

        coverage_before = self.coverage()
        uncertainty_before = self.mean_uncertainty()
        observed_before = self.observed.copy()
        free_updates = 0
        occupied_updates = 0

        current_cell = self.world_to_grid(position[:2], clip=True)
        if current_cell is not None:
            self.visits[current_cell] += 1
            self._update_cell(current_cell, self.log_odds_free)
            free_updates += 1

        ray_count = max(1, distances.size)
        step = max(self.resolution * 0.5, 0.03)

        for idx, raw_distance in enumerate(distances):
            distance = float(np.clip(raw_distance, 0.0, max_distance))
            angle = ray_angle_offset + 2.0 * np.pi * float(idx) / float(ray_count)
            direction = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
            hit_obstacle = distance < max_distance * 0.98
            free_distance = max(0.0, distance - self.resolution * 0.5)

            visited_cells: set[tuple[int, int]] = set()
            for ray_dist in np.arange(0.0, free_distance, step):
                xy = position[:2] + direction * ray_dist
                cell = self.world_to_grid(xy, clip=False)
                if cell is None or cell in visited_cells:
                    continue
                self._update_cell(cell, self.log_odds_free)
                visited_cells.add(cell)
                free_updates += 1

            if hit_obstacle:
                xy = position[:2] + direction * distance
                cell = self.world_to_grid(xy, clip=False)
                if cell is not None:
                    self._update_cell(cell, self.log_odds_occupied)
                    occupied_updates += 1

        newly_observed_cells = int(np.logical_and(self.observed, ~observed_before).sum())
        visits = int(self.visits[current_cell]) if current_cell is not None else 0
        stats = MappingUpdateStats(
            newly_observed_cells=newly_observed_cells,
            free_updates=free_updates,
            occupied_updates=occupied_updates,
            coverage_before=coverage_before,
            coverage_after=self.coverage(),
            uncertainty_before=uncertainty_before,
            uncertainty_after=self.mean_uncertainty(),
            current_cell_visits=visits,
        )
        self.last_stats = stats
        return stats

    def _update_cell(self, cell: tuple[int, int], delta_log_odds: float):
        row, col = cell
        self.log_odds[row, col] = np.clip(
            self.log_odds[row, col] + delta_log_odds,
            self.min_log_odds,
            self.max_log_odds,
        )
        self.observed[row, col] = True

    def local_patch(self, position, size: int = 15, source: str = "probability") -> np.ndarray:
        if size % 2 == 0:
            raise ValueError("local patch size must be odd")

        base = self.probability() if source == "probability" else self.uncertainty()
        fill_value = self.prior if source == "probability" else 1.0
        patch = np.full((size, size), fill_value, dtype=np.float32)
        center = self.world_to_grid(position[:2], clip=True)
        if center is None:
            return patch

        half = size // 2
        row, col = center
        r0 = max(0, row - half)
        r1 = min(self.rows, row + half + 1)
        c0 = max(0, col - half)
        c1 = min(self.cols, col + half + 1)
        pr0 = half - (row - r0)
        pc0 = half - (col - c0)
        patch[pr0:pr0 + (r1 - r0), pc0:pc0 + (c1 - c0)] = base[r0:r1, c0:c1]
        return patch

    def save_npz(self, path):
        np.savez_compressed(
            path,
            log_odds=self.log_odds,
            probability=self.probability(),
            observed=self.observed,
            visits=self.visits,
            bounds=np.array([self.xmin, self.xmax, self.ymin, self.ymax], dtype=np.float32),
            resolution=np.array([self.resolution], dtype=np.float32),
        )
