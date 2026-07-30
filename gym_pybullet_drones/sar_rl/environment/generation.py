"""Environment generation settings for obstacle-heavy SAR-RL episodes."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from gym_pybullet_drones.sar_rl.config import ROOM_X, ROOM_Y


@dataclass(frozen=True)
class ObstacleGenerationConfig:
    num_obstacles: int = 24
    min_clearance: float = 0.22
    room_x: float = max(4.0, ROOM_X)
    room_y: float = max(4.0, ROOM_Y)
    goal_margin: float = 0.55
    start_margin: float = 0.85
    max_attempts_per_obstacle: int = 250
    obstacle_types: tuple[str, ...] = ("box", "cylinder", "wall")
    box_min_size: float = 0.12
    box_max_size: float = 0.36
    wall_min_length: float = 0.35
    wall_max_length: float = 0.85
    cylinder_min_radius: float = 0.10
    cylinder_max_radius: float = 0.20

    def to_dict(self) -> dict:
        return asdict(self)


def dense_obstacle_config(**overrides) -> dict:
    config = ObstacleGenerationConfig().to_dict()
    config.update(overrides)
    return config
