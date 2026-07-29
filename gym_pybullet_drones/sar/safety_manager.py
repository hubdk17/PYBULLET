"""
Safety Manager
--------------
Research basis: NATO UAV Paper (2502.20326) - emergency obstacle
avoidance system, APF repulsive forces, velocity limits, altitude
bounds (uploaded SafetyManager docstring). "Safety manager can override
unsafe decisions" -- and per the redesign spec, the Safety Manager
always has the highest priority in this pipeline.

Adaptation for continuous navigation (not from the paper): the uploaded
manager overrides with a discrete ActionType (e.g. MOVE_LEFT). A
PyBullet drone flying continuous setpoints needs an actual (x, y, z)
target and a velocity cap instead, so every check here returns an
adjusted SafeTarget rather than picking from an action enum. Geofencing
is an addition not present in the uploaded version, needed because this
drone flies a bounded arena rather than an open SAR corridor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np

from .context import MissionContext
from .decision_engine import DecisionGoal


@dataclass
class SafeTarget:
    position: np.ndarray
    max_velocity: float
    emergency: bool = False
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class SafetyManager:
    """Validates and, if necessary, overrides the fused/mission-checked goal.
    Runs last in the decision chain (before the Navigator) and always wins."""

    def __init__(
        self,
        emergency_obstacle_distance: float = 0.6,
        max_altitude: float = 2.5,
        min_altitude: float = 0.1,
        max_velocity: float = 1.0,
        emergency_land_battery: float = 0.15,
        geofence_xy: float = 2.0,
    ):
        self.emergency_obstacle_distance = emergency_obstacle_distance
        self.max_altitude = max_altitude
        self.min_altitude = min_altitude
        self.max_velocity = max_velocity
        self.emergency_land_battery = emergency_land_battery
        self.geofence_xy = geofence_xy

    def validate(self, goal: DecisionGoal, context: MissionContext) -> SafeTarget:
        # 1. Battery -- highest priority of all, land in place immediately.
        if context.battery <= self.emergency_land_battery:
            position = np.array(context.position, dtype=float)
            position[2] = 0.0
            return SafeTarget(
                position=position, max_velocity=0.3, emergency=True,
                reason=f"Safety: battery critical at {context.battery:.0%}, landing now",
                metadata={"override": "battery"},
            )

        position = np.array(goal.position, dtype=float)
        max_velocity = self.max_velocity
        emergency = False
        reasons = []

        # 2. Obstacle proximity -- APF-style repulsion away from the nearest return.
        distance, direction = context.closest_obstacle()
        if distance is not None and distance <= self.emergency_obstacle_distance:
            position = np.array(context.position, dtype=float) + self._repulsive_vector(distance, direction)
            max_velocity = min(max_velocity, 0.3)
            emergency = True
            reasons.append(f"obstacle at {distance:.2f}m")

        # 3. Altitude bounds.
        if position[2] > self.max_altitude:
            position[2] = self.max_altitude
            reasons.append("altitude clamp (max)")
        elif position[2] < self.min_altitude:
            position[2] = self.min_altitude
            reasons.append("altitude clamp (min)")

        # 4. Geofence.
        clamped_x = float(np.clip(position[0], -self.geofence_xy, self.geofence_xy))
        clamped_y = float(np.clip(position[1], -self.geofence_xy, self.geofence_xy))
        if clamped_x != position[0] or clamped_y != position[1]:
            reasons.append("geofence clamp")
        position[0], position[1] = clamped_x, clamped_y

        # 5. Velocity cap, based on current measured speed.
        speed = float(np.linalg.norm(context.velocity))
        if speed > self.max_velocity:
            max_velocity = min(max_velocity, self.max_velocity)
            reasons.append("velocity cap")

        reason = "; ".join(reasons) if reasons else "Nominal, no safety overrides"
        return SafeTarget(position=position, max_velocity=max_velocity, emergency=emergency, reason=reason)

    def _repulsive_vector(self, distance: float, direction: float) -> np.ndarray:
        """Simple APF-style repulsion, magnitude grows as the obstacle gets closer."""
        strength = (self.emergency_obstacle_distance - distance) * 1.5
        away = np.array([-np.cos(direction), -np.sin(direction), 0.0])
        return away * strength
