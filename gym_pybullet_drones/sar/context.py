"""
MissionContext
--------------
Single data object passed through every layer of the SAR pipeline
(Perception -> Evidence -> Decision Engine -> Mission Reasoner ->
Safety Manager -> Navigator -> PID).

No module reaches into another module's internals. Everything a
module needs to make its decision is read from this context, and
anything it wants to hand forward (without becoming a hard dependency)
goes into `scratch`.

Original architectural decision (not from the NATO paper): this replaces
the "pass a dozen loose variables" pattern in the old sar_demo.py with
one typed object, mirroring the spirit of the uploaded DecisionEvidenceVector
being the universal communication primitive -- but for *state* instead
of *evidence*.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class MissionContext:
    # Kinematic state
    position: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    attitude: np.ndarray = field(default_factory=lambda: np.zeros(3))  # roll, pitch, yaw

    # Sensors
    lidar: Optional[np.ndarray] = None             # array of ray distances (m)
    lidar_directions: Optional[np.ndarray] = None  # angle of each ray, radians, world frame
    camera: Dict[str, Any] = field(default_factory=dict)
    battery: float = 1.0                           # 0..1

    # Mission state
    mission_phase: str = "TAKEOFF"
    probability_map: Optional[np.ndarray] = None
    occupancy_map: Optional[np.ndarray] = None

    # Scratch space: a module can leave a flag/value here for a later
    # module to read (e.g. "victim_detected") without the two modules
    # needing to know about each other directly.
    scratch: Dict[str, Any] = field(default_factory=dict)

    def closest_obstacle(self):
        """Returns (distance, direction) of the nearest LiDAR return, or
        (None, None) if no LiDAR data is available this tick."""
        if self.lidar is None or len(self.lidar) == 0:
            return None, None
        idx = int(np.argmin(self.lidar))
        distance = float(self.lidar[idx])
        direction = float(self.lidar_directions[idx]) if self.lidar_directions is not None else 0.0
        return distance, direction
