"""
Navigator
---------
Converts the Safety-Manager-validated target into the exact
`target_position` handed to the PID controller, smoothing the path so
the drone doesn't snap toward distant goals or emergency nudges in a
single control tick.

Original architectural decision (not from the paper): this is the ONLY
module that should need to change to introduce PPO later. Swap
`Navigator.compute_target` for a policy forward-pass with the same
signature -- (SafeTarget, MissionContext) -> np.ndarray target_position
-- and every other layer (Evidence, DecisionEngine, MissionReasoner,
SafetyManager, PID) stays untouched.

The Navigator never sees Mission, LiDAR, or Camera evidence directly --
only the already-safety-checked target and the drone's current pose,
same as the uploaded pipeline's separation between "what to do" and
"how to do it".
"""
from __future__ import annotations

import numpy as np

from .context import MissionContext
from .safety_manager import SafeTarget


class Navigator:
    def __init__(self, max_step: float = 0.15):
        """max_step: maximum distance (m) the commanded target advances per
        control tick, so the PID always chases a nearby setpoint rather than
        a coordinate that just jumped several meters."""
        self.max_step = max_step

    def compute_target(self, safe_target: SafeTarget, context: MissionContext) -> np.ndarray:
        current = np.array(context.position, dtype=float)
        desired = np.array(safe_target.position, dtype=float)

        delta = desired - current
        distance = np.linalg.norm(delta)

        # Emergency safety overrides are allowed to move faster.
        step_limit = self.max_step * 2 if safe_target.emergency else self.max_step
        if distance > step_limit and distance > 1e-9:
            delta = delta / distance * step_limit

        return current + delta
