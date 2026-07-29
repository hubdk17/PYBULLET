"""
Evidence Layer
--------------
Research basis: NATO UAV Paper (2502.20326) - the uploaded DecisionEngine
treats every subsystem's output as a DecisionEvidenceVector rather than
a command, and fuses them with confidence-weighted reasoning.

Adaptation for a single continuous-navigation drone (not from the paper):
the discrete `ActionType` enum in the uploaded code doesn't fit a
PyBullet drone that needs an (x, y, z) target, not "MOVE_LEFT". So each
evidence type here optionally proposes a 3D `goal_position` instead of
an action, and carries a `priority` in addition to `confidence` so a
single urgent source (obstacle at 10cm, battery at 5%) can pre-empt a
weighted vote instead of being averaged away by it.

Every subsystem produces evidence. Only the DecisionEngine turns
evidence into a goal.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class NavigationEvidence:
    """Common base every evidence type shares -- what the DecisionEngine fuses."""
    source: str
    confidence: float = 0.0          # 0..1, how much to trust this evidence
    priority: float = 0.0            # 0..1, how urgent this evidence is
    goal_position: Optional[np.ndarray] = None   # None if this evidence doesn't propose a goal
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MissionEvidence(NavigationEvidence):
    """Where the mission (search pattern / victim approach / return-home) wants to go next."""
    pass


@dataclass
class PlannerEvidence(NavigationEvidence):
    """Frontier / coverage-planner evidence: the next unexplored cell to visit."""
    frontier: Optional[np.ndarray] = None


@dataclass
class LiDAREvidence(NavigationEvidence):
    """Obstacle proximity. Does NOT propose a goal position -- it informs
    the Safety Manager and Navigator, the same way the uploaded SafetyManager
    reads `closest_obstacle_distance` from context rather than voting on an action."""
    closest_obstacle: Optional[float] = None
    direction: Optional[float] = None


@dataclass
class CameraEvidence(NavigationEvidence):
    """Perception summary: what the camera currently sees."""
    visible_cells: int = 0
    victims: int = 0
    coverage: float = 0.0


@dataclass
class BatteryEvidence(NavigationEvidence):
    """State-of-charge, used by MissionReasoner (return-home trigger) and
    SafetyManager (emergency land)."""
    battery: float = 1.0
    estimated_time: float = 0.0
