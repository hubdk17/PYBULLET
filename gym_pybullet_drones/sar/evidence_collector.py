"""
Evidence Collector
------------------
Research basis: NATO UAV Paper (2502.20326) - "EvidenceCollector gathers
DEVs from all active modules" (Step 1 of the uploaded DecisionEngine's
pipeline).

Turns a MissionContext (already populated by the perception layer) plus
the existing mission/planner objects into typed NavigationEvidence.
Never proposes or picks a final goal itself -- only reports what each
subsystem thinks.

Backward compatibility note: the existing `MissionManager` in this
project only exposes `.update(position) -> target` (see the current
sar_demo.py). I don't have mission.py's source, so rather than assume
it, this collector supports BOTH:
  - a new `mission.evidence(context) -> (goal, confidence, priority, reason)`
    method, if you add one, or
  - the current `.update(position)` method, treated as a fixed-confidence
    goal proposal.
Same pattern for an optional `planner.next_frontier(context)`.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .context import MissionContext
from .evidence import (
    NavigationEvidence,
    MissionEvidence,
    PlannerEvidence,
    LiDAREvidence,
    CameraEvidence,
    BatteryEvidence,
)


class EvidenceCollector:
    def __init__(self, mission, planner=None):
        self.mission = mission
        self.planner = planner

    def collect(self, context: MissionContext) -> Dict[str, NavigationEvidence]:
        evidence: Dict[str, NavigationEvidence] = {
            "mission": self._mission_evidence(context),
            "camera": self._camera_evidence(context),
            "battery": self._battery_evidence(context),
        }

        planner_ev = self._planner_evidence(context)
        if planner_ev is not None:
            evidence["planner"] = planner_ev

        lidar_ev = self._lidar_evidence(context)
        if lidar_ev is not None:
            evidence["lidar"] = lidar_ev

        return evidence

    # -- individual evidence builders -------------------------------

    def _mission_evidence(self, context: MissionContext) -> MissionEvidence:
        if hasattr(self.mission, "evidence"):
            goal, confidence, priority, reason = self.mission.evidence(context)
        else:
            # Legacy path: MissionManager.update(position) already returns
            # "where to fly next" today. We wrap that as evidence rather
            # than letting it drive the drone directly.
            goal = np.asarray(self.mission.update(context.position), dtype=float)
            confidence, priority = 0.7, 0.5
            reason = "Mission goal (via legacy MissionManager.update)"
        return MissionEvidence(
            source="Mission", confidence=confidence, priority=priority,
            goal_position=np.asarray(goal, dtype=float), reason=reason,
        )

    def _planner_evidence(self, context: MissionContext) -> Optional[PlannerEvidence]:
        if self.planner is None or not hasattr(self.planner, "next_frontier"):
            return None
        frontier, confidence = self.planner.next_frontier(context)
        if frontier is None:
            return None
        frontier = np.asarray(frontier, dtype=float)
        return PlannerEvidence(
            source="Planner", confidence=confidence, priority=0.4,
            goal_position=frontier, frontier=frontier,
            reason="Next unexplored frontier cell",
        )

    def _lidar_evidence(self, context: MissionContext) -> Optional[LiDAREvidence]:
        distance, direction = context.closest_obstacle()
        if distance is None:
            return None
        return LiDAREvidence(
            source="LiDAR", confidence=1.0,
            priority=1.0 if distance < 0.6 else 0.2,
            closest_obstacle=distance, direction=direction,
            reason=f"Closest obstacle at {distance:.2f} m",
        )

    def _camera_evidence(self, context: MissionContext) -> CameraEvidence:
        cam = context.camera or {}
        return CameraEvidence(
            source="Camera", confidence=0.8, priority=0.3,
            visible_cells=cam.get("visible_cells", 0),
            victims=cam.get("victims", 0),
            coverage=cam.get("coverage", 0.0),
            reason="Camera perception summary",
        )

    def _battery_evidence(self, context: MissionContext) -> BatteryEvidence:
        est_time = context.scratch.get("estimated_flight_time", 0.0)
        priority = 1.0 if context.battery <= 0.2 else 0.1
        return BatteryEvidence(
            source="Battery", confidence=1.0, priority=priority,
            battery=context.battery, estimated_time=est_time,
            reason=f"Battery at {context.battery:.0%}",
        )
