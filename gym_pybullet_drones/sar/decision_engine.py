"""
Decision Engine
---------------
Research basis: NATO UAV Paper (2502.20326) - centralized decision-making
paradigm; "This is the ONLY module allowed to output final mission
actions" (uploaded DecisionEngine docstring); confidence-weighted fusion
of evidence (Step 4 of the uploaded pipeline).

Adaptation for continuous navigation (not from the paper): the uploaded
engine fuses discrete ActionType votes via FusionEngine.fuse(). A
single drone flying continuous waypoints doesn't have discrete actions
to vote on, so this fuses proposed 3D goal positions instead -- a
confidence-weighted average, with a priority pre-emption path so an
urgent single source (e.g. mission has just spotted a victim) isn't
diluted by an average the way a plain vote would dilute it.

This module never computes motor commands, PID targets, or obstacle
avoidance -- it only decides *where the mission wants to go next*.
That's then passed through MissionReasoner and SafetyManager before
the Navigator turns it into an executable position.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from .context import MissionContext
from .evidence import NavigationEvidence


@dataclass
class DecisionGoal:
    """Final fused navigation objective. Position only -- no velocity/motor
    commands belong here; that's the Navigator's job."""
    position: np.ndarray
    confidence: float
    reason: str
    source: str = "DecisionEngine"
    metadata: Dict[str, Any] = field(default_factory=dict)


class DecisionEngine:
    """The only module allowed to decide the drone's navigation objective."""

    def __init__(self, confidence_threshold: float = 0.3, preempt_priority: float = 0.9):
        self.confidence_threshold = confidence_threshold
        self.preempt_priority = preempt_priority
        self._latest: Optional[DecisionGoal] = None

    def make_decision(
        self,
        evidence: Dict[str, NavigationEvidence],
        context: MissionContext,
    ) -> DecisionGoal:
        # Only evidence that actually proposes a goal competes here.
        # LiDAR/Camera/Battery evidence feed MissionReasoner/SafetyManager
        # instead of voting on a position directly.
        candidates = [
            ev for ev in evidence.values()
            if ev.goal_position is not None and ev.confidence >= self.confidence_threshold
        ]

        if not candidates:
            goal = DecisionGoal(
                position=np.array(context.position, dtype=float),
                confidence=0.0,
                reason="No evidence proposed a goal above threshold; holding position",
            )
            self._latest = goal
            return goal

        # A single high-priority source (victim just spotted, frontier
        # urgently needs re-planning) can pre-empt the weighted vote.
        top = max(candidates, key=lambda e: e.priority)
        if top.priority >= self.preempt_priority:
            goal = DecisionGoal(
                position=np.asarray(top.goal_position, dtype=float),
                confidence=top.confidence,
                reason=top.reason,
                source=top.source,
                metadata={"fusion_method": "priority_preempt", "num_sources": len(candidates)},
            )
            self._latest = goal
            return goal

        weights = np.array([c.confidence for c in candidates], dtype=float)
        positions = np.array([c.goal_position for c in candidates], dtype=float)
        fused_position = np.average(positions, axis=0, weights=weights)
        fused_confidence = float(np.mean(weights))
        reason = "Confidence-weighted fusion of: " + ", ".join(
            f"{c.source}({c.confidence:.2f})" for c in candidates
        )

        goal = DecisionGoal(
            position=fused_position,
            confidence=fused_confidence,
            reason=reason,
            metadata={"fusion_method": "confidence_weighted_average", "num_sources": len(candidates)},
        )
        self._latest = goal
        return goal

    def get_final_decision(self) -> Optional[DecisionGoal]:
        return self._latest
