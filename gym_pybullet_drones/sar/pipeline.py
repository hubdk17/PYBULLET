"""
pipeline.py
-----------
Thin convenience wrapper that wires Evidence -> DecisionEngine ->
MissionReasoner -> SafetyManager -> Navigator into a single call, so
sar_demo.py doesn't need to know about the internal ordering -- only
that `pipeline.step(context)` returns a target_position.

This is deliberately NOT a "god object": it holds no logic of its own,
it just calls the five modules in the fixed order the architecture
requires and returns the result. Every module remains independently
testable and independently swappable (e.g. Navigator -> PPO policy).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .context import MissionContext
from .evidence_collector import EvidenceCollector
from .decision_engine import DecisionEngine, DecisionGoal
from .mission_reasoner import MissionReasoner
from .safety_manager import SafetyManager, SafeTarget
from .navigator import Navigator


class SARPipeline:
    def __init__(
        self,
        mission,
        home_position,
        planner=None,
        decision_engine: Optional[DecisionEngine] = None,
        mission_reasoner: Optional[MissionReasoner] = None,
        safety_manager: Optional[SafetyManager] = None,
        navigator: Optional[Navigator] = None,
    ):
        self.evidence_collector = EvidenceCollector(mission=mission, planner=planner)
        self.decision_engine = decision_engine or DecisionEngine()
        self.mission_reasoner = mission_reasoner or MissionReasoner(home_position=home_position)
        self.safety_manager = safety_manager or SafetyManager()
        self.navigator = navigator or Navigator()

        # Exposed for HUD/logging.
        self.last_goal: Optional[DecisionGoal] = None
        self.last_safe_target: Optional[SafeTarget] = None

    def step(self, context: MissionContext) -> np.ndarray:
        evidence = self.evidence_collector.collect(context)
        goal = self.decision_engine.make_decision(evidence, context)
        goal = self.mission_reasoner.validate(goal, context)
        safe_target = self.safety_manager.validate(goal, context)
        target_position = self.navigator.compute_target(safe_target, context)

        self.last_goal = goal
        self.last_safe_target = safe_target
        return target_position
