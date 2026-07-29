"""
Mission Reasoner
----------------
Research basis: NATO UAV Paper (2502.20326) - mission state machine
(deploying, searching, delivering, returning) and goal-completion
detection (uploaded MissionReasoner docstring); "Validates decisions
against current mission phase" / "Can override decisions that conflict
with mission objectives".

Adaptation for single-drone SAR exploration (not from the paper): the
uploaded reasoner's phases (INITIALIZING, DEPLOYING, SEARCHING, ...)
map to a delivery-drone mission. This project's mission is:

    TAKEOFF -> SEARCH -> VICTIM_FOUND -> VERIFY -> RETURN_HOME -> LAND

and instead of an allow-list of ActionTypes per phase, RETURN_HOME/LAND
directly dictate the goal position (home / ground), overriding whatever
the DecisionEngine fused, the same way the uploaded reasoner substitutes
a `_safe_action_for_phase` when the proposed action doesn't fit.
"""
from __future__ import annotations

from enum import Enum, auto
from typing import Optional

import numpy as np

from .context import MissionContext
from .decision_engine import DecisionGoal


class MissionPhase(Enum):
    TAKEOFF = auto()
    SEARCH = auto()
    VICTIM_FOUND = auto()
    VERIFY = auto()
    RETURN_HOME = auto()
    LAND = auto()


# Allowed transitions: phase -> set of phases it may move to.
# e.g. SEARCH -> RETURN_HOME is only reachable via low battery or mission
# complete (checked in `_requested_phase`), never directly requested by
# the fused DecisionGoal.
_ALLOWED_TRANSITIONS = {
    MissionPhase.TAKEOFF: {MissionPhase.TAKEOFF, MissionPhase.SEARCH, MissionPhase.RETURN_HOME},
    MissionPhase.SEARCH: {MissionPhase.SEARCH, MissionPhase.VICTIM_FOUND, MissionPhase.RETURN_HOME},
    MissionPhase.VICTIM_FOUND: {MissionPhase.VICTIM_FOUND, MissionPhase.VERIFY, MissionPhase.RETURN_HOME},
    MissionPhase.VERIFY: {MissionPhase.VERIFY, MissionPhase.SEARCH, MissionPhase.RETURN_HOME},
    MissionPhase.RETURN_HOME: {MissionPhase.RETURN_HOME, MissionPhase.LAND},
    MissionPhase.LAND: {MissionPhase.LAND},
}

_DEFAULT_LOW_BATTERY_THRESHOLD = 0.25
_DEFAULT_TAKEOFF_ALTITUDE = 0.6


class MissionReasoner:
    """Owns the mission-phase state machine and rejects impossible transitions."""

    def __init__(
        self,
        home_position,
        takeoff_altitude: float = _DEFAULT_TAKEOFF_ALTITUDE,
        low_battery_threshold: float = _DEFAULT_LOW_BATTERY_THRESHOLD,
    ):
        self.home_position = np.asarray(home_position, dtype=float)
        self.takeoff_altitude = takeoff_altitude
        self.low_battery_threshold = low_battery_threshold
        self.phase = MissionPhase.TAKEOFF

    def validate(self, goal: DecisionGoal, context: MissionContext) -> DecisionGoal:
        """Advance the phase state machine (rejecting illegal transitions),
        write the resulting phase back into `context`, then either pass the
        fused goal through unchanged or override it if the new phase
        dictates a specific destination (RETURN_HOME / LAND)."""
        requested = self._requested_phase(context)
        if requested != self.phase:
            if requested in _ALLOWED_TRANSITIONS.get(self.phase, set()):
                self.phase = requested
            # else: illegal transition requested (e.g. SEARCH -> LAND
            # directly) -- phase held, matching the uploaded reasoner's
            # "not valid for phase -> hold" behaviour.

        context.mission_phase = self.phase.name

        forced = self._forced_goal_for_phase()
        if forced is not None:
            return forced
        return goal

    def _requested_phase(self, context: MissionContext) -> MissionPhase:
        """Infers which phase the world wants next, before legality is checked."""
        battery_critical = context.battery <= self.low_battery_threshold
        mission_complete = bool(context.scratch.get("mission_complete", False))
        victim_detected = bool(context.scratch.get("victim_detected", False))
        victim_verified = bool(context.scratch.get("victim_verified", False))
        at_home_xy = np.linalg.norm(context.position[:2] - self.home_position[:2]) < 0.3
        landed = context.position[2] < 0.15

        # Battery / mission-complete pre-empt every other phase, including
        # TAKEOFF -- a critical battery mid-takeoff should abort toward
        # home/land, not keep climbing.
        if battery_critical or mission_complete:
            if self.phase == MissionPhase.RETURN_HOME and at_home_xy and landed:
                return MissionPhase.LAND
            if self.phase == MissionPhase.LAND:
                return MissionPhase.LAND
            return MissionPhase.RETURN_HOME

        if self.phase == MissionPhase.TAKEOFF:
            return MissionPhase.SEARCH if context.position[2] >= self.takeoff_altitude * 0.9 else MissionPhase.TAKEOFF

        if self.phase == MissionPhase.SEARCH and victim_detected:
            return MissionPhase.VICTIM_FOUND

        if self.phase == MissionPhase.VICTIM_FOUND:
            return MissionPhase.VERIFY

        if self.phase == MissionPhase.VERIFY:
            return MissionPhase.SEARCH if victim_verified else MissionPhase.VERIFY

        if self.phase == MissionPhase.RETURN_HOME and at_home_xy and landed:
            return MissionPhase.LAND

        return self.phase

    def _forced_goal_for_phase(self) -> Optional[DecisionGoal]:
        """RETURN_HOME and LAND dictate the destination outright, the same
        way the uploaded reasoner substitutes a phase-safe action."""
        if self.phase == MissionPhase.RETURN_HOME:
            return DecisionGoal(
                position=self.home_position.copy(), confidence=1.0,
                reason="Mission reasoner: returning to home position",
                source="MissionReasoner", metadata={"phase": self.phase.name},
            )
        if self.phase == MissionPhase.LAND:
            land_target = self.home_position.copy()
            land_target[2] = 0.05
            return DecisionGoal(
                position=land_target, confidence=1.0,
                reason="Mission reasoner: landing",
                source="MissionReasoner", metadata={"phase": self.phase.name},
            )
        return None
