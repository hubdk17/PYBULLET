"""
decision_engine.py

Mission decision engine for the SAR simulator.

Responsible for deciding:

TAKEOFF
SEARCH
INVESTIGATE
RESCUE
RETURN_HOME
LAND
"""

from enum import Enum
import numpy as np


class MissionState(Enum):

    TAKEOFF = 0
    SEARCH = 1
    INVESTIGATE = 2
    RESCUE = 3
    RETURN_HOME = 4
    LAND = 5
    COMPLETE = 6


class DecisionEngine:

    def __init__(self,
                 home_position,
                 rescue_distance=0.35,
                 battery_return_level=20):

        self.state = MissionState.TAKEOFF

        self.home = np.array(home_position)

        self.current_target = None

        self.current_victim = None

        self.rescue_distance = rescue_distance

        self.battery_return_level = battery_return_level

    ##################################################################

    def distance(self, a, b):

        return np.linalg.norm(np.array(a) - np.array(b))

    ##################################################################

    def update(self,
               drone_position,
               planner_target,
               victims,
               battery_level):

        ##################################################################
        # TAKEOFF
        ##################################################################

        if self.state == MissionState.TAKEOFF:

            if drone_position[2] > 0.75:

                self.state = MissionState.SEARCH

            return planner_target

        ##################################################################
        # SEARCH
        ##################################################################

        if self.state == MissionState.SEARCH:

            if battery_level <= self.battery_return_level:

                self.state = MissionState.RETURN_HOME

                return self.home

            nearest = self.find_nearest_unrescued(
                drone_position,
                victims
            )

            if nearest is not None:

                self.current_victim = nearest

                self.state = MissionState.INVESTIGATE

                return nearest.position

            return planner_target

        ##################################################################
        # INVESTIGATE
        ##################################################################

        if self.state == MissionState.INVESTIGATE:

            if self.current_victim is None:

                self.state = MissionState.SEARCH

                return planner_target

            if self.distance(
                    drone_position,
                    self.current_victim.position
            ) < self.rescue_distance:

                self.state = MissionState.RESCUE

            return self.current_victim.position

        ##################################################################
        # RESCUE
        ##################################################################

        if self.state == MissionState.RESCUE:

            if self.current_victim is not None:

                self.current_victim.rescue()

            self.current_victim = None

            if battery_level <= self.battery_return_level:

                self.state = MissionState.RETURN_HOME

                return self.home

            self.state = MissionState.SEARCH

            return planner_target

        ##################################################################
        # RETURN HOME
        ##################################################################

        if self.state == MissionState.RETURN_HOME:

            if self.distance(
                    drone_position,
                    self.home
            ) < 0.3:

                self.state = MissionState.LAND

            return self.home

        ##################################################################
        # LAND
        ##################################################################

        if self.state == MissionState.LAND:

            target = self.home.copy()

            target[2] = 0.05

            if drone_position[2] < 0.1:

                self.state = MissionState.COMPLETE

            return target

        ##################################################################
        # COMPLETE
        ##################################################################

        return self.home

    ##################################################################

    def find_nearest_unrescued(
            self,
            drone_position,
            victims
    ):

        candidates = []

        for victim in victims:

            if victim.rescued:
                continue

            d = self.distance(
                drone_position,
                victim.position
            )

            candidates.append((d, victim))

        if len(candidates) == 0:
            return None

        candidates.sort(key=lambda x: x[0])

        return candidates[0][1]

    ##################################################################

    def mission_complete(self):

        return self.state == MissionState.COMPLETE

    ##################################################################

    def state_name(self):

        return self.state.name