"""
mission.py

Advanced Search and Rescue Mission Manager
Stage 2

Features
--------
- Probability Map
- Hybrid Planner
- Decision Engine
- Battery Manager
- Coverage Tracking
"""

import numpy as np

from .probability_map import ProbabilityMap
from .decision_engine import DecisionEngine
from .battery import BatteryManager


class MissionManager:

    def __init__(
        self,
        victims,
        planner,
        home_position,
        world_bounds=(-3, 3, -3, 3)
    ):

        self.victims = victims
        self.planner = planner

        self.home = np.array(home_position, dtype=float)

        xmin, xmax, ymin, ymax = world_bounds

        self.probability_map = ProbabilityMap(
            xmin,
            xmax,
            ymin,
            ymax,
            resolution=0.30
        )

        self.battery = BatteryManager()

        self.engine = DecisionEngine(
            home_position=self.home
        )

        self.dt = 1 / 240.0

    ##################################################################

    def update(self, drone_position):

        drone_position = np.asarray(drone_position)

        # -------------------------------------------------------------
        # Update battery
        # -------------------------------------------------------------

        self.battery.update(
            drone_position,
            self.dt
        )

        # -------------------------------------------------------------
        # Mark searched cell
        # -------------------------------------------------------------

        self.probability_map.visit(drone_position)

        # -------------------------------------------------------------
        # Detect victims
        # -------------------------------------------------------------

        victim_detected = False

        for victim in self.victims:

            if victim.rescued:
                continue

            if victim.is_detected(drone_position):

                victim_detected = True

                self.probability_map.mark_victim(
                    victim.position
                )

        # -------------------------------------------------------------
        # If probability spike exists,
        # temporarily leave lawn-mower path.
        # -------------------------------------------------------------

        if victim_detected and not self.planner.use_dynamic:

            self.planner.jump_to_probability_target(
                self.probability_map
            )

        # -------------------------------------------------------------
        # Planner
        # -------------------------------------------------------------

        planner_target = self.planner.update(
            drone_position
        )

        # -------------------------------------------------------------
        # Decision Engine
        # -------------------------------------------------------------

        target = self.engine.update(

            drone_position=drone_position,

            planner_target=planner_target,

            victims=self.victims,

            battery_level=self.battery.battery_percent()
        )

        # -------------------------------------------------------------
        # If mission finished or returning,
        # continue lawn-mower afterwards.
        # -------------------------------------------------------------

        if self.engine.state_name() in [
            "SEARCH",
            "TAKEOFF"
        ]:

            if self.planner.use_dynamic:

                self.planner.clear_dynamic_target()

        return target

    ##################################################################

    def mission_complete(self):

        return self.engine.mission_complete()

    ##################################################################

    def state_name(self):

        return self.engine.state_name()

    ##################################################################

    def rescued_count(self):

        return sum(v.rescued for v in self.victims)

    ##################################################################

    def total_victims(self):

        return len(self.victims)

    ##################################################################

    def coverage(self):

        return self.probability_map.coverage()

    ##################################################################

    def battery_level(self):

        return self.battery.battery_percent()

    ##################################################################

    def distance(self):

        return self.battery.distance_travelled()

    ##################################################################

    def flight_time(self):

        return self.battery.time_elapsed()

    ##################################################################

    def planner_mode(self):

        if self.planner.use_dynamic:
            return "Dynamic"

        return "LawnMower"

    ##################################################################

    def status_text(self):

        return (
            f"{self.engine.state_name()} | "
            f"Victims: {self.rescued_count()}/{self.total_victims()} | "
            f"Coverage: {100*self.coverage():.1f}% | "
            f"Battery: {self.battery_level():.1f}% | "
            f"Planner: {self.planner_mode()}"
        )
    ##################################################################

    def get_probability_map(self):

        return self.probability_map