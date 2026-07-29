"""
planner.py

Hybrid Search Planner

Stage 2
--------
- Lawn-mower global coverage
- Probability-map based local replanning
"""

import numpy as np


class LawnMowerPlanner:

    def __init__(
        self,
        xmin=-1.5,
        xmax=1.5,
        ymin=-1.5,
        ymax=1.5,
        spacing=0.5,
        altitude=0.8
    ):

        self.altitude = altitude

        self.waypoints = []

        self.current_index = 0

        self.dynamic_target = None

        self.use_dynamic = False

        self._generate_waypoints(
            xmin,
            xmax,
            ymin,
            ymax,
            spacing
        )

    ###############################################################

    def _generate_waypoints(
        self,
        xmin,
        xmax,
        ymin,
        ymax,
        spacing
    ):

        y = ymin

        left_to_right = True

        while y <= ymax + 1e-6:

            if left_to_right:

                xs = np.arange(
                    xmin,
                    xmax + spacing,
                    spacing
                )

            else:

                xs = np.arange(
                    xmax,
                    xmin - spacing,
                    -spacing
                )

            for x in xs:

                self.waypoints.append(

                    np.array(
                        [
                            x,
                            y,
                            self.altitude
                        ],
                        dtype=float
                    )
                )

            y += spacing

            left_to_right = not left_to_right

    ###############################################################

    def current_target(self):

        if self.use_dynamic and self.dynamic_target is not None:

            return self.dynamic_target

        return self.waypoints[self.current_index]

    ###############################################################

    def set_dynamic_target(
        self,
        target
    ):

        self.dynamic_target = np.asarray(target)

        self.use_dynamic = True

    ###############################################################

    def clear_dynamic_target(self):

        self.dynamic_target = None

        self.use_dynamic = False

    ###############################################################

    def update(
        self,
        drone_position,
        threshold=0.20
    ):

        target = self.current_target()

        if np.linalg.norm(
            drone_position - target
        ) < threshold:

            if self.use_dynamic:

                self.clear_dynamic_target()

            else:

                if self.current_index < len(self.waypoints)-1:

                    self.current_index += 1

        return self.current_target()

    ###############################################################

    def jump_to_probability_target(
        self,
        probability_map
    ):

        target = probability_map.best_world_position()

        target[2] = self.altitude

        self.set_dynamic_target(target)

    ###############################################################

    def reset(self):

        self.current_index = 0

        self.clear_dynamic_target()

    ###############################################################

    def finished(self):

        return self.current_index >= len(self.waypoints)-1

    ###############################################################

    def total_waypoints(self):

        return len(self.waypoints)

    ###############################################################

    def remaining_waypoints(self):

        return len(self.waypoints)-self.current_index-1

    ###############################################################

    def progress(self):

        return self.current_index / max(
            1,
            len(self.waypoints)-1
        )

    ###############################################################

    def __repr__(self):

        mode = "Dynamic" if self.use_dynamic else "LawnMower"

        return (
            f"Planner("
            f"{mode}, "
            f"Waypoint={self.current_index}/"
            f"{len(self.waypoints)}"
            f")"
        )