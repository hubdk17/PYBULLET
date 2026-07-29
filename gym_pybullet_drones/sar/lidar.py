"""
lidar.py
---------

Simple 2D LiDAR for PyBullet.

Features
--------
- 16 configurable rays
- 360° scan
- Distance measurements
- Ray visualization
"""

import numpy as np
import pybullet as p


class LiDAR:

    def __init__(
        self,
        max_distance=2.5,
        num_rays=16,
        height=0.35,
        visualize=True
    ):

        self.max_distance = max_distance
        self.num_rays = num_rays
        self.height = height
        self.visualize = visualize

        self.ray_ids = []

    ############################################################

    def scan(self, drone_position):

        x, y = drone_position[:2]

        origin = np.array([x, y, self.height])

        ray_from = []
        ray_to = []

        angles = np.linspace(
            0,
            2*np.pi,
            self.num_rays,
            endpoint=False
        )

        for angle in angles:

            direction = np.array([
                np.cos(angle),
                np.sin(angle),
                0
            ])

            ray_from.append(origin)

            ray_to.append(
                origin +
                direction * self.max_distance
            )

        results = p.rayTestBatch(
            ray_from,
            ray_to
        )

        distances = []

        ########################################################
        # Remove previous visualization
        ########################################################

        if self.visualize:

            for rid in self.ray_ids:
                p.removeUserDebugItem(rid)

            self.ray_ids.clear()

        ########################################################
        # Process rays
        ########################################################

        for i, hit in enumerate(results):

            hit_fraction = hit[2]

            dist = hit_fraction * self.max_distance

            distances.append(dist)

            if not self.visualize:
                continue

            if hit_fraction < 1.0:

                end = (
                    ray_from[i]
                    + (ray_to[i] - ray_from[i]) * hit_fraction
                )

                color = [1, 0, 0]      # obstacle

            else:

                end = ray_to[i]

                color = [0, 1, 0]      # free

            rid = p.addUserDebugLine(
                ray_from[i],
                end,
                color,
                lineWidth=2,
                lifeTime=0
            )

            self.ray_ids.append(rid)

        return np.asarray(distances)