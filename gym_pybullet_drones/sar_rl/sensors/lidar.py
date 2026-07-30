"""
LiDAR Sensor implemented using PyBullet ray casting.
"""

import math
import numpy as np
import pybullet as p

from gym_pybullet_drones.sar_rl.config import NUM_LIDAR, MAX_LIDAR_DISTANCE


class LidarSensor:

    def __init__(
        self,
        num_rays=NUM_LIDAR,
        max_distance=MAX_LIDAR_DISTANCE,
        height=0.15,
        visualize=False
    ):

        self.num_rays = num_rays
        self.max_distance = max_distance
        self.height = height
        self.visualize = visualize

        self.debug_lines = []

    ########################################################

    def _clear_debug(self):

        if not self.visualize:
            return

        for line in self.debug_lines:
            try:
                p.removeUserDebugItem(line)
            except Exception:
                pass

        self.debug_lines.clear()

    ########################################################

    def read(self, drone_position):

        position = np.asarray(drone_position, dtype=np.float32).reshape(3)

        origin = np.array([
            position[0],
            position[1],
            position[2] + self.height
        ])

        ray_from = []
        ray_to = []

        for i in range(self.num_rays):

            angle = 2.0 * math.pi * i / self.num_rays

            end = origin + np.array([
                self.max_distance * math.cos(angle),
                self.max_distance * math.sin(angle),
                0.0
            ])

            ray_from.append(origin.tolist())
            ray_to.append(end.tolist())

        results = p.rayTestBatch(ray_from, ray_to)

        distances = np.empty(self.num_rays, dtype=np.float32)

        self._clear_debug()

        for i, result in enumerate(results):

            hit_fraction = result[2]

            distances[i] = hit_fraction * self.max_distance

            if self.visualize:

                hit_position = np.array(ray_from[i]) + \
                    hit_fraction * (
                        np.array(ray_to[i]) - np.array(ray_from[i])
                    )

                line = p.addUserDebugLine(

                    ray_from[i],

                    hit_position.tolist(),

                    [1, 0, 0],

                    lineWidth=1,

                    lifeTime=0

                )

                self.debug_lines.append(line)

        return distances

    ########################################################

    def scan(self, drone_position):

        return self.read(drone_position)
