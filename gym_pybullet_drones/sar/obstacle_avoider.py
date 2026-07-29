"""
obstacle_avoider.py
-------------------

Simple LiDAR-based local obstacle avoidance.

Input:
    Mission target
    Drone position
    LiDAR distances

Output:
    Safe temporary target
"""

import numpy as np


class ObstacleAvoider:

    def __init__(self):

        self.safe_distance = 0.60

        self.max_lidar_range = 2.5

    ##################################################################

    def avoid(
        self,
        drone_position,
        mission_target,
        lidar_distances
    ):

        drone_position = np.asarray(drone_position)
        mission_target = np.asarray(mission_target)

        ###############################################################
        # Default
        ###############################################################

        safe_target = mission_target.copy()

        ###############################################################
        # Closest obstacle
        ###############################################################

        closest = np.min(lidar_distances)

        if closest > self.safe_distance:

            return safe_target

        ###############################################################
        # Direction of obstacle
        ###############################################################

        obstacle_index = np.argmin(lidar_distances)

        angle = (
            obstacle_index
            * 2*np.pi
            / len(lidar_distances)
        )

        ###############################################################
        # Escape direction
        ###############################################################

        escape_angle = angle + np.pi

        escape = np.array([
            np.cos(escape_angle),
            np.sin(escape_angle),
            0
        ])

        ###############################################################
        # Temporary waypoint
        ###############################################################

        safe_target = drone_position + escape * 0.75

        safe_target[2] = mission_target[2]

        return safe_target