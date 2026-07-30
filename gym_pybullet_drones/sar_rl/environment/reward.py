"""
Reward Function
"""

import numpy as np

from gym_pybullet_drones.sar_rl.config import *


class RewardFunction:

    def __init__(self):

        self.previous_position = None

    ########################################################

    def compute(

        self,

        observation,

        collision=False,

        victim_found=False,

        mapping_stats=None,

        action=None

    ):

        reward = PENALTY_TIME

        position = observation["position"]

        ####################################################
        # Exploration Reward
        ####################################################

        if self.previous_position is not None:

            movement = np.linalg.norm(

                position - self.previous_position

            )

            reward += movement * REWARD_EXPLORE

        self.previous_position = position.copy()

        ####################################################
        # Mapping and Active Exploration
        ####################################################

        if mapping_stats is not None:
            stats = mapping_stats.as_dict() if hasattr(mapping_stats, "as_dict") else dict(mapping_stats)
            reward += float(stats.get("newly_observed_cells", 0)) * REWARD_NEW_CELL
            reward += float(stats.get("coverage_delta", 0.0)) * REWARD_COVERAGE
            reward += float(stats.get("uncertainty_delta", 0.0)) * REWARD_UNCERTAINTY_REDUCTION

            repeat_visits = max(0, int(stats.get("current_cell_visits", 1)) - 1)
            reward += repeat_visits * PENALTY_REVISIT

        ####################################################
        # Obstacle Proximity
        ####################################################

        lidar = np.asarray(observation.get("lidar", []), dtype=np.float32)
        if lidar.size:
            min_lidar = float(np.min(lidar))
            if min_lidar < SAFE_LIDAR_DISTANCE:
                proximity = (SAFE_LIDAR_DISTANCE - min_lidar) / max(SAFE_LIDAR_DISTANCE, 1e-6)
                reward += proximity * PENALTY_PROXIMITY

        ####################################################
        # Control Efficiency
        ####################################################

        if action is not None:
            action_norm = float(np.linalg.norm(np.asarray(action, dtype=np.float32)))
            reward += action_norm * PENALTY_ACTION

        ####################################################
        # Collision
        ####################################################

        if collision:

            reward += PENALTY_COLLISION

        ####################################################
        # Victim
        ####################################################

        if victim_found:

            reward += REWARD_VICTIM

        return reward

    ########################################################

    def reset(self):

        self.previous_position = None
