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

        victim_found=False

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