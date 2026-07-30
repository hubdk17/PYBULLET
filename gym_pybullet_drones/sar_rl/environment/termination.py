"""
Episode Termination
"""

from gym_pybullet_drones.sar_rl.config import *


class Termination:

    def __init__(self):

        self.steps = 0

    ##################################################

    def reset(self):

        self.steps = 0

    ##################################################

    def check(

        self,

        observation,

        victim_found=False,

        collision=False

    ):

        self.steps += 1

        position = observation["position"]

        ##################################################
        # Maximum steps
        ##################################################

        if self.steps >= MAX_STEPS:

            return True

        ##################################################
        # Drone crashed
        ##################################################

        if position[2] < 0.05:

            return True

        ##################################################
        # Obstacle collision
        ##################################################

        if collision:

            return True

        ##################################################
        # Victim reached
        ##################################################

        if victim_found:

            return True

        return False
