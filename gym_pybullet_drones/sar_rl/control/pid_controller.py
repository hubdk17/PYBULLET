"""
PID Controller Wrapper
"""

import numpy as np

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl

from gym_pybullet_drones.sar_rl.config import DRONE_MODEL


class PIDController:

    def __init__(self):

        self.controller = DSLPIDControl(
            drone_model=DRONE_MODEL
        )

    #######################################################

    def compute(

        self,

        timestep,

        state,

        target_position,

        target_rpy=None

    ):

        if target_rpy is None:
            target_rpy = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        action, _, _ = self.controller.computeControlFromState(

            control_timestep=timestep,

            state=state,

            target_pos=target_position,

            target_rpy=target_rpy

        )

        return action