"""
Convert RL action -> target position
"""

import numpy as np

from gym_pybullet_drones.sar_rl.config import *

class ActionMapper:

    def __init__(self):

        pass

    #######################################################

    def map(

        self,

        action,

        current_position,

        current_rpy

    ):

        action = np.asarray(action, dtype=np.float32).flatten()
        if action.shape[0] != 4:
            raise ValueError(f"ActionMapper expects a 4-vector action, got shape {action.shape}")

        target = np.array(current_position, dtype=np.float32).copy()

        ###################################################
        # X movement
        ###################################################

        target[0] += action[0] * ACTION_SCALE_XY

        ###################################################
        # Y movement
        ###################################################

        target[1] += action[1] * ACTION_SCALE_XY

        ###################################################
        # Z movement
        ###################################################

        target[2] += action[2] * ACTION_SCALE_Z

        ###################################################
        # Yaw movement
        ###################################################

        target_yaw = current_rpy[2] + action[3] * ACTION_SCALE_YAW
        target_rpy = np.array([0.0, 0.0, target_yaw], dtype=np.float32)

        ###################################################
        # Keep altitude safe
        ###################################################

        target[2] = np.clip(

            target[2],

            0.25,

            2.5

        )

        if np.any(np.abs(action) > 1.0):
            print(f"[WARN] ActionMapper received action outside [-1,1]: {action}")
        if DEBUG_ACTION_MAPPER and np.linalg.norm(action) > 1e-3:
            print(f"[DEBUG] ActionMapper map action={action} current_position={current_position} current_rpy={current_rpy} target={target} target_rpy={target_rpy}")

        return target, target_rpy