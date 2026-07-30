"""
simulation/simulator.py

Wrapper around CtrlAviary.
Responsible only for simulation.
"""

import numpy as np

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.sar_rl.config import *
from gym_pybullet_drones.sar_rl.control.pid_controller import PIDController


class Simulator:

    ##########################################################

    def __init__(self, gui=None, record=None, obstacles=None):

        gui = GUI if gui is None else bool(gui)
        record = RECORD if record is None else bool(record)
        obstacles = OBSTACLES if obstacles is None else bool(obstacles)

        self.env = CtrlAviary(
            drone_model=DRONE_MODEL,
            num_drones=1,
            initial_xyzs=np.array([START_POS]),
            initial_rpys=np.array([START_RPY]),
            physics=PHYSICS,
            pyb_freq=SIM_FREQ,
            ctrl_freq=CTRL_FREQ,
            gui=gui,
            record=record,
            obstacles=obstacles,
            user_debug_gui=False
        )

        self.pid = PIDController()

        # Motor RPM command for one drone
        self.action = np.zeros((1, 4), dtype=np.float32)

    ##########################################################

    def client(self):

        return self.env.getPyBulletClient()

    ##########################################################
    def reset(self):

        obs, info = self.env.reset()

        self.action.fill(0.0)

        return obs
    
    ##########################################################
    def apply_target(self, state, target_position, target_rpy=None):

        rpm = self.pid.compute(
            timestep=self.env.CTRL_TIMESTEP,
            state=state,
            target_position=target_position,
            target_rpy=target_rpy if target_rpy is not None else np.array([0.0, 0.0, 0.0], dtype=np.float32)
        )

        if DEBUG_SIMULATOR:
            print("Target:", target_position, "target_rpy:", target_rpy)
            print("RPM:", rpm)

        self.action[0] = rpm

    ##########################################################

    def drone_body_id(self):

        return int(self.env.getDroneIds()[0])
    
    ##########################################################

    def step(self):

        """
        Advance the simulation by one control step.
        """

        obs, reward, terminated, truncated, info = self.env.step(
            self.action
        )

        return obs, reward, terminated, truncated, info

    ##########################################################

    def render(self):

        self.env.render()

    ##########################################################

    def close(self):

        self.env.close()
