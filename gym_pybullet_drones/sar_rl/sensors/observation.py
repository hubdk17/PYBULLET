"""
Build RL Observation
"""

import numpy as np

from gym_pybullet_drones.sar_rl.sensors.lidar import LidarSensor
from gym_pybullet_drones.sar_rl.sensors.camera import DroneCamera


class ObservationBuilder:

    def __init__(self, camera_mode="drone"):

        self.lidar = LidarSensor()
        self.camera = DroneCamera()
        self.camera_mode = camera_mode

    ##################################################

    def build(self, state):

        if state.ndim == 2:
            state = state[0]

        position = state[0:3].astype(np.float32)
        velocity = state[10:13].astype(np.float32)
        attitude = state[7:10].astype(np.float32)

        lidar = self.lidar.read(position)
        camera_rgb, _, camera_seg = self.camera.capture(
            position,
            rpy=attitude,
            mode=self.camera_mode
        )

        return {
            "position": position,
            "velocity": velocity,
            "attitude": attitude,
            "lidar": lidar.astype(np.float32),
            "camera": np.asarray(camera_rgb, dtype=np.uint8),
            "seg": np.asarray(camera_seg, dtype=np.int32)
        }