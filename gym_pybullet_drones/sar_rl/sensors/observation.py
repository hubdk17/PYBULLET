"""
Build RL Observation
"""

import numpy as np

from gym_pybullet_drones.sar_rl.sensors.lidar import LidarSensor
from gym_pybullet_drones.sar_rl.sensors.camera import DroneCamera


class ObservationBuilder:

    def __init__(self, camera_mode="drone", include_camera=True):

        self.lidar = LidarSensor()
        self.camera = DroneCamera()
        self.camera_mode = camera_mode
        self.include_camera = include_camera

    ##################################################

    def build(self, state):

        if state.ndim == 2:
            state = state[0]

        position = state[0:3].astype(np.float32)
        velocity = state[10:13].astype(np.float32)
        attitude = state[7:10].astype(np.float32)

        lidar = self.lidar.read(position)
        observation = {
            "position": position,
            "velocity": velocity,
            "attitude": attitude,
            "lidar": lidar.astype(np.float32),
        }

        if self.include_camera:
            camera_rgb, _, camera_seg = self.camera.capture(
                position,
                rpy=attitude,
                mode=self.camera_mode
            )
            observation["camera"] = np.asarray(camera_rgb, dtype=np.uint8)
            observation["seg"] = np.asarray(camera_seg, dtype=np.int32)

        return observation
