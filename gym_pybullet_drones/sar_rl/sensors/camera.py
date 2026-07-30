"""
RGB Camera
"""

import math
import numpy as np
import pybullet as p

from gym_pybullet_drones.sar_rl.config import *


class DroneCamera:

    def __init__(self):

        self.width = IMAGE_WIDTH

        self.height = IMAGE_HEIGHT

    ##################################################

    def capture(self, position, rpy=None, mode="drone"):

        position = np.asarray(position, dtype=np.float32).reshape(3)
        eye = position + np.array([0.0, 0.0, 0.0], dtype=np.float32)
        target = position + np.array([1.0, 0.0, 0.0], dtype=np.float32)

        if mode == "drone" and rpy is not None:
            roll, pitch, yaw = float(rpy[0]), float(rpy[1]), float(rpy[2])
            forward = np.array([
                math.cos(yaw) * math.cos(pitch),
                math.sin(yaw) * math.cos(pitch),
                -math.sin(pitch)
            ], dtype=np.float32)
            eye = position + np.array([0.0, 0.0, 0.1], dtype=np.float32)
            target = position + forward
        elif mode == "top":
            eye = position + np.array([0.0, 0.0, 1.5], dtype=np.float32)
            target = position
        elif mode == "side":
            eye = position + np.array([-1.5, 0.0, 0.5], dtype=np.float32)
            target = position + np.array([0.0, 0.0, 0.5], dtype=np.float32)

        view = p.computeViewMatrix(

            cameraEyePosition=eye.tolist(),

            cameraTargetPosition=target.tolist(),

            cameraUpVector=[0,0,1]

        )

        projection = p.computeProjectionMatrixFOV(

            fov=90,

            aspect=self.width/self.height,

            nearVal=0.02,

            farVal=10

        )

        _,_,rgb,depth,seg = p.getCameraImage(

            self.width,

            self.height,

            view,

            projection,

            flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX

        )

        rgb = np.reshape(rgb, (self.height, self.width, 4))
        depth = np.reshape(depth, (self.height, self.width))
        seg = np.reshape(seg, (self.height, self.width))

        return rgb, depth, seg