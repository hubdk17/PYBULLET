"""
victim.py

Represents a rescue victim in the SAR simulation.
Yellow = waiting for rescue
Green = rescued
"""

import numpy as np
import pybullet as p


class Victim:
    """A rescue victim."""

    def __init__(self,
                 position,
                 pybullet_client,
                 radius=0.08):

        self.position = np.array(position, dtype=float)
        self.client = pybullet_client
        self.radius = radius
        self.rescued = False

        self.visual_shape = p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=radius,
            rgbaColor=[1, 1, 0, 1],
            physicsClientId=self.client
        )

        self.collision_shape = p.createCollisionShape(
            shapeType=p.GEOM_SPHERE,
            radius=radius,
            physicsClientId=self.client
        )

        self.body = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=self.collision_shape,
            baseVisualShapeIndex=self.visual_shape,
            basePosition=self.position.tolist(),
            physicsClientId=self.client
        )

    def rescue(self):
        """Marks the victim as rescued."""

        if self.rescued:
            return

        self.rescued = True

        p.changeVisualShape(
            self.body,
            -1,
            rgbaColor=[0, 1, 0, 1],
            physicsClientId=self.client
        )

    def reset(self):
        """Reset victim."""

        self.rescued = False

        p.changeVisualShape(
            self.body,
            -1,
            rgbaColor=[1, 1, 0, 1],
            physicsClientId=self.client
        )

    def distance_to(self, point):
        """Returns Euclidean distance to a point."""

        point = np.asarray(point)

        return np.linalg.norm(self.position - point)

    def is_detected(self,
                    drone_position,
                    detection_radius=0.45):
        """
        Returns True if the drone is close enough
        to detect this victim.
        """

        if self.rescued:
            return False

        return self.distance_to(drone_position) < detection_radius

    def draw_label(self):
        """
        Displays a text label above the victim.
        """

        text = "SAFE" if self.rescued else "SOS"

        color = [0, 1, 0] if self.rescued else [1, 0, 0]

        p.addUserDebugText(
            text=text,
            textPosition=self.position + np.array([0, 0, 0.18]),
            textColorRGB=color,
            lifeTime=0.05,
            physicsClientId=self.client
        )

    def __repr__(self):
        status = "Rescued" if self.rescued else "Waiting"

        return (
            f"Victim("
            f"position={self.position.tolist()}, "
            f"status={status})"
        )