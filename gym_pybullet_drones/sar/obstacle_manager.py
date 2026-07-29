"""
obstacle_manager.py

Creates obstacles for the SAR world.
"""

import pybullet as p
import pybullet_data


class ObstacleManager:

    def __init__(self):

        self.obstacles = []

    ############################################################

    def create_box(self, position, half_extents):

        col = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=half_extents
        )

        vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=[0.6, 0.6, 0.6, 1]
        )

        body = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=position
        )

        self.obstacles.append(body)

    ############################################################

    def create_cylinder(self, position, radius, height):

        col = p.createCollisionShape(
            p.GEOM_CYLINDER,
            radius=radius,
            height=height
        )

        vis = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=radius,
            length=height,
            rgbaColor=[0.4, 0.4, 0.4, 1]
        )

        body = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=position
        )

        self.obstacles.append(body)

    ############################################################

    def build_world(self):

        ############################
        # Boxes
        ############################

        self.create_box([0.8, 0.0, 0.25], [0.2,0.2,0.25])

        self.create_box([-0.8,0.4,0.25],[0.2,0.2,0.25])

        self.create_box([0.5,-0.9,0.25],[0.2,0.2,0.25])

        self.create_box([-1.0,-0.8,0.25],[0.2,0.2,0.25])

        self.create_box([1.1,1.0,0.25],[0.2,0.2,0.25])

        ############################
        # Walls
        ############################

        self.create_box(
            [0.0,0.7,0.4],
            [0.7,0.05,0.4]
        )

        self.create_box(
            [-0.5,-0.3,0.4],
            [0.05,0.8,0.4]
        )

        ############################
        # Cylinders
        ############################

        self.create_cylinder(
            [0.9,-0.5,0.3],
            0.15,
            0.6
        )

        self.create_cylinder(
            [-1.2,1.0,0.3],
            0.15,
            0.6
        )

        self.create_cylinder(
            [0.2,1.2,0.3],
            0.15,
            0.6
        )