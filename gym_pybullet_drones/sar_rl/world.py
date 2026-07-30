"""
Creates the SAR world.
"""

import numpy as np
import pybullet as p
from gym_pybullet_drones.sar.victim import Victim


class World:

    def __init__(self, client):

        self.client = client
        self.victims = []
        self.world_ids = []
        self.ball_body_id = None

    ##################################################

    def build(self):

        print("[DEBUG] SAR world.build() starting")

        plane_id = p.loadURDF(
            "plane.urdf",
            physicsClientId=self.client
        )
        self.world_ids.append(plane_id)
        print(f"[DEBUG] Loaded plane id={plane_id}")

        box_ids = []
        box_ids.append(p.loadURDF(
            "cube.urdf",
            [1.0, 0.0, 0.5],
            useFixedBase=True,
            physicsClientId=self.client
        ))
        box_ids.append(p.loadURDF(
            "cube.urdf",
            [-1.0, 0.8, 0.5],
            useFixedBase=True,
            physicsClientId=self.client
        ))
        box_ids.append(p.loadURDF(
            "cube.urdf",
            [0.0, -1.2, 0.5],
            useFixedBase=True,
            physicsClientId=self.client
        ))
        self.world_ids.extend(box_ids)
        print(f"[DEBUG] Loaded {len(box_ids)} obstacles ids={box_ids}")

        ball_radius = 0.08
        self.ball_visual = p.createVisualShape(
            shapeType=p.GEOM_SPHERE,
            radius=ball_radius,
            rgbaColor=[1.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client
        )
        self.ball_collision = p.createCollisionShape(
            shapeType=p.GEOM_SPHERE,
            radius=ball_radius,
            physicsClientId=self.client
        )
        ball_start = np.array([0.5, -0.5, ball_radius], dtype=np.float32)
        self.ball_body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=self.ball_collision,
            baseVisualShapeIndex=self.ball_visual,
            basePosition=ball_start.tolist(),
            physicsClientId=self.client
        )
        self.world_ids.append(self.ball_body_id)
        print(f"[DEBUG] Loaded ball target id={self.ball_body_id} at {ball_start.tolist()}")

        victim_positions = [
            [1.2, 1.1, 0.05],
            [-1.0, 0.9, 0.05],
            [0.8, -1.2, 0.05]
        ]

        self.victims = [
            Victim(pos, self.client)
            for pos in victim_positions
        ]
        self.victim_body_ids = [victim.body for victim in self.victims]
        print(f"[DEBUG] Created {len(self.victims)} victims at {victim_positions}")

    ##################################################

    def get_victims(self):

        return self.victims

    ##################################################

    def get_target_body_ids(self):

        return [self.ball_body_id] if self.ball_body_id is not None else []

    ##################################################

    def get_target_positions(self):

        return [np.array([0.5, -0.5, 0.08], dtype=np.float32)] if self.ball_body_id is not None else []

    ##################################################

    def get_victim_body_ids(self):

        return self.victim_body_ids

    ##################################################

    def victim_positions(self):

        return [v.position for v in self.victims]