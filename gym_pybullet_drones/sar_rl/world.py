"""
Creates the SAR world.
"""

import pybullet as p
from gym_pybullet_drones.sar.victim import Victim


class World:

    def __init__(self, client):

        self.client = client
        self.victims = []
        self.world_ids = []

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

        victim_positions = [
            [1.2, 1.1, 0.05],
            [-1.0, 0.9, 0.05],
            [0.8, -1.2, 0.05]
        ]

        self.victims = [
            Victim(pos, self.client)
            for pos in victim_positions
        ]
        print(f"[DEBUG] Created {len(self.victims)} victims at {victim_positions}")

    ##################################################

    def get_victims(self):

        return self.victims

    ##################################################

    def victim_positions(self):

        return [v.position for v in self.victims]