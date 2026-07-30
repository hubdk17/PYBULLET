"""
Creates the SAR world.
"""

import numpy as np
import pybullet as p
from gym_pybullet_drones.sar.victim import Victim
from gym_pybullet_drones.sar_rl.config import DEBUG_WORLD, START_POS, ROOM_X, ROOM_Y
from gym_pybullet_drones.sar_rl.environment.generation import dense_obstacle_config


class World:

    def __init__(self, client, obstacle_config=None):

        self.client = client
        self.victims = []
        self.victim_body_ids = []
        self.world_ids = []
        self.obstacle_ids = []
        self.obstacle_records = []
        self.ball_body_id = None
        self.goal_position = np.array([0.5, -0.5, 0.08], dtype=np.float32)
        self.plane_id = None
        self._rng = np.random.default_rng()
        self.obstacle_config = obstacle_config or dense_obstacle_config()

    ##################################################

    def build(self):

        if DEBUG_WORLD:
            print("[DEBUG] SAR world.build() starting")

        self.plane_id = p.loadURDF(
            "plane.urdf",
            physicsClientId=self.client
        )
        self.world_ids.append(self.plane_id)
        if DEBUG_WORLD:
            print(f"[DEBUG] Loaded plane id={self.plane_id}")

        self.reset_episode()

    ##################################################

    def reset_episode(self, obstacle_config=None, goal_position=None, seed=None):

        if obstacle_config is not None:
            self.obstacle_config.update(obstacle_config)

        if seed is not None:
            self._rng = np.random.default_rng(seed)
        else:
            self._rng = np.random.default_rng()

        self._clear_dynamic_objects()
        self._clear_victims()
        self._spawn_victims()
        self._spawn_goal(goal_position)
        self._generate_obstacle_field()

        return self.goal_position.copy()

    ##################################################

    def forget_spawned_body_ids(self):

        self.victims.clear()
        self.victim_body_ids = []
        self.obstacle_ids.clear()
        self.obstacle_records.clear()
        self.ball_body_id = None

    ##################################################

    def _clear_dynamic_objects(self):

        for body_id in list(self.obstacle_ids):
            try:
                p.removeBody(body_id, physicsClientId=self.client)
            except Exception:
                pass

        if self.ball_body_id is not None:
            try:
                p.removeBody(self.ball_body_id, physicsClientId=self.client)
            except Exception:
                pass

        self.obstacle_ids.clear()
        self.obstacle_records.clear()
        self.ball_body_id = None

    ##################################################

    def _clear_victims(self):

        for victim in list(self.victims):
            try:
                p.removeBody(victim.body, physicsClientId=self.client)
            except Exception:
                pass

        self.victims.clear()
        self.victim_body_ids = []

    ##################################################

    def _spawn_victims(self):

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
        if DEBUG_WORLD:
            print(f"[DEBUG] Created {len(self.victims)} victims at {victim_positions}")

    ##################################################

    def _generate_obstacle_field(self):

        room_x = float(self.obstacle_config.get("room_x", ROOM_X))
        room_y = float(self.obstacle_config.get("room_y", ROOM_Y))
        count = int(self.obstacle_config.get("num_obstacles", 10))
        min_clearance = float(self.obstacle_config.get("min_clearance", 0.35))
        start_margin = float(self.obstacle_config.get("start_margin", 0.8))
        goal_margin = float(self.obstacle_config.get("goal_margin", 0.6))
        max_attempts = max(1, int(self.obstacle_config.get("max_attempts_per_obstacle", 100))) * max(1, count)
        obstacle_types = tuple(self.obstacle_config.get("obstacle_types", ("box", "cylinder", "wall")))

        start = np.asarray(START_POS[:2], dtype=np.float32)
        placed = 0
        attempts = 0

        while placed < count and attempts < max_attempts:
            attempts += 1
            obstacle_type = self._rng.choice(obstacle_types)
            x = self._rng.uniform(-room_x / 2.0 + 0.35, room_x / 2.0 - 0.35)
            y = self._rng.uniform(-room_y / 2.0 + 0.35, room_y / 2.0 - 0.35)
            pos = np.array([x, y, 0.0], dtype=np.float32)
            radius = 0.20

            if np.linalg.norm(pos[:2] - start) < start_margin:
                continue

            if np.linalg.norm(pos[:2] - self.goal_position[:2]) < goal_margin:
                continue

            dims = None
            if obstacle_type == "box":
                box_min = float(self.obstacle_config.get("box_min_size", 0.15))
                box_max = float(self.obstacle_config.get("box_max_size", 0.45))
                dims = [
                    self._rng.uniform(box_min, box_max),
                    self._rng.uniform(box_min, box_max),
                    self._rng.uniform(0.35, 0.8)
                ]
            elif obstacle_type == "cylinder":
                radius = self._rng.uniform(
                    float(self.obstacle_config.get("cylinder_min_radius", 0.12)),
                    float(self.obstacle_config.get("cylinder_max_radius", 0.22)),
                )
                dims = [radius, self._rng.uniform(0.4, 0.8)]
            else:
                wall_min = float(self.obstacle_config.get("wall_min_length", 0.35))
                wall_max = float(self.obstacle_config.get("wall_max_length", 0.8))
                dims = [
                    self._rng.uniform(wall_min, wall_max),
                    self._rng.uniform(0.08, 0.14),
                    self._rng.uniform(0.5, 0.85)
                ]

            if not self._inside_room(pos, dims, radius, room_x, room_y):
                continue

            if not self._obstacle_collision_free(pos, dims, radius, min_clearance):
                continue

            if obstacle_type == "box":
                body_id = self._spawn_box(pos, dims)
            elif obstacle_type == "cylinder":
                body_id = self._spawn_cylinder(pos, dims)
            else:
                body_id = self._spawn_wall(pos, dims)

            self.obstacle_ids.append(body_id)
            self.obstacle_records.append({
                "type": obstacle_type,
                "position": pos.copy(),
                "dims": np.asarray(dims, dtype=np.float32),
                "body_id": body_id,
            })
            placed += 1

        if DEBUG_WORLD:
            print(f"[DEBUG] Generated {len(self.obstacle_records)} random obstacles")

    ##################################################

    def _inside_room(self, pos, dims, radius, room_x, room_y):

        dims = np.asarray(dims, dtype=np.float32)
        if dims.size >= 3:
            half_x = float(dims[0]) / 2.0
            half_y = float(dims[1]) / 2.0
        else:
            half_x = float(radius)
            half_y = float(radius)

        return (
            -room_x / 2.0 <= float(pos[0]) - half_x and
            float(pos[0]) + half_x <= room_x / 2.0 and
            -room_y / 2.0 <= float(pos[1]) - half_y and
            float(pos[1]) + half_y <= room_y / 2.0
        )

    ##################################################

    def _obstacle_collision_free(self, pos, dims, radius, min_clearance):

        for obstacle in self.obstacle_records:
            prev_pos = obstacle["position"]
            prev_dims = obstacle["dims"]
            clearance = min_clearance + np.mean(prev_dims[:2]) * 0.5 + radius
            if np.linalg.norm(prev_pos[:2] - pos[:2]) < clearance:
                return False

        return True

    ##################################################

    def _spawn_box(self, pos, dims):

        visual = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[d / 2.0 for d in dims],
            rgbaColor=[0.3, 0.3, 0.3, 1.0],
            physicsClientId=self.client
        )
        collision = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[d / 2.0 for d in dims],
            physicsClientId=self.client
        )
        body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=[pos[0], pos[1], dims[2] / 2.0],
            physicsClientId=self.client
        )
        return body_id

    ##################################################

    def _spawn_cylinder(self, pos, dims):

        radius = float(dims[0])
        height = float(dims[1])
        visual = p.createVisualShape(
            shapeType=p.GEOM_CYLINDER,
            radius=radius,
            length=height,
            rgbaColor=[0.6, 0.2, 0.2, 1.0],
            physicsClientId=self.client
        )
        collision = p.createCollisionShape(
            shapeType=p.GEOM_CYLINDER,
            radius=radius,
            height=height,
            physicsClientId=self.client
        )
        body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=[pos[0], pos[1], height / 2.0],
            physicsClientId=self.client
        )
        return body_id

    ##################################################

    def _spawn_wall(self, pos, dims):

        visual = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[d / 2.0 for d in dims],
            rgbaColor=[0.25, 0.25, 0.65, 1.0],
            physicsClientId=self.client
        )
        collision = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[d / 2.0 for d in dims],
            physicsClientId=self.client
        )
        body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=[pos[0], pos[1], dims[2] / 2.0],
            physicsClientId=self.client
        )
        return body_id

    ##################################################

    def _spawn_goal(self, goal_position=None):

        room_x = float(self.obstacle_config.get("room_x", ROOM_X))
        room_y = float(self.obstacle_config.get("room_y", ROOM_Y))
        start_margin = float(self.obstacle_config.get("start_margin", 0.8))
        goal_margin = float(self.obstacle_config.get("goal_margin", 0.6))

        if goal_position is None:
            for _ in range(1000):
                target_x = self._rng.uniform(-room_x / 2.0 + 0.5, room_x / 2.0 - 0.5)
                target_y = self._rng.uniform(-room_y / 2.0 + 0.5, room_y / 2.0 - 0.5)
                goal_position = np.array([target_x, target_y, 0.08], dtype=np.float32)

                if np.linalg.norm(goal_position[:2] - np.asarray(START_POS[:2], dtype=np.float32)) < start_margin:
                    continue

                if any(np.linalg.norm(goal_position[:2] - np.asarray(o["position"][:2], dtype=np.float32)) < goal_margin for o in self.obstacle_records):
                    continue

                break
            else:
                goal_position = np.array([0.8, -0.8, 0.08], dtype=np.float32)
        else:
            goal_position = np.asarray(goal_position, dtype=np.float32).reshape(3)

        self.goal_position = goal_position.copy()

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
        self.ball_body_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=self.ball_collision,
            baseVisualShapeIndex=self.ball_visual,
            basePosition=goal_position.tolist(),
            physicsClientId=self.client
        )
        if DEBUG_WORLD:
            print(f"[DEBUG] Spawned goal ball at {self.goal_position.tolist()}")

    ##################################################

    def get_victims(self):

        return self.victims

    ##################################################

    def get_target_body_ids(self):

        return [self.ball_body_id] if self.ball_body_id is not None else []

    ##################################################

    def get_target_positions(self):

        return [self.goal_position.copy()] if self.ball_body_id is not None else []

    ##################################################

    def get_victim_body_ids(self):

        return self.victim_body_ids

    ##################################################

    def get_obstacles(self):

        return self.obstacle_records

    ##################################################

    def victim_positions(self):

        return [v.position for v in self.victims]
