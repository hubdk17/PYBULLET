"""
SAR Reinforcement Learning Environment
"""

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p
from gymnasium import spaces

from gym_pybullet_drones.sar_rl.config import (
    COLLISION_LIDAR_DISTANCE,
    MAX_LIDAR_DISTANCE,
    NUM_LIDAR,
    OCCUPANCY_PATCH_SIZE,
    OCCUPANCY_PRIOR,
    OCCUPANCY_RESOLUTION,
)
from gym_pybullet_drones.sar_rl.simulator import Simulator
from gym_pybullet_drones.sar_rl.world import World
from gym_pybullet_drones.sar_rl.sensors.observation import ObservationBuilder
from gym_pybullet_drones.sar_rl.environment.reward import RewardFunction
from gym_pybullet_drones.sar_rl.environment.termination import Termination
from gym_pybullet_drones.sar_rl.control.action_mapper import ActionMapper
from gym_pybullet_drones.sar_rl.mapping.occupancy_grid import OccupancyGrid


class SARRLEnv(gym.Env):

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        render_mode="human",
        camera_mode="drone",
        obstacle_config=None,
        observation_mode="full",
        enable_mapping=True,
        map_resolution=OCCUPANCY_RESOLUTION,
        map_patch_size=OCCUPANCY_PATCH_SIZE,
        include_camera=None,
        gui=None,
        simulator_obstacles=False,
    ):

        super().__init__()

        self.render_mode = render_mode
        self.camera_mode = camera_mode
        self.observation_mode = observation_mode
        self.enable_mapping = bool(enable_mapping)
        self.map_resolution = float(map_resolution)
        self.map_patch_size = int(map_patch_size)
        self.include_camera = observation_mode == "full" if include_camera is None else bool(include_camera)

        if self.observation_mode not in ("full", "rl"):
            raise ValueError("observation_mode must be 'full' or 'rl'")

        self.simulator = Simulator(gui=gui, obstacles=simulator_obstacles)

        self.world = World(self.simulator.client(), obstacle_config=obstacle_config)
        self.world.build()

        self.occupancy_grid = self._make_occupancy_grid() if self.enable_mapping else None
        self.last_mapping_stats = None

        self.observation_builder = ObservationBuilder(
            camera_mode=self.camera_mode,
            include_camera=self.include_camera
        )
        self.reward = RewardFunction()
        self.termination = Termination()
        self.action_mapper = ActionMapper()

        self.state = None
        self.camera_image = None
        self.camera_fig = None
        self.camera_ax = None
        self.camera_im = None
        self.target_detected = False
        self.detected_target_position = None

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(4,),
            dtype=np.float32
        )

        self.observation_space = self._build_observation_space()

    ##################################################

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.state = self.simulator.reset()
        self.world.forget_spawned_body_ids()
        self.world.reset_episode(seed=seed)

        self.reward.reset()
        self.termination.reset()
        if self.occupancy_grid is not None:
            self.occupancy_grid.reset()

        self.target_detected = False
        self.detected_target_position = None

        observation = self.observation_builder.build(self.state)
        self.camera_image = observation.get("camera")
        self._add_target_observation(observation)
        self._update_occupancy(observation)

        return self._format_observation(observation), self._build_info(False, 0.0)

    ##################################################

    def step(self, action):

        current_state = self.state[0]

        current_position = current_state[:3]
        current_rpy = current_state[7:10]

        target_position, target_rpy = self.action_mapper.map(
            action,
            current_position,
            current_rpy
        )

        self.simulator.apply_target(
            current_state,
            target_position,
            target_rpy
        )

        self.state, _, _, _, _ = self.simulator.step()

        observation = self.observation_builder.build(self.state)
        self.camera_image = observation.get("camera")
        self._detect_target(observation)

        self._add_target_observation(observation)
        mapping_stats = self._update_occupancy(observation)
        collision = self._check_collision(observation)

        victim_found = False

        reward = self.reward.compute(
            observation,
            collision,
            victim_found,
            mapping_stats=mapping_stats,
            action=action
        )

        terminated = self.termination.check(
            observation,
            victim_found,
            collision=collision
        )

        info = self._build_info(collision, reward)

        return self._format_observation(observation), reward, terminated, False, info

    ##################################################

    def _build_observation_space(self):

        if self.observation_mode == "rl":
            return spaces.Box(
                low=-10.0,
                high=10.0,
                shape=(self._rl_observation_dim(),),
                dtype=np.float32
            )

        space = {
            "position": spaces.Box(-10, 10, (3,), dtype=np.float32),
            "velocity": spaces.Box(-10, 10, (3,), dtype=np.float32),
            "attitude": spaces.Box(-10, 10, (3,), dtype=np.float32),
            "lidar": spaces.Box(0, MAX_LIDAR_DISTANCE, (NUM_LIDAR,), dtype=np.float32),
            "target_detected": spaces.Box(0.0, 1.0, (1,), dtype=np.float32),
            "target_position": spaces.Box(-10, 10, (3,), dtype=np.float32)
        }

        if self.include_camera:
            space["camera"] = spaces.Box(0, 255, (480, 640, 4), dtype=np.uint8)
            space["seg"] = spaces.Box(-1, 1000, (480, 640), dtype=np.int32)

        if self.occupancy_grid is not None:
            map_shape = (self.occupancy_grid.rows, self.occupancy_grid.cols)
            patch_shape = (self.map_patch_size, self.map_patch_size)
            space["occupancy_probability"] = spaces.Box(0.0, 1.0, map_shape, dtype=np.float32)
            space["occupancy_observed"] = spaces.Box(0.0, 1.0, map_shape, dtype=np.float32)
            space["local_occupancy_patch"] = spaces.Box(0.0, 1.0, patch_shape, dtype=np.float32)
            space["local_uncertainty_patch"] = spaces.Box(0.0, 1.0, patch_shape, dtype=np.float32)
            space["map_coverage"] = spaces.Box(0.0, 1.0, (1,), dtype=np.float32)
            space["map_uncertainty"] = spaces.Box(0.0, 1.0, (1,), dtype=np.float32)

        return spaces.Dict(space)

    ##################################################

    def _rl_observation_dim(self):

        patch_cells = self.map_patch_size * self.map_patch_size if self.enable_mapping else 0
        return 3 + 3 + 3 + NUM_LIDAR + patch_cells + patch_cells + 4

    ##################################################

    def _make_occupancy_grid(self):

        config = self.world.obstacle_config
        room_x = float(config.get("room_x", 3.0))
        room_y = float(config.get("room_y", 3.0))
        return OccupancyGrid(
            xmin=-room_x / 2.0,
            xmax=room_x / 2.0,
            ymin=-room_y / 2.0,
            ymax=room_y / 2.0,
            resolution=self.map_resolution,
            prior=OCCUPANCY_PRIOR,
        )

    ##################################################

    def _add_target_observation(self, observation):

        observation["target_detected"] = (
            np.array([1.0], dtype=np.float32)
            if self.target_detected
            else np.array([0.0], dtype=np.float32)
        )
        if self.detected_target_position is not None:
            observation["target_position"] = self.detected_target_position.astype(np.float32)
        else:
            targets = self.world.get_target_positions()
            observation["target_position"] = targets[0].astype(np.float32) if targets else np.zeros(3, dtype=np.float32)

    ##################################################

    def _update_occupancy(self, observation):

        if self.occupancy_grid is None:
            self.last_mapping_stats = None
            return None

        yaw = 0.0
        mapping_stats = self.occupancy_grid.update_from_lidar(
            observation["position"],
            observation["lidar"],
            max_distance=MAX_LIDAR_DISTANCE,
            ray_angle_offset=yaw,
        )
        observation["occupancy_probability"] = self.occupancy_grid.probability()
        observation["occupancy_observed"] = self.occupancy_grid.observed.astype(np.float32)
        observation["local_occupancy_patch"] = self.occupancy_grid.local_patch(
            observation["position"],
            size=self.map_patch_size,
            source="probability",
        )
        observation["local_uncertainty_patch"] = self.occupancy_grid.local_patch(
            observation["position"],
            size=self.map_patch_size,
            source="uncertainty",
        )
        observation["map_coverage"] = np.array([self.occupancy_grid.coverage()], dtype=np.float32)
        observation["map_uncertainty"] = np.array([self.occupancy_grid.mean_uncertainty()], dtype=np.float32)
        self.last_mapping_stats = mapping_stats
        return mapping_stats

    ##################################################

    def _check_collision(self, observation):

        lidar = np.asarray(observation.get("lidar", []), dtype=np.float32)
        if lidar.size and float(np.min(lidar)) <= COLLISION_LIDAR_DISTANCE:
            return True

        try:
            drone_id = self.simulator.drone_body_id()
            for obstacle_id in self.world.obstacle_ids:
                contacts = p.getContactPoints(
                    bodyA=drone_id,
                    bodyB=obstacle_id,
                    physicsClientId=self.simulator.client()
                )
                if len(contacts) > 0:
                    return True
        except Exception:
            return False

        return False

    ##################################################

    def _format_observation(self, observation):

        if self.observation_mode == "full":
            return observation

        config = self.world.obstacle_config
        half_x = max(float(config.get("room_x", 3.0)) / 2.0, 1e-6)
        half_y = max(float(config.get("room_y", 3.0)) / 2.0, 1e-6)

        position = np.asarray(observation["position"], dtype=np.float32)
        velocity = np.asarray(observation["velocity"], dtype=np.float32)
        attitude = np.asarray(observation["attitude"], dtype=np.float32)
        lidar = np.asarray(observation["lidar"], dtype=np.float32)

        state_features = np.array([
            np.clip(position[0] / half_x, -2.0, 2.0),
            np.clip(position[1] / half_y, -2.0, 2.0),
            np.clip(position[2] / 2.5, -2.0, 2.0),
            *np.clip(velocity / 5.0, -2.0, 2.0),
            *np.clip(attitude / np.pi, -2.0, 2.0),
        ], dtype=np.float32)
        lidar_features = np.clip(lidar / MAX_LIDAR_DISTANCE, 0.0, 1.0).astype(np.float32)

        if self.occupancy_grid is not None:
            occupancy_patch = observation["local_occupancy_patch"].astype(np.float32).reshape(-1)
            uncertainty_patch = observation["local_uncertainty_patch"].astype(np.float32).reshape(-1)
            visits = 0.0
            cell = self.occupancy_grid.world_to_grid(position[:2], clip=True)
            if cell is not None:
                visits = min(float(self.occupancy_grid.visits[cell]) / 10.0, 1.0)
            map_features = np.array([
                float(observation["map_coverage"][0]),
                float(observation["map_uncertainty"][0]),
                float(np.min(lidar_features)) if lidar_features.size else 1.0,
                visits,
            ], dtype=np.float32)
        else:
            occupancy_patch = np.zeros((0,), dtype=np.float32)
            uncertainty_patch = np.zeros((0,), dtype=np.float32)
            map_features = np.zeros((4,), dtype=np.float32)

        return np.concatenate([
            state_features,
            lidar_features,
            occupancy_patch,
            uncertainty_patch,
            map_features,
        ]).astype(np.float32)

    ##################################################

    def _build_info(self, collision, reward):

        info = {
            "collision": bool(collision),
            "reward": float(reward),
            "target_detected": bool(self.target_detected),
        }
        if self.occupancy_grid is not None:
            info["map_coverage"] = self.occupancy_grid.coverage()
            info["map_uncertainty"] = self.occupancy_grid.mean_uncertainty()
            info["mapping"] = self.last_mapping_stats.as_dict() if self.last_mapping_stats is not None else {}
        return info

    ##################################################

    def _detect_target(self, observation):

        if self.target_detected:
            return

        seg = observation.get("seg")
        if seg is None:
            return

        target_ids = self.world.get_target_body_ids()
        if len(target_ids) == 0:
            return

        seg_ids = np.asarray(seg, dtype=np.int32)
        seg_ids = np.bitwise_and(seg_ids, 0xFFFFFF)
        mask = np.isin(seg_ids, target_ids)

        if np.any(mask):
            detected_ids = np.unique(seg_ids[mask])
            detected_ids = [int(i) for i in detected_ids if int(i) in target_ids]
            if len(detected_ids) > 0:
                self.target_detected = True
                detected_id = detected_ids[0]
                target_positions = self.world.get_target_positions()
                target_index = target_ids.index(detected_id)
                self.detected_target_position = np.asarray(target_positions[target_index], dtype=np.float32)
                print(f"[INFO] Detected ball target object with body id={detected_id} at {self.detected_target_position}")

    ##################################################

    def set_camera_mode(self, camera_mode):

        self.camera_mode = camera_mode
        self.observation_builder.camera_mode = camera_mode
        print(f"[INFO] Camera mode switched to: {camera_mode}")

    ##################################################

    def _on_key_press(self, event):

        if event.key == "d":
            self.set_camera_mode("drone")
        elif event.key == "t":
            self.set_camera_mode("top")
        elif event.key == "s":
            self.set_camera_mode("side")

    ##################################################

    def render(self, mode="human"):

        self.simulator.render()

        if self.camera_image is None:
            return None

        if mode == "rgb_array" or self.render_mode == "rgb_array":
            return self.camera_image

        if self.render_mode == "human":
            if self.camera_fig is None:
                plt.ion()
                self.camera_fig, self.camera_ax = plt.subplots()
                self.camera_fig.canvas.mpl_connect("key_press_event", self._on_key_press)
                self.camera_im = self.camera_ax.imshow(self.camera_image)
                self.camera_ax.axis("off")
                try:
                    self.camera_fig.canvas.manager.set_window_title("Drone Camera View")
                except Exception:
                    pass
            else:
                self.camera_im.set_data(self.camera_image)

            self.camera_ax.set_title(f"Camera mode: {self.camera_mode}")
            self.camera_fig.canvas.draw_idle()
            plt.pause(0.001)

    ##################################################

    def close(self):

        self.simulator.close()
