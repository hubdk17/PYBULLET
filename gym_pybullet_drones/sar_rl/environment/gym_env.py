"""
SAR Reinforcement Learning Environment
"""

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from gymnasium import spaces

from gym_pybullet_drones.sar_rl.simulator import Simulator
from gym_pybullet_drones.sar_rl.world import World
from gym_pybullet_drones.sar_rl.sensors.observation import ObservationBuilder
from gym_pybullet_drones.sar_rl.environment.reward import RewardFunction
from gym_pybullet_drones.sar_rl.environment.termination import Termination
from gym_pybullet_drones.sar_rl.control.action_mapper import ActionMapper


class SARRLEnv(gym.Env):

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, render_mode="human", camera_mode="drone"):

        super().__init__()

        self.render_mode = render_mode
        self.camera_mode = camera_mode

        self.simulator = Simulator()

        self.world = World(self.simulator.client())
        self.world.build()

        self.observation_builder = ObservationBuilder(camera_mode=self.camera_mode)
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

        self.observation_space = spaces.Dict({
            "position": spaces.Box(-10, 10, (3,), dtype=np.float32),
            "velocity": spaces.Box(-10, 10, (3,), dtype=np.float32),
            "attitude": spaces.Box(-10, 10, (3,), dtype=np.float32),
            "lidar": spaces.Box(0, 5, (32,), dtype=np.float32),
            "camera": spaces.Box(0, 255, (480, 640, 4), dtype=np.uint8),
            "seg": spaces.Box(-1, 1000, (480, 640), dtype=np.int32),
            "target_detected": spaces.Box(0.0, 1.0, (1,), dtype=np.float32),
            "target_position": spaces.Box(-10, 10, (3,), dtype=np.float32)
        })

    ##################################################

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.state = self.simulator.reset()

        self.reward.reset()
        self.termination.reset()

        self.target_detected = False
        self.detected_target_position = None

        observation = self.observation_builder.build(self.state)
        self.camera_image = observation.get("camera")
        observation["target_detected"] = np.array([0.0], dtype=np.float32)
        observation["target_position"] = np.zeros(3, dtype=np.float32)

        return observation, {}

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

        observation["target_detected"] = np.array([1.0], dtype=np.float32) if self.target_detected else np.array([0.0], dtype=np.float32)
        observation["target_position"] = self.detected_target_position.astype(np.float32) if self.detected_target_position is not None else np.zeros(3, dtype=np.float32)

        collision = False
        victim_found = False

        reward = self.reward.compute(
            observation,
            collision,
            victim_found
        )

        terminated = self.termination.check(
            observation,
            victim_found
        )

        return observation, reward, terminated, False, {}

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