import numpy as np
from gym_pybullet_drones.sar_rl.environment.gym_env import SARRLEnv

# Select the initial camera mode:
#   d -> drone view
#   t -> top view
#   s -> side view
camera_mode = "drone"

env = SARRLEnv(render_mode="human", camera_mode=camera_mode)

print("[INFO] Starting SAR-RL demo with camera_mode=", camera_mode)
print("[INFO] Press D, T, or S in the drone camera window to switch views.")

obs, info = env.reset()
found_target = False

for i in range(5000):

    if obs.get("target_detected", np.array([0.0], dtype=np.float32))[0] > 0.5:
        if not found_target:
            print("[INFO] Target detected, switching from exploration to target-seeking mode")
            found_target = True

        current_position = obs["position"]
        target_position = obs["target_position"]
        current_yaw = obs["attitude"][2]
        delta = target_position - current_position
        desired_heading = np.arctan2(delta[1], delta[0])
        yaw_error = ((desired_heading - current_yaw + np.pi) % (2 * np.pi)) - np.pi

        action = np.array([
            np.clip(np.tanh(delta[0] * 0.75), -1.0, 1.0),
            np.clip(np.tanh(delta[1] * 0.75), -1.0, 1.0),
            np.clip(np.tanh(delta[2] * 2.0), -0.8, 0.8),
            np.clip(yaw_error * 0.6, -1.0, 1.0)
        ], dtype=np.float32)
    else:
        action = np.array([
            np.random.uniform(-1.0, 1.0),
            np.random.uniform(-1.0, 1.0),
            np.random.uniform(-0.2, 0.2),
            np.random.uniform(-0.6, 0.6)
        ], dtype=np.float32)

    obs, reward, terminated, truncated, info = env.step(action)

    if i % 25 == 0:
        print(f"step={i} pos={obs['position']} vel={obs['velocity']} action={action}")

    env.render()

    if terminated or truncated:
        print("[WARN] Episode ended, resetting environment")
        obs, info = env.reset()

env.close()