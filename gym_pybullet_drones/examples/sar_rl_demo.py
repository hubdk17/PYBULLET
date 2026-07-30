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

for i in range(5000):

    if i < 40:
        action = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)  # strong climb
    elif i < 140:
        action = np.array([1.0, 0.0, 0.2, 0.3], dtype=np.float32)  # forward with yaw turn
    elif i < 260:
        angle = 0.12 * (i - 140)
        action = np.array([
            0.7 * np.cos(angle),
            0.7 * np.sin(angle),
            0.0,
            0.5
        ], dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)
    else:
        action = np.array([0.0, 0.0, 0.0, 0.5], dtype=np.float32)

    obs, reward, terminated, truncated, info = env.step(action)

    if i % 25 == 0:
        print(f"step={i} pos={obs['position']} vel={obs['velocity']} action={action}")

    env.render()

    if terminated or truncated:
        print("[WARN] Episode ended, resetting environment")
        obs, info = env.reset()

env.close()