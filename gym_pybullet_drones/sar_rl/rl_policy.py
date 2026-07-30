"""PPO-compatible policy training entry points for SAR-RL exploration."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gym_pybullet_drones.sar_rl.config import MAX_STEPS
from gym_pybullet_drones.sar_rl.environment.generation import dense_obstacle_config
from gym_pybullet_drones.sar_rl.environment.gym_env import SARRLEnv
from gym_pybullet_drones.sar_rl.logging.episode_logger import EpisodeLogger
from gym_pybullet_drones.sar_rl.visualization.mapping_visualizer import save_exploration_summary


def make_exploration_env(seed=0, obstacle_config=None):
    env = SARRLEnv(
        render_mode="rgb_array",
        camera_mode="top",
        obstacle_config=obstacle_config or dense_obstacle_config(),
        observation_mode="rl",
        enable_mapping=True,
        include_camera=False,
        gui=False,
    )
    env.reset(seed=seed)
    return env


def train_exploration_ppo(
    total_timesteps=50_000,
    output_dir="results/sar_rl_mapping",
    seed=0,
    obstacle_config=None,
    eval_episodes=3,
):
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
    except Exception as exc:
        raise RuntimeError(
            "Stable-Baselines3/PyTorch could not be imported. Install the dependencies and ensure "
            "the local security policy allows PyTorch DLLs to load."
        ) from exc

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = obstacle_config or dense_obstacle_config()

    env = Monitor(make_exploration_env(seed=seed, obstacle_config=config))
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        seed=seed,
        tensorboard_log=str(output / "tensorboard"),
    )
    model.learn(total_timesteps=int(total_timesteps))

    model_path = output / "ppo_exploration_policy"
    model.save(str(model_path))
    env.close()

    evaluation_paths = evaluate_policy(
        model,
        output_dir=output,
        seed=seed + 10_000,
        obstacle_config=config,
        episodes=eval_episodes,
    )

    return {
        "policy": str(model_path) + ".zip",
        "evaluations": evaluation_paths,
    }


def evaluate_policy(model, output_dir, seed=0, obstacle_config=None, episodes=3):
    output = Path(output_dir)
    paths = []

    for episode in range(int(episodes)):
        env = make_exploration_env(seed=seed + episode, obstacle_config=obstacle_config)
        obs, _ = env.reset(seed=seed + episode)
        logger = EpisodeLogger()

        for step in range(MAX_STEPS):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            position = np.asarray(env.state[0][:3], dtype=np.float32)
            logger.record(
                step=step,
                position=position,
                reward=reward,
                collision=info.get("collision", False),
                coverage=info.get("map_coverage"),
                uncertainty=info.get("map_uncertainty"),
            )
            if terminated or truncated:
                break

        prefix = f"eval_{episode:02d}"
        saved = logger.save(output, prefix=prefix)
        figure_path = save_exploration_summary(
            output,
            env.world,
            env.occupancy_grid,
            logger.trajectory,
            logger.rewards,
            logger.collision_locations,
            logger.coverage,
            prefix=prefix,
        )
        if env.occupancy_grid is not None:
            map_path = output / f"{prefix}_occupancy_map.npz"
            env.occupancy_grid.save_npz(map_path)
            saved["occupancy_map"] = str(map_path)
        saved["summary_plot"] = figure_path
        paths.append(saved)
        env.close()

    return paths


def _parse_args():
    parser = argparse.ArgumentParser(description="Train PPO for SAR-RL exploration and occupancy mapping.")
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--output-dir", default="results/sar_rl_mapping")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=3)
    parser.add_argument("--num-obstacles", type=int, default=24)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    result = train_exploration_ppo(
        total_timesteps=args.timesteps,
        output_dir=args.output_dir,
        seed=args.seed,
        obstacle_config=dense_obstacle_config(num_obstacles=args.num_obstacles),
        eval_episodes=args.eval_episodes,
    )
    print(result)
