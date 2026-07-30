"""
Search and Rescue Demo
----------------------
Orchestrator only. Every decision (where to fly, whether that's safe,
what mission phase we're in) is made by the pipeline modules in
gym_pybullet_drones/sar/{evidence_collector,decision_engine,
mission_reasoner,safety_manager,navigator}.py. This file:

  1. builds a MissionContext each tick from sensors,
  2. hands it to the pipeline,
  3. hands the pipeline's target_position to the PID controller,
  4. drives the existing visualization/HUD/camera modules.

It intentionally does NOT contain obstacle avoidance, waypoint,
mission, or exploration logic -- those live in the pipeline.

Run with:

python -m gym_pybullet_drones.examples.sar_demo
"""
import pybullet as p
import time
import argparse
import numpy as np

from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.utils import sync, str2bool

from gym_pybullet_drones.sar.victim import Victim
from gym_pybullet_drones.sar.planner import LawnMowerPlanner
from gym_pybullet_drones.sar.mission import MissionManager
from gym_pybullet_drones.sar.camera import FollowCamera
from gym_pybullet_drones.sar.hud import HUD
from gym_pybullet_drones.sar.lidar import LiDAR
from gym_pybullet_drones.sar.obstacle_manager import ObstacleManager
from gym_pybullet_drones.sar.probability_visualizer import ProbabilityVisualizer

from gym_pybullet_drones.sar.context import MissionContext
from gym_pybullet_drones.sar.pipeline import SARPipeline


################################################################################
# Defaults
################################################################################

DEFAULT_DRONES = DroneModel("cf2x")
DEFAULT_PHYSICS = Physics("pyb")

DEFAULT_GUI = True
DEFAULT_RECORD = False
DEFAULT_OBSTACLES = True

DEFAULT_SIM_FREQ = 240
DEFAULT_CTRL_FREQ = 48

DEFAULT_DURATION = 180

# Placeholder battery model: linear drain over an assumed max flight
# time. Replace with a real power model if/when one exists -- nothing
# else in the pipeline needs to change, it only reads `context.battery`.
ASSUMED_MAX_FLIGHT_SECONDS = 600.0

# Detection radius used to flag "victim_detected" for the MissionReasoner.
# Swap for the camera module's own detection logic once exposed.
VICTIM_DETECTION_RADIUS = 0.35


################################################################################
# Helpers
################################################################################

def _lidar_ray_directions(lidar, num_rays: int) -> np.ndarray:
    """Best-effort recovery of each LiDAR ray's world-frame bearing.

    Assumption flagged: the current LiDAR class (not included in the
    uploaded files) wasn't shown to expose per-ray angles, so this falls
    back to assuming rays are evenly spaced around the drone if no
    `ray_angles` attribute exists. If your LiDAR class does expose the
    real bearings, this will use them automatically.
    """
    if hasattr(lidar, "ray_angles"):
        return np.asarray(lidar.ray_angles)
    return np.linspace(0, 2 * np.pi, num_rays, endpoint=False)


def _estimate_battery(elapsed_sec: float) -> float:
    return float(np.clip(1.0 - elapsed_sec / ASSUMED_MAX_FLIGHT_SECONDS, 0.0, 1.0))


def _victim_detected(drone_position: np.ndarray, victim_positions) -> bool:
    for pos in victim_positions:
        if np.linalg.norm(drone_position[:2] - np.asarray(pos)[:2]) <= VICTIM_DETECTION_RADIUS:
            return True
    return False


################################################################################
# Main Simulation
################################################################################

def run(
    drone=DEFAULT_DRONES,
    physics=DEFAULT_PHYSICS,
    gui=DEFAULT_GUI,
    record_video=DEFAULT_RECORD,
    obstacles=DEFAULT_OBSTACLES,
    simulation_freq_hz=DEFAULT_SIM_FREQ,
    control_freq_hz=DEFAULT_CTRL_FREQ,
    duration_sec=DEFAULT_DURATION
):

    HOME = np.array([0.0, 0.0, 0.8])

    INIT_XYZS = np.array([[0.0, 0.0, 0.8]])
    INIT_RPYS = np.array([[0.0, 0.0, 0.0]])

    ####################################################################
    # Environment
    ####################################################################

    env = CtrlAviary(
        drone_model=drone,
        num_drones=1,
        initial_xyzs=INIT_XYZS,
        initial_rpys=INIT_RPYS,
        physics=physics,
        neighbourhood_radius=10,
        pyb_freq=simulation_freq_hz,
        ctrl_freq=control_freq_hz,
        gui=gui,
        record=record_video,
        obstacles=obstacles,
        user_debug_gui=False
    )

    PYB_CLIENT = env.getPyBulletClient()

    ###############################################################
    # Obstacles
    ###############################################################

    obstacle_manager = ObstacleManager()
    obstacle_manager.build_world()

    ####################################################################
    # Controller
    ####################################################################

    ctrl = DSLPIDControl(drone_model=drone)

    ####################################################################
    # Victims
    ####################################################################

    victim_positions = [
        [1.2, 1.1, 0.05],
        [-1.0, 0.9, 0.05],
        [0.8, -1.2, 0.05],
    ]

    victims = [Victim(pos, PYB_CLIENT) for pos in victim_positions]

    ####################################################################
    # Planner + Mission Manager (strategic layer -- proposes evidence,
    # never drives the drone directly; see EvidenceCollector)
    ####################################################################

    planner = LawnMowerPlanner(
        xmin=-1.5, xmax=1.5,
        ymin=-1.5, ymax=1.5,
        spacing=0.5,
        altitude=0.8,
    )

    mission = MissionManager(
        victims=victims,
        planner=planner,
        home_position=HOME,
    )

    ####################################################################
    # Sensors + Camera + HUD
    ####################################################################

    camera = FollowCamera()

    NUM_LIDAR_RAYS = 32
    lidar = LiDAR(
        num_rays=NUM_LIDAR_RAYS,
        max_distance=2.5,
        visualize=True
    )
    lidar_directions = _lidar_ray_directions(lidar, NUM_LIDAR_RAYS)

    probability_visualizer = ProbabilityVisualizer(
        mission.get_probability_map()
    )

    hud = HUD()

    ####################################################################
    # Decision pipeline (Evidence -> Decision Engine -> Mission Reasoner
    # -> Safety Manager -> Navigator). This replaces the old ObstacleAvoider
    # + direct MissionManager.update() waypoint following.
    ####################################################################

    pipeline = SARPipeline(
        mission=mission,
        home_position=HOME,
        planner=planner,
    )

    ####################################################################
    # Initial action
    ####################################################################

    action = np.zeros((1, 4))

    START = time.time()

    print("\n========== SEARCH & RESCUE ==========")
    print("Mission Started")
    print("Victims:", len(victims))
    print("=====================================\n")

    ####################################################################
    # Main Loop
    ####################################################################

    for i in range(int(duration_sec * env.CTRL_FREQ)):

        obs, reward, terminated, truncated, info = env.step(action)

        state = obs[0]
        drone_position = state[0:3]
        drone_velocity = state[10:13] if len(state) >= 13 else np.zeros(3)
        drone_attitude = state[7:10] if len(state) >= 10 else np.zeros(3)

        ###############################################################
        # Perception: sensors -> MissionContext
        # (No decision logic here -- just reading sensors into one object.)
        ###############################################################

        lidar_distances = lidar.scan(drone_position)
        elapsed = time.time() - START

        context = MissionContext(
            position=np.asarray(drone_position, dtype=float),
            velocity=np.asarray(drone_velocity, dtype=float),
            attitude=np.asarray(drone_attitude, dtype=float),
            lidar=np.asarray(lidar_distances),
            lidar_directions=lidar_directions,
            camera={
                "visible_cells": 0,
                "victims": sum(1 for pos in victim_positions
                               if np.linalg.norm(drone_position[:2] - np.asarray(pos)[:2]) <= VICTIM_DETECTION_RADIUS),
                "coverage": 0.0,
            },
            battery=_estimate_battery(elapsed),
        )
        context.scratch["victim_detected"] = _victim_detected(drone_position, victim_positions)
        context.scratch["mission_complete"] = mission.mission_complete()

        ###############################################################
        # Decision pipeline: Evidence -> Decision Engine -> Mission
        # Reasoner -> Safety Manager -> Navigator -> target_position
        ###############################################################

        target = pipeline.step(context)

        ###############################################################
        # PID Controller (knows nothing about mission/LiDAR/camera/evidence)
        ###############################################################

        action[0, :], _, _ = ctrl.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP,
            state=state,
            target_pos=target,
            target_rpy=np.array([0.0, 0.0, 0.0])
        )

        ###############################################################
        # Camera Controls
        ###############################################################

        keys = p.getKeyboardEvents()

        if ord('1') in keys and keys[ord('1')] & p.KEY_WAS_TRIGGERED:
            camera.mode = 0
            print("Follow View")

        if ord('2') in keys and keys[ord('2')] & p.KEY_WAS_TRIGGERED:
            camera.mode = 1
            print("Top View")

        if ord('3') in keys and keys[ord('3')] & p.KEY_WAS_TRIGGERED:
            camera.mode = 2
            print("Side View")

        if ord('4') in keys and keys[ord('4')] & p.KEY_WAS_TRIGGERED:
            camera.mode = 3
            print("Isometric View")

        if ord('5') in keys and keys[ord('5')] & p.KEY_WAS_TRIGGERED:
            camera.mode = 4
            print("Front View")

        if gui:
            camera.update(drone_position)

        ###############################################################
        # HUD
        ###############################################################

        hud.update(
            mission,
            drone_position
        )

        ###############################################################
        # Probability Visualization
        ###############################################################

        probability_visualizer.update()

        ###############################################################
        # Draw victim labels
        ###############################################################

        for victim in victims:
            victim.draw_label()

        ###############################################################
        # Render
        ###############################################################

        env.render()

        ###############################################################
        # Mission complete (MissionReasoner has already driven the phase
        # to LAND by this point if battery/completion triggered it --
        # this just ends the sim loop once it's actually down).
        ###############################################################

        if mission.mission_complete() and drone_position[2] < 0.1:
            print("Mission Complete")
            break

        ###############################################################
        # Keep real-time speed
        ###############################################################

        if gui:
            sync(
                i,
                START,
                env.CTRL_TIMESTEP
            )

    ####################################################################
    # Shutdown
    ####################################################################

    env.close()


################################################################################
# Main
################################################################################

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Search and Rescue Demo"
    )

    parser.add_argument("--drone", default=DEFAULT_DRONES, type=DroneModel, choices=DroneModel)
    parser.add_argument("--physics", default=DEFAULT_PHYSICS, type=Physics, choices=Physics)
    parser.add_argument("--gui", default=DEFAULT_GUI, type=str2bool)
    parser.add_argument("--record_video", default=DEFAULT_RECORD, type=str2bool)
    parser.add_argument("--obstacles", default=DEFAULT_OBSTACLES, type=str2bool)
    parser.add_argument("--simulation_freq_hz", default=DEFAULT_SIM_FREQ, type=int)
    parser.add_argument("--control_freq_hz", default=DEFAULT_CTRL_FREQ, type=int)
    parser.add_argument("--duration_sec", default=DEFAULT_DURATION, type=int)

    ARGS = parser.parse_args()

    run(**vars(ARGS))
