"""
Search and Rescue Demo
----------------------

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
from gym_pybullet_drones.sar.obstacle_avoider import ObstacleAvoider
from gym_pybullet_drones.sar.probability_visualizer import ProbabilityVisualizer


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

    obstacles = ObstacleManager()

    obstacles.build_world()

    ####################################################################
    # Controller
    ####################################################################

    ctrl = DSLPIDControl(drone_model=drone)

    ####################################################################
    # Victims
    ####################################################################

    victims = [

        Victim(
            [1.2, 1.1, 0.05],
            PYB_CLIENT
        ),

        Victim(
            [-1.0, 0.9, 0.05],
            PYB_CLIENT
        ),

        Victim(
            [0.8, -1.2, 0.05],
            PYB_CLIENT
        )

    ]

    ####################################################################
    # Planner
    ####################################################################

    planner = LawnMowerPlanner(

        xmin=-1.5,
        xmax=1.5,

        ymin=-1.5,
        ymax=1.5,

        spacing=0.5,

        altitude=0.8

    )

    ####################################################################
    # Mission Manager
    ####################################################################

    mission = MissionManager(

        victims=victims,

        planner=planner,

        home_position=HOME

    )

    ####################################################################
    # Sensors + Camera + HUD
    ####################################################################

    camera = FollowCamera()

    lidar = LiDAR(
        num_rays=32,
        max_distance=2.5,
        visualize=True
    )

    avoider = ObstacleAvoider()

    probability_visualizer = ProbabilityVisualizer(
        mission.get_probability_map()
    )

    hud = HUD()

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

        ###############################################################
        # LiDAR scan
        ###############################################################

        lidar_distances = lidar.scan(drone_position)

        ###############################################################
        # Ask mission manager where to fly next
        ###############################################################

        mission_target = mission.update(drone_position)

        ###############################################################
        # Obstacle avoidance
        ###############################################################

        target = avoider.avoid(
            drone_position=drone_position,
            mission_target=mission_target,
            lidar_distances=lidar_distances
        )

        ###############################################################
        # PID Controller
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
        # Mission complete
        ###############################################################

        if mission.mission_complete():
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

    parser.add_argument(
        "--drone",
        default=DEFAULT_DRONES,
        type=DroneModel,
        choices=DroneModel
    )

    parser.add_argument(
        "--physics",
        default=DEFAULT_PHYSICS,
        type=Physics,
        choices=Physics
    )

    parser.add_argument(
        "--gui",
        default=DEFAULT_GUI,
        type=str2bool
    )

    parser.add_argument(
        "--record_video",
        default=DEFAULT_RECORD,
        type=str2bool
    )

    parser.add_argument(
        "--obstacles",
        default=DEFAULT_OBSTACLES,
        type=str2bool
    )

    parser.add_argument(
        "--simulation_freq_hz",
        default=DEFAULT_SIM_FREQ,
        type=int
    )

    parser.add_argument(
        "--control_freq_hz",
        default=DEFAULT_CTRL_FREQ,
        type=int
    )

    parser.add_argument(
        "--duration_sec",
        default=DEFAULT_DURATION,
        type=int
    )

    ARGS = parser.parse_args()

    run(**vars(ARGS))