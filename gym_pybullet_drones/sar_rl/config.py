"""
Global configuration for SAR-RL
"""

from gym_pybullet_drones.utils.enums import DroneModel, Physics

# --------------------------------------------------
# Simulation
# --------------------------------------------------

DRONE_MODEL = DroneModel.CF2X
PHYSICS = Physics.PYB

GUI = True
RECORD = False
OBSTACLES = True
DEBUG_SIMULATOR = False
DEBUG_WORLD = False

SIM_FREQ = 240
CTRL_FREQ = 48

EPISODE_TIME = 60          # seconds
MAX_STEPS = EPISODE_TIME * CTRL_FREQ

# --------------------------------------------------
# Drone
# --------------------------------------------------

START_POS = [0.0, 0.0, 0.8]
START_RPY = [0.0, 0.0, 0.0]

TARGET_ALTITUDE = 0.8

# --------------------------------------------------
# Room
# --------------------------------------------------

ROOM_X = 3.0
ROOM_Y = 3.0

# --------------------------------------------------
# LiDAR
# --------------------------------------------------

NUM_LIDAR = 32
MAX_LIDAR_DISTANCE = 3.0

# --------------------------------------------------
# Occupancy Mapping
# --------------------------------------------------

OCCUPANCY_PRIOR = 0.5
OCCUPANCY_RESOLUTION = 0.15
OCCUPANCY_PATCH_SIZE = 15

# --------------------------------------------------
# Camera
# --------------------------------------------------

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

# --------------------------------------------------
# RL

ACTION_SCALE_XY = 0.50
ACTION_SCALE_Z = 0.25
ACTION_SCALE_YAW = 15

DEBUG_ACTION_MAPPER = False

# --------------------------------------------------
# Rewards

REWARD_VICTIM = 100

REWARD_EXPLORE = 2
REWARD_NEW_CELL = 0.08
REWARD_COVERAGE = 20.0
REWARD_UNCERTAINTY_REDUCTION = 12.0

PENALTY_COLLISION = -20
PENALTY_REVISIT = -0.04
PENALTY_PROXIMITY = -0.25
PENALTY_ACTION = -0.01
SAFE_LIDAR_DISTANCE = 0.35
COLLISION_LIDAR_DISTANCE = 0.12

PENALTY_TIME = -0.02
