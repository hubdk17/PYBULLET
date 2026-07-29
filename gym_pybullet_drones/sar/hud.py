"""
hud.py

Advanced Heads-Up Display (HUD)
Stage 2

Displays:
- Mission State
- Victims
- Battery
- Coverage
- Planner Mode
- Flight Time
- Distance Travelled
"""

import pybullet as p


class HUD:

    def __init__(self):

        self.text_id = None

    ##################################################################

    def update(
        self,
        mission,
        drone_position
    ):

        if self.text_id is not None:

            p.removeUserDebugItem(self.text_id)

        message = (
            "========== SEARCH & RESCUE ==========\n"
            f"STATE       : {mission.state_name()}\n"
            f"VICTIMS     : {mission.rescued_count()}/{mission.total_victims()}\n"
            f"BATTERY     : {mission.battery_level():5.1f}%\n"
            f"COVERAGE    : {mission.coverage()*100:5.1f}%\n"
            f"PLANNER     : {mission.planner_mode()}\n"
            f"DISTANCE    : {mission.distance():6.2f} m\n"
            f"FLIGHT TIME : {mission.flight_time():6.1f} s"
        )

        self.text_id = p.addUserDebugText(

            text=message,

            textPosition=[
                drone_position[0],
                drone_position[1],
                drone_position[2] + 0.45
            ],

            textColorRGB=[0.0, 1.0, 1.0],

            textSize=1.4,

            lifeTime=0.05
        )