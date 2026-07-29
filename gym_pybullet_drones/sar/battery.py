"""
battery.py

Simple battery simulation for SAR missions.
"""

import numpy as np


class BatteryManager:

    def __init__(
        self,
        capacity=100.0,
        idle_drain=0.002,
        flight_drain=0.01,
        warning_level=40,
        critical_level=20
    ):

        self.capacity = capacity
        self.level = capacity

        self.idle_drain = idle_drain
        self.flight_drain = flight_drain

        self.warning_level = warning_level
        self.critical_level = critical_level

        self.previous_position = None

        self.distance = 0.0
        self.flight_time = 0.0

    def update(self, drone_position, dt):

        self.flight_time += dt

        if self.previous_position is None:
            self.previous_position = np.array(drone_position, dtype=float)
            return

        current = np.array(drone_position, dtype=float)

        d = np.linalg.norm(current - self.previous_position)

        self.distance += d

        self.previous_position = current

        drain = self.idle_drain + self.flight_drain * d

        self.level = max(0.0, self.level - drain)

    def battery_percent(self):
        return self.level

    def distance_travelled(self):
        return self.distance

    def time_elapsed(self):
        return self.flight_time

    def warning(self):
        return self.level <= self.warning_level

    def critical(self):
        return self.level <= self.critical_level

    def status(self):
        if self.critical():
            return "CRITICAL"
        if self.warning():
            return "WARNING"
        return "NORMAL"

    def reset(self):
        self.level = self.capacity
        self.distance = 0.0
        self.flight_time = 0.0
        self.previous_position = None