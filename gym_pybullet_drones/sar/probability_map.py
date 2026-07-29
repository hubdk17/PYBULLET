"""
probability_map.py
------------------

Maintains a probabilistic belief map of where victims may exist.

The map is updated whenever:
    - Drone visits a cell
    - Victim is detected
    - Search progresses

Used by:
    planner.py
    mission.py
"""

import numpy as np


class ProbabilityMap:

    def __init__(
        self,
        xmin,
        xmax,
        ymin,
        ymax,
        resolution=0.25
    ):

        self.xmin = xmin
        self.xmax = xmax
        self.ymin = ymin
        self.ymax = ymax

        self.resolution = resolution

        self.cols = int(np.ceil((xmax - xmin) / resolution))
        self.rows = int(np.ceil((ymax - ymin) / resolution))

        # Initial belief (uniform)
        self.grid = np.ones((self.rows, self.cols), dtype=np.float32)

        # Track searched cells
        self.visited = np.zeros((self.rows, self.cols), dtype=bool)

        self.normalize()

    ####################################################################

    def normalize(self):

        s = np.sum(self.grid)

        if s > 0:
            self.grid /= s

    ####################################################################

    def world_to_grid(self, pos):

        x = pos[0]
        y = pos[1]

        col = int((x - self.xmin) / self.resolution)
        row = int((y - self.ymin) / self.resolution)

        row = np.clip(row, 0, self.rows - 1)
        col = np.clip(col, 0, self.cols - 1)

        return row, col

    ####################################################################

    def grid_to_world(self, row, col):

        x = self.xmin + (col + 0.5) * self.resolution
        y = self.ymin + (row + 0.5) * self.resolution

        return np.array([x, y])

    ####################################################################

    def visit(self, position):

        row, col = self.world_to_grid(position)

        self.visited[row, col] = True

        # Reduce probability after search
        self.grid[row, col] *= 0.15

        self.normalize()

    ####################################################################

    def mark_victim(self, position):

        row, col = self.world_to_grid(position)

        radius = 2

        for r in range(max(0, row-radius), min(self.rows, row+radius+1)):
            for c in range(max(0, col-radius), min(self.cols, col+radius+1)):

                dist = np.sqrt((r-row)**2 + (c-col)**2)

                if dist <= radius:

                    weight = np.exp(-dist)

                    self.grid[r, c] += weight

        self.normalize()

    ####################################################################

    def best_cell(self):

        score = self.grid.copy()

        score[self.visited] = -1

        idx = np.argmax(score)

        row, col = np.unravel_index(idx, score.shape)

        return row, col

    ####################################################################

    def best_world_position(self):

        row, col = self.best_cell()

        xy = self.grid_to_world(row, col)

        return np.array([xy[0], xy[1], 0.8])

    ####################################################################

    def coverage(self):

        searched = np.sum(self.visited)

        total = self.rows * self.cols

        return searched / total

    ####################################################################

    def reset(self):

        self.grid[:] = 1

        self.visited[:] = False

        self.normalize()

    ####################################################################

    def debug_print(self):

        np.set_printoptions(
            precision=2,
            suppress=True
        )

        print(self.grid)