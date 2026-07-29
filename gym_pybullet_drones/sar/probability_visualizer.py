"""
probability_visualizer.py
-------------------------

Visualizes the ProbabilityMap inside PyBullet.

Each grid cell is drawn as a colored square.

Green  = High probability
Yellow = Medium probability
Red    = Low probability
White  = Already visited
"""

import pybullet as p
import numpy as np


class ProbabilityVisualizer:

    def __init__(self, probability_map):

        self.map = probability_map

        self.debug_items = []

    ############################################################

    def clear(self):

        for item in self.debug_items:
            p.removeUserDebugItem(item)

        self.debug_items.clear()

    ############################################################

    def update(self):

        self.clear()

        grid = self.map.grid

        max_prob = np.max(grid)

        if max_prob <= 0:
            max_prob = 1.0

        for row in range(self.map.rows):

            for col in range(self.map.cols):

                # World coordinates of this cell
                xy = self.map.grid_to_world(row, col)

                x = xy[0]
                y = xy[1]
                z = 0.01

                prob = grid[row, col] / max_prob

                visited = self.map.visited[row, col]

                ####################################################
                # Color
                ####################################################

                if visited:

                    color = [1, 1, 1]          # White

                elif prob > 0.66:

                    color = [0, 1, 0]          # Green

                elif prob > 0.33:

                    color = [1, 1, 0]          # Yellow

                else:

                    color = [1, 0, 0]          # Red

                ####################################################
                # Draw square
                ####################################################

                s = self.map.resolution * 0.45

                p1 = [x - s, y - s, z]
                p2 = [x + s, y - s, z]
                p3 = [x + s, y + s, z]
                p4 = [x - s, y + s, z]

                self.debug_items.append(
                    p.addUserDebugLine(
                        p1,
                        p2,
                        color,
                        lineWidth=3,
                        lifeTime=0
                    )
                )

                self.debug_items.append(
                    p.addUserDebugLine(
                        p2,
                        p3,
                        color,
                        lineWidth=3,
                        lifeTime=0
                    )
                )

                self.debug_items.append(
                    p.addUserDebugLine(
                        p3,
                        p4,
                        color,
                        lineWidth=3,
                        lifeTime=0
                    )
                )

                self.debug_items.append(
                    p.addUserDebugLine(
                        p4,
                        p1,
                        color,
                        lineWidth=3,
                        lifeTime=0
                    )
                )