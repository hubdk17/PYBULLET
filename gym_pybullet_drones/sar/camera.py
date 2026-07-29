import pybullet as p


class FollowCamera:

    def __init__(self):
        self.mode = 0

    def follow(self, pos):
        p.resetDebugVisualizerCamera(
            cameraDistance=2.5,
            cameraYaw=45,
            cameraPitch=-35,
            cameraTargetPosition=pos
        )

    def top(self, pos):
        p.resetDebugVisualizerCamera(
            cameraDistance=5,
            cameraYaw=0,
            cameraPitch=-89,
            cameraTargetPosition=pos
        )

    def side(self, pos):
        p.resetDebugVisualizerCamera(
            cameraDistance=3,
            cameraYaw=90,
            cameraPitch=-20,
            cameraTargetPosition=pos
        )

    def iso(self, pos):
        p.resetDebugVisualizerCamera(
            cameraDistance=4,
            cameraYaw=60,
            cameraPitch=-40,
            cameraTargetPosition=pos
        )

    def front(self, pos):
        p.resetDebugVisualizerCamera(
            cameraDistance=2,
            cameraYaw=180,
            cameraPitch=-15,
            cameraTargetPosition=pos
        )

    def update(self, pos):

        if self.mode == 0:
            self.follow(pos)

        elif self.mode == 1:
            self.top(pos)

        elif self.mode == 2:
            self.side(pos)

        elif self.mode == 3:
            self.iso(pos)

        elif self.mode == 4:
            self.front(pos)