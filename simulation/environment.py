import isaacsim.core.experimental.utils.stage as stage_utils

from isaacsim.core.experimental.objects import (
    GroundPlane,
    DistantLight,
)

class SimulationEnvironment:

    def __init__(self):
        self.stage = stage_utils.create_new_stage()
        stage_utils.set_stage_units(meters_per_unit=1.0)
        self.create_ground()
        self.create_light()

    def create_ground(self):
        self.ground = GroundPlane(
            "/World/GroundPlane",
            positions=[0, 0, 0]
        )

    def create_light(self):
        self.light = DistantLight("/World/Light")
        self.light.set_intensities(300)