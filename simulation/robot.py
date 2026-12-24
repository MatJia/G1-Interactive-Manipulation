from isaacsim.core.experimental.prims import XformPrim, Articulation
from isaacsim.storage.native import get_assets_root_path, path_join
import isaacsim.core.experimental.utils.stage as stage_utils


class G1Robot:

    def __init__(self):
        self.prim_path = "/World/G1"

        self.assets_root = get_assets_root_path()

        self.usd_path = path_join(self.assets_root, "Isaac/Robots/Unitree/G1/g1.usd")

        self.load_robot()

    def load_robot(self):
        self.prim = stage_utils.add_reference_to_stage(
            usd_path = self.usd_path,
            path = self.prim_path
        )

        self.xform = XformPrim(
            self.prim_path,
            positions=[0.0, 0.0, 0.8]
        )

        self.articulation = Articulation(
            self.prim_path + "/pelvis"
        )

    def get_pose(self):
        pos, ori = self.xform.get_world_poses()
        return pos, ori

    def print_joint_info(self):
        print(f"total count of free degree: {self.articulation.num_dofs}")

        for idx, name in enumerate(self.articulation.dof_names):
            print(f"{idx}: {name}")

    def get_joint_index(self, joint_name: str, check_type: str = "match") -> int | list[int]:
        """Return one exact DOF index or all indices containing the given substring."""
        names = self.articulation.dof_names
        if check_type == "match":
            return names.index(joint_name)

        if check_type == "similar":
            return [idx for idx, name in enumerate(names) if joint_name in name]

        raise ValueError("check_type must be 'match' or 'similar'")

    def get_joint_pos(self, joint_name: str) -> float:
        """Return the measured angle of one G1 joint in radians."""
        idx = self.get_joint_index(joint_name)
        if not self.articulation.is_physics_tensor_entity_valid():
            raise RuntimeError("Start the physics timeline and update the simulation before reading joint angles.")

        positions = self.articulation.get_dof_positions(dof_indices=[idx])
        # One robot and one selected joint give a (1, 1) array.
        return float(positions.numpy()[0, 0])

    def set_joint_target(self, joint_name, target_rad):
        target_idx = self.get_joint_index(joint_name)

        self.articulation.set_dof_position_targets(
            positions = [[target_rad]],
            dof_indices = [target_idx]
        )