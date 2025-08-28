import os
from pathlib import Path

import torch
from mathutils import Quaternion, Vector

from ...poser.geometry import convert_ortho_to_quat, convert_quat_to_ortho
from ...poser.model import ProtoResModel
from ...utils.logger import Logger
from ...utils.offsets import Offsets
from ...utils.path_manager import PathManager
from ...utils.skeleton import Skeleton
from ..core.keyframes import keyframes_manager


class PoserManager:
    def __init__(self):
        self.path_manager = PathManager()
        self.logger = Logger.setup(__name__, "DEBUG")
        self.device = "cpu"

        self.current_model = None
        self.is_model_active = False

        self.models_list = {}

    def get_models(self):
        models_dir = Path(self.path_manager.models_path)
        base_dir = Path(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))) / "poser" / "models"
        self.models_list = {}

        for model_path in models_dir.rglob("*.ckpt"):
            relative_path = model_path.resolve().relative_to(base_dir)
            path = str(relative_path)
            clean_path = path.replace("lightning_logs\\", "").replace("checkpoints\\", "")
            key_base = clean_path
            key = key_base
            suffix = 1
            # Ensure the key is unique by appending a suffix if needed
            while key in self.models_list:
                key = f"{key_base} ({suffix})"
                suffix += 1
            # Store the resolved path to avoid symlink issues
            self.models_list[key] = str(model_path.resolve())
        return list(self.models_list.keys())

    def load_model(self, model_name):
        model_path = self.models_list.get(model_name)
        self.logger.debug(f"Loading model: {model_name} from {model_path}")
        try:
            self.current_model = ProtoResModel.load_from_checkpoint(model_path)
            self.current_model.to(self.device)
            self.current_model.eval()
            self.is_model_active = True
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            self.current_model = None
            self.is_model_active = False

    def unload_model(self):
        self.logger.debug("Unloading model")
        self.current_model = None
        self.is_model_active = False

    def predict(self, armature):
        if not self.is_model_active:
            return

        auto_poser = armature.data.auto_poser

        # Make sure that there is at least one location effector
        found_location_effector = False
        for effector in auto_poser.location_effectors:
            if effector.enabled and effector.bone != "NONE":
                found_location_effector = True
                break
        if not found_location_effector:
            return

        base_pose = self._get_base_pose(armature, auto_poser)
        effectors = self._format_effectors(auto_poser)
        control_bits = self._get_control_bits(auto_poser)

        with torch.no_grad():
            predicted_pose = self.current_model.forward(base_pose, effectors, control_bits)

        self._apply_output(armature, auto_poser, predicted_pose)

    def _format_effectors(self, auto_poser):
        pos_values_list, pos_type_list, pos_tolerance_list, pos_id_list = [], [], [], []
        rot_values_list, rot_type_list, rot_tolerance_list, rot_id_list = [], [], [], []
        lookat_values_list, lookat_type_list, lookat_tolerance_list, lookat_id_list = [], [], [], []

        # --- Location Effectors ---
        for effector in auto_poser.location_effectors:
            if effector.enabled and effector.bone != "NONE":
                bone_data = getattr(auto_poser.bones, effector.bone)
                bone_index = Skeleton.BONE_IDX[effector.bone]
                if bone_data.empty_key and bone_index not in pos_id_list:

                    offset_loc = Vector(bone_data.offset_global_location)
                    location = bone_data.empty_key.location + offset_loc

                    pos_values_list.append(list(location) + [0.0, 0.0, 0.0])
                    pos_id_list.append(bone_index)
                    pos_tolerance_list.append([effector.tolerance])
                    pos_type_list.append(0)

        # --- Rotation Effectors ---
        for effector in auto_poser.rotation_effectors:
            if effector.enabled and effector.bone != "NONE":
                bone_data = getattr(auto_poser.bones, effector.bone)
                bone_index = Skeleton.BONE_IDX[effector.bone]
                if bone_data.empty_key and bone_index not in rot_id_list:

                    rotation = bone_data.empty_key.rotation_quaternion

                    ortho6d = convert_quat_to_ortho(torch.tensor([rotation.w, rotation.x, rotation.y, rotation.z], dtype=torch.float32, device=self.device))
                    rot_values_list.append(list(ortho6d))
                    rot_id_list.append(bone_index)
                    rot_tolerance_list.append([effector.tolerance])
                    rot_type_list.append(1)

        # --- LookAt Effectors ---
        for effector in auto_poser.lookat_effectors:
            if effector.enabled and effector.target and effector.bone != "NONE":
                bone_data = getattr(auto_poser.bones, effector.bone)
                bone_index = Skeleton.BONE_IDX[effector.bone]
                if effector.target:  # and bone_index not in lookat_id_list:  # lookat should be able to have multiple targets
                    world_target_pos = effector.target.location
                    local_direction = [0.0, -1.0, 0.0]  # Fixed local direction
                    lookat_entry = [world_target_pos.x, world_target_pos.y, world_target_pos.z] + local_direction
                    lookat_values_list.append(lookat_entry)
                    lookat_id_list.append(bone_index)
                    lookat_tolerance_list.append([effector.tolerance])
                    lookat_type_list.append(2)

        # --- Combine lists---
        effector_ids = pos_id_list + rot_id_list + lookat_id_list
        effector_types = pos_type_list + rot_type_list + lookat_type_list
        effector_values = pos_values_list + rot_values_list + lookat_values_list
        effector_tolerances = pos_tolerance_list + rot_tolerance_list + lookat_tolerance_list

        # --- Convert lists to tensors ---
        effector_ids = torch.tensor(effector_ids, dtype=torch.int64, device=self.device).unsqueeze(0)
        effector_types = torch.tensor(effector_types, dtype=torch.int64, device=self.device).unsqueeze(0)
        effector_values = torch.tensor(effector_values, dtype=torch.float32, device=self.device).unsqueeze(0)
        effector_tolerances = torch.tensor(effector_tolerances, dtype=torch.float32, device=self.device).unsqueeze(0)

        return {
            'ids': effector_ids,
            'types': effector_types,
            'values': effector_values,
            'tolerances': effector_tolerances
        }

    def _get_base_pose(self, armature, auto_poser):
        positions_list = []
        rotations_list = []

        for bone_name, _ in Skeleton.BONE_IDX.items():
            bone_data = getattr(auto_poser.bones, bone_name)

            if bone_data.bone_mapping_is_valid:
                pose_bone = armature.pose.bones.get(bone_data.mapped_name)

                positions_list.append(list(pose_bone.head))

                # Align bone rotation to T-pose coordinate frame (FK expects identity quats = T-pose).
                local_quat = pose_bone.matrix_basis.to_quaternion()
                rest_orientation = pose_bone.bone.matrix_local.to_quaternion()
                world_rotation_aligned = rest_orientation @ local_quat @ rest_orientation.inverted()
                rotations_list.append(list(world_rotation_aligned))

                # positions_list.append(list(bone_data.empty_predicted.location))
                # rotations_list.append(list(bone_data.empty_predicted.rotation_quaternion))

            else:
                self.logger.debug(f"Bone '{bone_name}' is not mapped, using default position and rotation.")
                default_pos = Offsets.DEFAULT_BONE_OFFSETS_GLOBAL_LOCATION.get(bone_name, [0, 0, 0])
                positions_list.append(default_pos)
                rotations_list.append([1.0, 0.0, 0.0, 0.0])

        # Convert lists to PyTorch tensors
        positions_tensor = torch.tensor(positions_list, dtype=torch.float32, device=self.device).unsqueeze(0)
        rotations_tensor = torch.tensor(rotations_list, dtype=torch.float32, device=self.device).unsqueeze(0)

        base_pose = {
            "joint_positions": positions_tensor,
            "joint_rotations": rotations_tensor,
        }

        return base_pose

    def _get_control_bits(self, auto_poser):
        preserve_pos_bits_input = torch.tensor(auto_poser.c_fk, dtype=torch.float32, device=self.device)
        preserve_orient_bits_input = torch.tensor(auto_poser.c_ik, dtype=torch.float32, device=self.device)

        preserve_pos_bits_reshaped = preserve_pos_bits_input.view(1, 1, 1)
        preserve_orient_bits_reshaped = preserve_orient_bits_input.view(1, 1, 1)

        preserve_pos_bits = preserve_pos_bits_reshaped.expand(1, self.current_model.num_joints, 1)
        preserve_orient_bits = preserve_orient_bits_reshaped.expand(1, self.current_model.num_joints, 1)

        return {
            "c_fk": preserve_pos_bits,
            "c_ik": preserve_orient_bits
        }

    def _apply_output(self, armature, auto_poser, predicted_pose):
        predicted_root_position = predicted_pose["pred_pos"][:, 0, :]
        predicted_positions = predicted_pose["pred_pos"]
        predicted_rotations = predicted_pose["pred_rot_6d"]

        root_position = predicted_root_position.squeeze(0).numpy()
        positions = predicted_positions.squeeze(0).numpy()
        rotations = convert_ortho_to_quat(predicted_rotations).squeeze(0).numpy()

        for bone_name, bone_idx in Skeleton.BONE_IDX.items():
            bone_data = getattr(auto_poser.bones, bone_name)

            if bone_data.bone_mapping_is_valid:  # and False:
                bone_pose = armature.pose.bones.get(bone_data.mapped_name)

                if bone_name == Skeleton.ROOT_BONE:
                    offset_loc = Vector(bone_data.offset_global_location)
                    world_position = Vector(root_position) - offset_loc
                    local_position = bone_pose.bone.matrix_local.inverted() @ world_position

                    bone_pose.location = local_position

                rotation = Quaternion((rotations[bone_idx]))
                bone_pose.rotation_mode = 'QUATERNION'

                # Convert from T-pose coordinate frame to Blender's bone-local frame (reverse of FK input conversion)
                rest_orientation = bone_pose.bone.matrix_local.to_quaternion()
                rotation = rest_orientation.inverted() @ rotation @ rest_orientation

                bone_pose.rotation_quaternion = rotation

            bone_data.empty_predicted.location = Vector(positions[bone_idx])
            bone_data.empty_predicted.rotation_quaternion = Quaternion(rotations[bone_idx])

        if auto_poser.insert_keyframes_toggle:
            keyframes_manager.insert_keyframes(armature)


poser_manager = PoserManager()
