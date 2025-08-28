import os
import sys

# Add addon root directory to Python path
ADDON_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if ADDON_ROOT not in sys.path:
    sys.path.append(ADDON_ROOT)

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from poser.forward import ForwardKinematicsLayer
from poser.geometry import (convert_euler_to_matrix, convert_matrix_to_ortho,
                            convert_ortho_to_matrix, convert_quat_to_matrix,
                            convert_quat_to_ortho)
from poser.network import GNNPoseNetwork
from utils.skeleton import Skeleton


class ProtoResModel(pl.LightningModule):
    def __init__(
        self,
        # Training HPs
        lr: float = 2e-4,

        min_effectors: int = 3,
        max_effectors: int = 16,
        pos_effector_prob: float = 1.0,
        rot_effector_prob: float = 1.0,
        lookat_effector_prob: float = 1.0,

        noise_exponent: float = 13.0,
        max_noise_scale: float = 0.1,
        max_effector_weight: float = 1000.0,

        learn_loss_scales: bool = False,

        det_gpd_loss_scale: float = 100.0,
        det_ikd_loss_scale: float = 100.0,
        det_geo_loss_scale: float = 1.0,

        rnd_gpd_loss_scale: float = 100.0,
        rnd_ikd_loss_scale: float = 100.0,
        rnd_geo_loss_scale: float = 1.0,
        rnd_lat_loss_scale: float = 1000.0,

        pose_preservation_weight: float = 0.1,

        pp_pos_loss_scale: float = 100.0,
        pp_orient_loss_scale: float = 1.0,

        # Model architecture HPs
        id_embedding_dim: int = 512,
        type_embedding_dim: int = 128,
        state_encoder_hidden_dim: int = 512,
        state_encoder_dim: int = 512,

        joint_feat_dim: int = 512,
        limb_feat_dim: int = 512,
        body_feat_dim: int = 512,
        joint_depth: int = 6,
        limb_depth: int = 4,
        body_depth: int = 2,
        joint_fcn_dim: int = 512,
        limb_fcn_dim: int = 512,
        body_fcn_dim: int = 512,

        block_heads: int = 8,
        block_dropout_rate: float = 0.1,

        decoder_hidden_dim: int = 512,
        decoder_dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.num_joints = len(Skeleton.BONE_IDX)

        self.joint_id_embedding = nn.Embedding(self.num_joints, self.hparams.id_embedding_dim - 3)  # Reserve (3) dimensions for the Control Bits
        self.effector_type_embedding = nn.Embedding(3, self.hparams.type_embedding_dim)  # (3) types: positional (0), rotational (1), look-at (2)

        effector_feature_dim = 6 + 1 + self.hparams.type_embedding_dim  # 6D effector value + 1D tolerance + Emb(Type)
        self.effector_encoder = nn.Sequential(
            nn.Linear(effector_feature_dim, self.hparams.state_encoder_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hparams.state_encoder_hidden_dim, self.hparams.state_encoder_dim)
        )

        base_feature_dim = 3 + 6  # 3D pos + 6D rot
        self.joint_state_encoder = nn.Sequential(
            nn.Linear(base_feature_dim, self.hparams.state_encoder_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hparams.state_encoder_hidden_dim, self.hparams.state_encoder_dim)
        )

        self.network = GNNPoseNetwork(
            id_embedding_dim=self.hparams.id_embedding_dim,
            state_encoder_dim=self.hparams.state_encoder_dim,
            joint_feat_dim=self.hparams.joint_feat_dim,
            limb_feat_dim=self.hparams.limb_feat_dim,
            body_feat_dim=self.hparams.body_feat_dim,
            decoder_hidden_dim=self.hparams.decoder_hidden_dim,
            decoder_dropout_rate=self.hparams.decoder_dropout_rate,
            block_heads=self.hparams.block_heads,
            joint_depth=self.hparams.joint_depth,
            limb_depth=self.hparams.limb_depth,
            body_depth=self.hparams.body_depth,
            block_dropout_rate=self.hparams.block_dropout_rate,
            joint_fcn_dim=self.hparams.joint_fcn_dim,
            limb_fcn_dim=self.hparams.limb_fcn_dim,
            body_fcn_dim=self.hparams.body_fcn_dim,
        )

        self.fk_layer = ForwardKinematicsLayer()

        def _create_loss_scale(initial_linear_weight: float):
            if initial_linear_weight <= 0:  # Clamp to a very small positive number.
                initial_linear_weight = 1e-9
            initial_log_val = -torch.log(2 * torch.tensor(initial_linear_weight, dtype=torch.float32))
            return nn.Parameter(initial_log_val, requires_grad=self.hparams.learn_loss_scales)

        self.log_scale_det_gpd = _create_loss_scale(self.hparams.det_gpd_loss_scale)
        self.log_scale_det_ikd = _create_loss_scale(self.hparams.det_ikd_loss_scale)
        self.log_scale_det_geo = _create_loss_scale(self.hparams.det_geo_loss_scale)
        self.log_scale_rnd_gpd = _create_loss_scale(self.hparams.rnd_gpd_loss_scale)
        self.log_scale_rnd_ikd = _create_loss_scale(self.hparams.rnd_ikd_loss_scale)
        self.log_scale_rnd_geo = _create_loss_scale(self.hparams.rnd_geo_loss_scale)
        self.log_scale_rnd_lat = _create_loss_scale(self.hparams.rnd_lat_loss_scale)
        self.log_scale_pp_pos = _create_loss_scale(self.hparams.pp_pos_loss_scale)
        self.log_scale_pp_orient = _create_loss_scale(self.hparams.pp_orient_loss_scale)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)

    def training_step(self, batch, batch_idx):
        base_pose, target_pose = self._get_pose_pair(batch)
        effectors = self._create_training_effectors(target_pose)
        control_bits = self._create_control_bits(batch)
        predicted_pose = self.forward(base_pose, effectors, control_bits)
        loss_dict = self._calculate_total_loss(predicted_pose, target_pose, base_pose, effectors, control_bits)

        log_dict = {f"train/{k}": v for k, v in loss_dict.items()}
        self.log_dict(log_dict, on_step=False, on_epoch=True, prog_bar=True, logger=True)

        return loss_dict['_total_loss']

    def validation_step(self, batch, batch_idx):
        base_pose, target_pose = self._get_pose_pair(batch)
        effectors = self._create_training_effectors(target_pose)
        control_bits = self._create_control_bits(batch)
        predicted_pose = self.forward(base_pose, effectors, control_bits)
        loss_dict = self._calculate_total_loss(predicted_pose, target_pose, base_pose, effectors, control_bits)

        log_dict = {f"val/{k}": v for k, v in loss_dict.items()}
        self.log_dict(log_dict, on_epoch=True, logger=True)

    def forward(self, base_pose, effectors, control_bits):
        local_base_pose, local_effectors, origin_pos = self._calculate_translation_invariance(base_pose, effectors)
        network_input = self._prepare_network_input(local_base_pose, local_effectors, control_bits)
        pred_pos_relative, pred_rot_6d = self.network(network_input)

        # Add the original root position back to make the output global
        pred_pos = pred_pos_relative + origin_pos.unsqueeze(1)

        # Return the direct, pre-FK outputs of the network
        return {
            "pred_pos": pred_pos,
            "pred_rot_6d": pred_rot_6d,
        }

    def _calculate_translation_invariance(self, base_pose, effectors):
        effector_values, effector_types = effectors['values'], effectors['types']

        # 1. Calculate the centroid from the current set of positional effectors.
        is_positional_mask = (effector_types == 0).unsqueeze(-1)
        positional_values = effector_values[:, :, :3] * is_positional_mask
        # Clamp to avoid division by zero if there are no positional effectors
        num_positional = torch.sum(is_positional_mask, dim=1).clamp(min=1)
        origin_pos = torch.sum(positional_values, dim=1) / num_positional

        # 2. Create a local_base_pose by making the base_pose relative to the centroid.
        local_base_pose = base_pose.copy()
        local_base_pose['joint_positions'] = base_pose['joint_positions'] - origin_pos.unsqueeze(1)

        # 3. Create local_effectors by making their world-space values relative to the centroid.
        local_effectors = effectors.copy()
        # Mask applies to positional (0) and look-at (2) targets, as both are world coordinates.
        is_world_coord_mask = ((effector_types == 0) | (effector_types == 2)).unsqueeze(-1)

        modified_values = local_effectors['values'].clone()
        modified_values[:, :, :3] -= (origin_pos.unsqueeze(1) * is_world_coord_mask)
        local_effectors['values'] = modified_values

        # 4. Return the localized data and the centroid to be added back later.
        return local_base_pose, local_effectors, origin_pos

    def _create_training_effectors(self, target_pose):
        def _sample_ids(num_to_sample, replacement):
            if num_to_sample:
                joint_probabilities = torch.ones(batch_size, self.num_joints, device=device)
                return torch.multinomial(joint_probabilities, num_to_sample, replacement=replacement)
            else:
                return torch.empty(batch_size, 0, dtype=torch.long, device=device)

        batch_size, device = target_pose['joint_positions'].shape[0], target_pose['joint_positions'].device

        # Create random effectors
        num_effectors = torch.randint(self.hparams.min_effectors, self.hparams.max_effectors + 1, (1,)).item()
        probabilities = torch.tensor([self.hparams.pos_effector_prob, self.hparams.rot_effector_prob, self.hparams.lookat_effector_prob,], device=device)
        all_types: torch.Tensor = torch.cat([
            torch.tensor([0], device=device),  # Ensure at least one position effector is present
            torch.multinomial(probabilities, num_effectors - 1, True)
        ])

        num_pos = (all_types == 0).sum().item()
        num_rot = (all_types == 1).sum().item()
        num_look = (all_types == 2).sum().item()

        pos_ids = _sample_ids(num_pos, False)
        rot_ids = _sample_ids(num_rot, False)
        look_ids = _sample_ids(num_look, True)  # replacement=True will allow multiple look-at effectors on the same joint

        effector_ids = torch.cat([pos_ids, rot_ids, look_ids], dim=1)

        pos_types = torch.full_like(pos_ids, 0)
        rot_types = torch.full_like(rot_ids, 1)
        look_types = torch.full_like(look_ids, 2)
        effector_types = torch.cat([pos_types, rot_types, look_types], dim=1)

        # Create boolean masks
        is_pos = (effector_types == 0)
        is_rot = (effector_types == 1)
        is_look = (effector_types == 2)

        # Make tolerances
        tolerances = torch.rand(batch_size, num_effectors, 1, device=device)
        noise_std = self.hparams.max_noise_scale * (tolerances.squeeze(-1) ** self.hparams.noise_exponent)

        # Prepare data
        target_pos = target_pose['joint_positions']
        target_local_rot_mat = convert_quat_to_matrix(target_pose['joint_rotations'])

        _, target_world_rot_mat = self.fk_layer(target_local_rot_mat, target_pos[:, 0, :])
        target_world_rot_6d = convert_matrix_to_ortho(target_world_rot_mat)

        target_pos_eff = torch.gather(target_pos, 1, effector_ids.unsqueeze(-1).expand(-1, -1, 3))
        target_world_rot_6d_eff = torch.gather(target_world_rot_6d, 1, effector_ids.unsqueeze(-1).expand(-1, -1, 6))
        target_world_rot_mat_eff = torch.gather(target_world_rot_mat, 1, effector_ids.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 3, 3))

        effector_values = torch.zeros(batch_size, num_effectors, 6, device=device)

        # Position
        pos_noise = torch.randn_like(target_pos_eff[is_pos]) * noise_std[is_pos].unsqueeze(-1)
        noisy_pos_3d = target_pos_eff[is_pos] + pos_noise
        effector_values[is_pos] = F.pad(noisy_pos_3d, (0, 3), "constant", 0)

        # Rotation
        if torch.any(is_rot):
            num_rot = is_rot.sum()
            random_angles = torch.randn(num_rot, 3, device=device) * noise_std[is_rot].unsqueeze(-1)
            random_twist_mat = convert_euler_to_matrix(random_angles)
            target_rot_mat_eff = convert_ortho_to_matrix(target_world_rot_6d_eff[is_rot])
            noisy_rot_mat = torch.bmm(random_twist_mat, target_rot_mat_eff)
            effector_values[is_rot] = convert_matrix_to_ortho(noisy_rot_mat)

        # Look-at
        if torch.any(is_look):
            num_look = is_look.sum()
            local_dir = F.normalize(torch.randn(num_look, 3, device=device), dim=-1, eps=1e-8)
            dist = torch.abs(torch.randn(num_look, 1, device=device) * 5.0)
            world_dir = torch.bmm(target_world_rot_mat_eff[is_look], local_dir.unsqueeze(-1)).squeeze(-1)
            target_pos = target_pos_eff[is_look] + dist * world_dir
            target_noise = torch.randn_like(target_pos) * noise_std[is_look].unsqueeze(-1)
            noisy_target_3d = target_pos + target_noise
            effector_values[is_look] = torch.cat([noisy_target_3d, local_dir], dim=-1)

        # # Shuffle effectors to remove order bias
        # perm = torch.randperm(num_effectors, device=device)
        # effector_ids = effector_ids[:, perm]
        # effector_types = effector_types[:, perm]
        # effector_values = effector_values[:, perm, :]
        # tolerances = tolerances[:, perm, :]

        return {
            'ids': effector_ids,
            'types': effector_types,
            'values': effector_values,
            'tolerances': tolerances
        }

    def _prepare_network_input(self, base_pose, effectors, control_bits):
        batch_size = effectors['ids'].shape[0]
        device = effectors['ids'].device

        vals = effectors['values']
        tols = effectors['tolerances']
        types = effectors['types']
        ids = effectors['ids']

        c_fk_bits = control_bits["c_fk"]
        c_ik_bits = control_bits["c_ik"]

        # --- ID ---
        # Get Bones IDs with effectors
        effector_ids_flat = ids.view(-1)
        batch_offset = torch.arange(batch_size, device=device).repeat_interleave(ids.shape[1])
        scatter_indices = effector_ids_flat + batch_offset * self.num_joints

        # Use the effector IDs to mark constrained joints with a 1
        c_ic_bits = torch.zeros(batch_size, self.num_joints, device=device)
        c_ic_bits.view(-1)[scatter_indices] = 1.0
        c_ic_bits = c_ic_bits.unsqueeze(-1)

        # Prepare joint ID embeddings
        all_joint_ids = torch.arange(self.num_joints, device=device).expand(batch_size, -1)

        # Embed joint IDs
        joint_id_embeds = self.joint_id_embedding(all_joint_ids)

        # Concatenate the control bit to the ID embeddings
        final_id_embeddings = torch.cat([joint_id_embeds, c_fk_bits, c_ik_bits, c_ic_bits], dim=-1)

        # --- JOINT STATE ---
        # Prepare base pose features
        base_pos = base_pose['joint_positions']
        base_rot_6d = convert_quat_to_ortho(base_pose['joint_rotations'])
        base_pose_input = torch.cat([base_pos, base_rot_6d], dim=-1)

        # Encode base pose features
        initial_state_features = self.joint_state_encoder(base_pose_input)

        # --- EFFECTORS ---
        # Encode effector type
        type_embeds = self.effector_type_embedding(types)

        # Prepare effector features
        raw_effector_features = torch.cat([
            vals.view(-1, vals.size(-1)),
            tols.view(-1, tols.size(-1)),
            type_embeds.view(-1, type_embeds.size(-1))
        ], dim=-1)

        # Encode effector features
        encoded_effectors = self.effector_encoder(raw_effector_features)

        # --- Make the final Jstate ---
        # Flatten encoded tensors
        encoded_effectors_flat = encoded_effectors.view(-1, self.hparams.state_encoder_dim)
        initial_state_features_flat = initial_state_features.view(-1, self.hparams.state_encoder_dim)

        # Aggregate effector features
        aggregated_features = torch.zeros_like(initial_state_features_flat)
        aggregated_features.scatter_add_(0, scatter_indices.unsqueeze(-1).expand_as(encoded_effectors_flat), encoded_effectors_flat)

        # Overwrite the base pose features with the aggregated effector features
        constrained_mask = (aggregated_features.abs().sum(dim=-1) > 0).unsqueeze(-1)
        final_state_features_flat = torch.where(constrained_mask, aggregated_features, initial_state_features_flat)

        # Unflatten the final tensor
        final_state_features = final_state_features_flat.view(batch_size, self.num_joints, -1)

        return {
            "state_features": final_state_features,
            "id_embeddings": final_id_embeddings
        }

    def _calculate_total_loss(self, predicted_pose, target_pose, base_pose, effectors, control_bits):
        batch_size = effectors['ids'].shape[0]
        device = effectors['ids'].device

        vals = effectors['values']
        tols = effectors['tolerances']
        types = effectors['types']
        ids = effectors['ids']

        pred_pos, pred_rot_6d = predicted_pose['pred_pos'], predicted_pose['pred_rot_6d']
        target_pos, target_rot_quat = target_pose['joint_positions'], target_pose['joint_rotations']
        base_pos, base_rot_quat = base_pose['joint_positions'], base_pose['joint_rotations']

        c_fk_bits = control_bits["c_fk"]
        c_ik_bits = control_bits["c_ik"]

        # --- PREPARE DATA ---
        pred_rot_mat = convert_ortho_to_matrix(pred_rot_6d)
        target_rot_mat = convert_quat_to_matrix(target_rot_quat)
        base_rot_mat = convert_quat_to_matrix(base_rot_quat)

        pred_pos_fk, pred_world_rot_mat = self.fk_layer(pred_rot_mat, pred_pos[:, 0, :])
        _, target_world_rot_mat = self.fk_layer(target_rot_mat, target_pos[:, 0, :])

        # Gather data values for effectors
        ids_exp = ids.unsqueeze(-1)
        target_pos_eff = torch.gather(target_pos, 1, ids_exp.expand(-1, -1, 3))
        pred_pos_eff = torch.gather(pred_pos, 1, ids_exp.expand(-1, -1, 3))
        pred_pos_fk_eff = torch.gather(pred_pos_fk, 1, ids_exp.expand(-1, -1, 3))
        target_world_rot_eff = torch.gather(target_world_rot_mat, 1, ids_exp.unsqueeze(-1).expand(-1, -1, 3, 3))
        pred_world_rot_eff = torch.gather(pred_world_rot_mat, 1, ids_exp.unsqueeze(-1).expand(-1, -1, 3, 3))

        # Calculate Loss Weights from Tolerances
        tolerances = tols.squeeze(-1)
        noise_std = self.hparams.max_noise_scale * (tolerances ** self.hparams.noise_exponent)
        effector_weights = torch.clamp(1.0 / noise_std.clamp(min=1e-8), max=self.hparams.max_effector_weight)

        # --- DETERMINISTIC LOSSES ---
        loss_det_gpd = F.mse_loss(pred_pos, target_pos, reduction='none').mean(dim=list(range(1, pred_pos.dim()))).mean()
        loss_det_ikd = F.mse_loss(pred_pos_fk, target_pos, reduction='none').mean(dim=list(range(1, pred_pos_fk.dim()))).mean()
        trace = torch.einsum('b...ii->b...', torch.matmul(pred_rot_mat.transpose(-1, -2), target_rot_mat))
        loss_det_geo = torch.acos(torch.clamp((trace - 1) / 2.0, -1.0 + 1e-7, 1.0 - 1e-7)).mean()

        # --- RANDOMIZED LOSSES ---
        is_pos = (types == 0)
        gpd_pos_err = F.mse_loss(pred_pos_eff, target_pos_eff, reduction='none').mean(dim=-1)
        loss_rnd_gpd = (gpd_pos_err * effector_weights)[is_pos].sum() / is_pos.sum().clamp(min=1)
        ikd_pos_err = F.mse_loss(pred_pos_fk_eff, target_pos_eff, reduction='none').mean(dim=-1)
        loss_rnd_ikd = (ikd_pos_err * effector_weights)[is_pos].sum() / is_pos.sum().clamp(min=1)

        is_rot = (types == 1)
        loss_rnd_geo = torch.tensor(0.0, device=device)
        if torch.any(is_rot):
            trace = torch.einsum('b...ii->b...', torch.matmul(pred_world_rot_eff[is_rot].transpose(-1, -2), target_world_rot_eff[is_rot]))
            rot_err = torch.acos(torch.clamp((trace - 1) / 2.0, -1.0 + 1e-7, 1.0 - 1e-7))
            loss_rnd_geo = (rot_err * effector_weights[is_rot]).sum() / is_rot.sum().clamp(min=1)

        is_look = (types == 2)
        loss_rnd_lat = torch.tensor(0.0, device=device)
        if torch.any(is_look):
            look_at_targets_3d = vals[:, :, :3]
            look_at_local_dirs_3d = vals[:, :, 3:]
            target_dir = F.normalize(look_at_targets_3d[is_look] - pred_pos_fk_eff[is_look], dim=-1, eps=1e-8)
            current_dir = torch.einsum('bij,bj->bi', pred_world_rot_eff[is_look], look_at_local_dirs_3d[is_look])
            dot = torch.einsum('bi,bi->b', target_dir, current_dir)
            loss_rnd_lat = torch.acos(torch.clamp(dot, -1.0 + 1e-7, 1.0 - 1e-7)).mean()

        # # --- POSE PRESERVATION LOSS ---
        # # Get Bones IDs with effectors
        # effector_ids_flat = ids.view(-1)
        # batch_offset = torch.arange(batch_size, device=device).repeat_interleave(ids.shape[1]) * self.num_joints
        # scatter_indices = effector_ids_flat + batch_offset

        # # Use the effector IDs to mark constrained joints with a 1
        # c_ic_bits = torch.zeros(batch_size, self.num_joints, 1, device=device)
        # c_ic_bits.view(batch_size * self.num_joints)[scatter_indices] = 1.0

        # # Invert the C_IC bits
        # unconstrained_mask = (1.0 - c_ic_bits)

        # # Position Preservation Loss (L2 norm)
        # loss_pp_pos_unweighted = F.mse_loss(pred_pos, base_pos, reduction='none').mean(dim=-1, keepdim=True)
        # loss_pp_pos = (loss_pp_pos_unweighted * c_fk_bits * unconstrained_mask).sum() / unconstrained_mask.sum().clamp(min=1)

        # # Orientation Preservation Loss (Geodesic Distance)
        # trace = torch.einsum('b...ii->b...', torch.matmul(pred_rot_mat.transpose(-1, -2), base_rot_mat))
        # angle = torch.acos(torch.clamp((trace - 1) / 2.0, -1.0 + 1e-7, 1.0 - 1e-7)).unsqueeze(-1)
        # loss_pp_orient = (angle * c_ik_bits * unconstrained_mask).sum() / unconstrained_mask.sum().clamp(min=1)

        # --- TOTAL LOSS ---
        def _apply_loss_scale(loss, log_uncertainty):
            return 0.5 * torch.exp(-log_uncertainty) * loss + 0.5 * log_uncertainty

        total_deterministic_loss = (
            _apply_loss_scale(loss_det_gpd, self.log_scale_det_gpd) +
            _apply_loss_scale(loss_det_ikd, self.log_scale_det_ikd) +
            _apply_loss_scale(loss_det_geo, self.log_scale_det_geo)
        )

        total_randomized_loss = (
            _apply_loss_scale(loss_rnd_gpd, self.log_scale_rnd_gpd) +
            _apply_loss_scale(loss_rnd_ikd, self.log_scale_rnd_ikd) +
            _apply_loss_scale(loss_rnd_geo, self.log_scale_rnd_geo) +
            _apply_loss_scale(loss_rnd_lat, self.log_scale_rnd_lat)
        )

        # total_pose_preservation_loss = (
        #     _apply_loss_scale(loss_pp_pos, self.log_scale_pp_pos) +
        #     _apply_loss_scale(loss_pp_orient, self.log_scale_pp_orient)
        # )

        total_loss = total_deterministic_loss + total_randomized_loss  # + (total_pose_preservation_loss * self.hparams.pose_preservation_weight)

        return {
            '_total_loss': total_loss / self.num_joints,
            'det_gpd': loss_det_gpd, 'det_ikd': loss_det_ikd, 'det_geo': loss_det_geo,
            'rnd_gpd': loss_rnd_gpd, 'rnd_ikd': loss_rnd_ikd, 'rnd_geo': loss_rnd_geo, 'rnd_lat': loss_rnd_lat,
            # 'pp_pos': loss_pp_pos, 'pp_orient': loss_pp_orient,
            'w_det_gpd': (0.5 * torch.exp(-self.log_scale_det_gpd)).detach(),
            'w_det_ikd': (0.5 * torch.exp(-self.log_scale_det_ikd)).detach(),
            'w_det_geo': (0.5 * torch.exp(-self.log_scale_det_geo)).detach(),
            'w_rnd_gpd': (0.5 * torch.exp(-self.log_scale_rnd_gpd)).detach(),
            'w_rnd_ikd': (0.5 * torch.exp(-self.log_scale_rnd_ikd)).detach(),
            'w_rnd_geo': (0.5 * torch.exp(-self.log_scale_rnd_geo)).detach(),
            'w_rnd_lat': (0.5 * torch.exp(-self.log_scale_rnd_lat)).detach(),
            'w_pp_pos': (0.5 * torch.exp(-self.log_scale_pp_pos)).detach(),
            'w_pp_orient': (0.5 * torch.exp(-self.log_scale_pp_orient)).detach(),
        }

    def _get_pose_pair(self, batch):
        batch_size = batch['joint_positions'].shape[0]
        device = batch['joint_positions'].device

        target_pose = batch
        shuffled_indices = torch.randperm(batch_size, device=device)
        base_pose = {key: value[shuffled_indices] for key, value in batch.items()}

        return base_pose, target_pose

    def _create_control_bits(self, batch):
        batch_size = batch['joint_positions'].shape[0]
        device = batch['joint_positions'].device

        # Create random values [0-1] for every joint in the batch
        preserve_pos_bits = torch.rand(batch_size, self.num_joints, 1, device=device)
        preserve_orient_bits = torch.rand(batch_size, self.num_joints, 1, device=device)

        return {
            "c_fk": preserve_pos_bits,
            "c_ik": preserve_orient_bits
        }
