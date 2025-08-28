import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_max, scatter_softmax, scatter_sum

from utils.skeleton import Skeleton


class SkeletonGraphBuilder(nn.Module):
    """
    Builds and stores the entire skeleton hierarchy:
    - Edge indices for 3 resolutions (joint, limb, body).
    - Unidirectional cross-level edges for connecting resolutions.
    - Assignment maps for pooling between resolutions.
    """

    def __init__(self):
        super().__init__()

        # A map defining which joints belong to which limb.
        # This is the core of our anatomical hierarchy.
        self.limb_map_def = {
            'hips': ['pelvis'],
            'spine': ['spine001', 'spine002', 'spine003', 'neck', 'head', 'head_end'],
            'left_arm': ['shoulder_l', 'upperarm_l', 'forearm_l', 'hand_l'],
            'right_arm': ['shoulder_r', 'upperarm_r', 'forearm_r', 'hand_r'],
            'left_leg': ['upperleg_l', 'lowerleg_l', 'foot_l', 'toe_l', 'toe_end_l'],
            'right_leg': ['upperleg_r', 'lowerleg_r', 'foot_r', 'toe_r', 'toe_end_r']
        }

        # The second level of the hierarchy.
        self.body_map_def = {
            'lower_body': ['hips', 'left_leg', 'right_leg'],
            'upper_body': ['spine', 'left_arm', 'right_arm']
        }

        # Generate and store all graph components as buffers
        joint_edges, limb_map, limb_edges, body_map, body_edges, joint_to_limb_edges, limb_to_body_edges = self._build_hierarchy()
        self.register_buffer('joint_edges', joint_edges)
        self.register_buffer('joint_to_limb_map', limb_map)
        self.register_buffer('limb_edges', limb_edges)
        self.register_buffer('limb_to_body_map', body_map)
        self.register_buffer('body_edges', body_edges)
        self.register_buffer('joint_to_limb_edges', joint_to_limb_edges)
        self.register_buffer('limb_to_body_edges', limb_to_body_edges)

    def _build_hierarchy(self):
        # 1. Build Joint-Level Graph
        sources, targets = [], []
        for bone, parent in Skeleton.BONE_CONNECTIONS.items():
            if parent is not None:
                sources.extend([Skeleton.BONE_IDX[parent], Skeleton.BONE_IDX[bone]])
                targets.extend([Skeleton.BONE_IDX[bone], Skeleton.BONE_IDX[parent]])
        joint_edges = torch.tensor([sources, targets], dtype=torch.long)

        # 2. Build Limb-Level Graph and Joint->Limb Map
        limb_names = list(self.limb_map_def.keys())
        limb_map = torch.zeros(len(Skeleton.BONE_IDX), dtype=torch.long)
        for i, (limb_name, joints) in enumerate(self.limb_map_def.items()):
            for joint_name in joints:
                limb_map[Skeleton.BONE_IDX[joint_name]] = i

        limb_connections = {
            'spine': 'hips', 'left_arm': 'spine', 'right_arm': 'spine',
            'left_leg': 'hips', 'right_leg': 'hips'
        }
        sources, targets = [], []
        for limb, parent in limb_connections.items():
            sources.extend([limb_names.index(parent), limb_names.index(limb)])
            targets.extend([limb_names.index(limb), limb_names.index(parent)])
        limb_edges = torch.tensor([sources, targets], dtype=torch.long)

        # 3. Build Body-Level Graph and Limb->Body Map
        body_names = list(self.body_map_def.keys())
        body_map = torch.zeros(len(limb_names), dtype=torch.long)
        for i, (body_part, limbs) in enumerate(self.body_map_def.items()):
            for limb_name in limbs:
                body_map[limb_names.index(limb_name)] = i

        sources = [body_names.index('upper_body'), body_names.index('lower_body')]
        targets = [body_names.index('lower_body'), body_names.index('upper_body')]
        body_edges = torch.tensor([sources, targets], dtype=torch.long)

        # 4. Build Unidirectional Cross-Level Edges
        # Edges from Joints -> Limbs
        j_sources = torch.arange(len(Skeleton.BONE_IDX), dtype=torch.long)
        j_targets = limb_map
        joint_to_limb_edges = torch.stack([j_sources, j_targets], dim=0)

        # Edges from Limbs -> Body Parts
        l_sources = torch.arange(len(limb_names), dtype=torch.long)
        l_targets = body_map
        limb_to_body_edges = torch.stack([l_sources, l_targets], dim=0)

        return joint_edges, limb_map, limb_edges, body_map, body_edges, joint_to_limb_edges, limb_to_body_edges

    def forward(self):
        return {
            'joint_edges': self.joint_edges,
            'joint_to_limb_map': self.joint_to_limb_map,
            'limb_edges': self.limb_edges,
            'limb_to_body_map': self.limb_to_body_map,
            'body_edges': self.body_edges,
            'joint_to_limb_edges': self.joint_to_limb_edges,
            'limb_to_body_edges': self.limb_to_body_edges,
        }


class GraphMHA(nn.Module):
    def __init__(self, q_dim: int, k_dim: int, v_dim: int, embed_dim: int, num_heads: int):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Learnable weight matrices for Q, K, V, and final output projection.
        self.w_q = nn.Linear(q_dim, embed_dim)
        self.w_k = nn.Linear(k_dim, embed_dim)
        self.w_v = nn.Linear(v_dim, embed_dim)
        self.w_o = nn.Linear(embed_dim, embed_dim)

    def forward(self, Q_in, K_in, V_in, edge_index):
        # Q_in, K_in, V_in are the source features for Q, K, V
        # In self-attention: Q_in = K_in = V_in = x
        # In cross-attention: Q_in = x_query, K_in = V_in = x_kv

        N_q, _ = Q_in.shape
        N_k, _ = K_in.shape
        N_v, _ = V_in.shape

        # 1. Project inputs into Query, Key, and Value spaces.
        Q = self.w_q(Q_in)
        K = self.w_k(K_in)
        V = self.w_v(V_in)

        # 2. Split projections into multiple attention heads.
        Q = Q.view(N_q, self.num_heads, self.head_dim)
        K = K.view(N_k, self.num_heads, self.head_dim)
        V = V.view(N_v, self.num_heads, self.head_dim)

        # 3. Gather Q and K for neighboring nodes defined by the sparse graph edges.
        source_nodes, dest_nodes = edge_index
        Q_i = Q[dest_nodes]
        K_j = K[source_nodes]

        # 4. Compute scaled dot-product attention scores for each edge.
        scores = torch.sum(Q_i * K_j, dim=-1) / (self.head_dim ** 0.5)

        # 5. Normalize scores per-node using sparse softmax.
        attn_weights = scatter_softmax(scores, dest_nodes, dim=0, dim_size=N_q)

        # 6. Aggregate neighbor Values based on attention weights.
        V_j = V[source_nodes]
        weighted_values = attn_weights.unsqueeze(-1) * V_j

        # Sum the weighted values for each destination node.
        # The dim_size must be the number of nodes in the 'query' set.
        aggregated_v = scatter_sum(weighted_values, dest_nodes, dim=0, dim_size=N_q)

        # 7. Combine heads and apply final output projection.
        aggregated_v = aggregated_v.view(N_q, self.embed_dim)
        output = self.w_o(aggregated_v)

        return output


class GraphTransformerBlock(nn.Module):
    def __init__(self, q_dim, k_dim, v_dim, fcn_dim, heads, dropout_rate):
        super().__init__()
        self.attention = GraphMHA(q_dim=q_dim, k_dim=k_dim, v_dim=v_dim, embed_dim=v_dim, num_heads=heads)
        self.norm = nn.LayerNorm(v_dim)
        self.fcn = nn.Sequential(
            nn.Linear(v_dim, fcn_dim),
            nn.ReLU(),
            nn.Linear(fcn_dim, v_dim)
        )
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, q_nodes: torch.Tensor, k_nodes: torch.Tensor, v_nodes: torch.Tensor, edge_index: torch.Tensor, update_mask: torch.Tensor) -> torch.Tensor:
        # Save the original input for the final residual connection at the end
        residual = v_nodes

        # --- Sub-layer Processing ---
        # 1. Pass input through the attention sub-layer
        attn_output = self.attention(q_nodes, k_nodes, v_nodes, edge_index)

        # 2. Pass the *attention output* through the feed-forward sub-layer
        processed_output = self.fcn(attn_output)

        # --- Final Assembly ---
        # 3. Apply dropout to the result of the entire processing stack
        processed_output = self.dropout(processed_output)  # I might need to remove this since the Skel-IK paper does not use dropout

        # 4. Normalize the processed output
        norm_output = self.norm(processed_output)

        # 5. Add the final residual connection
        final_output = residual + (norm_output * update_mask)

        return final_output


class DecoderBlock(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout_rate: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),  # I might need to remove this since the Skel-IK paper does not use dropout
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)


class GNNPoseNetwork(nn.Module):
    def __init__(
        self, id_embedding_dim: int, state_encoder_dim: int, decoder_hidden_dim: int,
        decoder_dropout_rate: float, block_heads: int, joint_depth: int, limb_depth: int,
        body_depth: int, joint_feat_dim: int, limb_feat_dim: int, body_feat_dim: int,
        block_dropout_rate: float, joint_fcn_dim: int, limb_fcn_dim: int, body_fcn_dim: int,
    ):
        super().__init__()
        self.graph_builder = SkeletonGraphBuilder()

        self.num_limbs = len(self.graph_builder.limb_map_def)
        self.num_body_parts = len(self.graph_builder.body_map_def)

        # --- Initial projection for the state features ---
        self.initial_state_proj = nn.Linear(state_encoder_dim, joint_feat_dim)
        self.limb_id_embedding = nn.Embedding(self.num_limbs, id_embedding_dim)
        self.body_id_embedding = nn.Embedding(self.num_body_parts, id_embedding_dim)
        self.limb_fuse_proj = nn.Linear(limb_feat_dim + limb_feat_dim, limb_feat_dim)
        self.joint_fuse_proj = nn.Linear(joint_feat_dim + joint_feat_dim, joint_feat_dim)

        # -- ENCODER Layers
        self.down_joint_layers = nn.ModuleList([GraphTransformerBlock(id_embedding_dim, id_embedding_dim, joint_feat_dim, joint_fcn_dim, block_heads, block_dropout_rate) for _ in range(joint_depth // 2)])
        self.down_limb_layers = nn.ModuleList([GraphTransformerBlock(id_embedding_dim, id_embedding_dim, limb_feat_dim, limb_fcn_dim, block_heads, block_dropout_rate) for _ in range(limb_depth // 2)])

        # -- BOTTLENECK Layers
        self.body_layers = nn.ModuleList([GraphTransformerBlock(id_embedding_dim, id_embedding_dim, body_feat_dim, body_fcn_dim, block_heads, block_dropout_rate) for _ in range(body_depth)])

        # -- DECODER Layers
        self.up_limb_layers = nn.ModuleList([GraphTransformerBlock(id_embedding_dim, id_embedding_dim, limb_feat_dim, limb_fcn_dim, block_heads, block_dropout_rate) for _ in range(limb_depth // 2)])
        self.up_joint_layers = nn.ModuleList([GraphTransformerBlock(id_embedding_dim, id_embedding_dim, joint_feat_dim, joint_fcn_dim, block_heads, block_dropout_rate) for _ in range(joint_depth // 2)])

        # -- Pooling / Unpooling Attention
        self.j2l_pool = GraphMHA(id_embedding_dim, id_embedding_dim, joint_feat_dim, limb_feat_dim, block_heads)
        self.l2b_pool = GraphMHA(id_embedding_dim, id_embedding_dim, limb_feat_dim, body_feat_dim, block_heads)
        self.b2l_unpool = GraphMHA(id_embedding_dim, id_embedding_dim, body_feat_dim, limb_feat_dim, block_heads)
        self.l2j_unpool = GraphMHA(id_embedding_dim, id_embedding_dim, limb_feat_dim, joint_feat_dim, block_heads)

        # -- Final Prediction Heads
        self.gpd_decoder = DecoderBlock(joint_feat_dim, decoder_hidden_dim, 3, decoder_dropout_rate)
        self.ikd_decoder = DecoderBlock(joint_feat_dim, decoder_hidden_dim, 6, decoder_dropout_rate)

    def forward(self, network_inputs: dict):
        state_features = network_inputs["state_features"]
        id_embeddings = network_inputs["id_embeddings"]

        batch_size, num_joints, _ = state_features.shape
        device = state_features.device
        graph = self.graph_builder()

        id_joint = id_embeddings.view(-1, id_embeddings.size(-1))
        id_limb = self.limb_id_embedding.weight.unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, self.limb_id_embedding.embedding_dim)
        id_body = self.body_id_embedding.weight.unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, self.body_id_embedding.embedding_dim)

        state_joint_initial = state_features.view(-1, state_features.size(-1))
        state_joint = self.initial_state_proj(state_joint_initial)

        # --- Prepare Batched Graph Data ---
        joint_offset = torch.arange(batch_size, device=device) * num_joints
        limb_offset = torch.arange(batch_size, device=device) * self.num_limbs
        body_offset = torch.arange(batch_size, device=device) * self.num_body_parts

        def _batch(edges, src_off, dst_off):
            src = edges[0].repeat(batch_size) + src_off.repeat_interleave(edges.size(1))
            dst = edges[1].repeat(batch_size) + dst_off.repeat_interleave(edges.size(1))
            return torch.stack([src, dst], dim=0)

        def _batch_map(b_map, offset):
            return b_map.repeat(batch_size) + offset.repeat_interleave(b_map.size(0))

        joint_edges = _batch(graph['joint_edges'], joint_offset, joint_offset)
        limb_edges = _batch(graph['limb_edges'], limb_offset, limb_offset)
        body_edges = _batch(graph['body_edges'], body_offset, body_offset)
        j2l_edges = _batch(graph['joint_to_limb_edges'], joint_offset, limb_offset)
        l2b_edges = _batch(graph['limb_to_body_edges'], limb_offset, body_offset)

        joint_to_limb_map = _batch_map(graph['joint_to_limb_map'], limb_offset)
        limb_to_body_map = _batch_map(graph['limb_to_body_map'], body_offset)

        # --- Create Initial Update Mask (M_0) ---
        c_ic_bit = id_embeddings[:, :, -1:].view(-1, 1)  # Shape: (B*N, 1)

        joint_update_mask_initial = 1.0 - c_ic_bit
        limb_update_mask_initial, _ = scatter_max(joint_update_mask_initial, joint_to_limb_map, dim=0, dim_size=batch_size * self.num_limbs)
        body_update_mask_initial, _ = scatter_max(limb_update_mask_initial, limb_to_body_map, dim=0, dim_size=batch_size * self.num_body_parts)

        def _update_mask(mask, edges, num_nodes):
            """
            Spreads the confidence mask to neighboring nodes.
            A node becomes confident if it or any of its neighbors were already confident.
            """
            # Find the confidence values of the source nodes for each edge
            source_node_confidence = mask[edges[0]]

            # Scatter max to the destination nodes. This finds all nodes that are neighbors of an already confident node.
            neighbor_confidence, _ = scatter_max(source_node_confidence, edges[1], dim=0, dim_size=num_nodes)

            # A node is confident if it was already confident OR its neighbor is confident.
            # The max operation is equivalent to a logical OR for binary masks.
            updated_mask = torch.max(mask, neighbor_confidence)
            return updated_mask

        # === ENCODER ===
        # 1. Joint Level
        evolving_joint_mask = joint_update_mask_initial
        for layer in self.down_joint_layers:
            state_joint = layer(id_joint, id_joint, state_joint, joint_edges, evolving_joint_mask)
            evolving_joint_mask = _update_mask(evolving_joint_mask, joint_edges, batch_size * num_joints)
        skip_joint = state_joint

        # 2. Pool Joint -> Limb
        state_limb = self.j2l_pool(id_limb, id_joint, state_joint, j2l_edges)

        # 3. Limb Level
        evolving_limb_mask = limb_update_mask_initial
        for layer in self.down_limb_layers:
            state_limb = layer(id_limb, id_limb, state_limb, limb_edges, evolving_limb_mask)
            evolving_limb_mask = _update_mask(evolving_limb_mask, limb_edges, batch_size * self.num_limbs)
        skip_limb = state_limb

        # 4. Pool Limb -> Body
        state_body = self.l2b_pool(id_body, id_limb, state_limb, l2b_edges)

        # === BOTTLENECK ===
        evolving_body_mask = body_update_mask_initial
        for layer in self.body_layers:
            state_body = layer(id_body, id_body, state_body, body_edges, evolving_body_mask)
            evolving_body_mask = _update_mask(evolving_body_mask, body_edges, batch_size * self.num_body_parts)

        # === DECODER ===
        # 1. Unpool Body -> Limb
        state_from_body = self.b2l_unpool(id_limb, id_body, state_body, l2b_edges.flip(0))
        state_limb = F.elu(self.limb_fuse_proj(torch.cat([state_from_body, skip_limb], dim=-1)))

        # 2. Limb Level
        for layer in self.up_limb_layers:
            state_limb = layer(id_limb, id_limb, state_limb, limb_edges, evolving_limb_mask)
            evolving_limb_mask = _update_mask(evolving_limb_mask, limb_edges, batch_size * self.num_limbs)

        # 3. Unpool Limb -> Joint
        state_from_limb = self.l2j_unpool(id_joint, id_limb, state_limb, j2l_edges.flip(0))
        state_joint = F.elu(self.joint_fuse_proj(torch.cat([state_from_limb, skip_joint], dim=-1)))

        # 4. Joint Level
        for layer in self.up_joint_layers:
            state_joint = layer(id_joint, id_joint, state_joint, joint_edges, evolving_joint_mask)
            evolving_joint_mask = _update_mask(evolving_joint_mask, joint_edges, batch_size * num_joints)

        # --- Prediction ---
        pred_positions_flat = self.gpd_decoder(state_joint)
        pred_rotations_flat = self.ikd_decoder(state_joint)

        # Reshape outputs back to batch format
        final_positions = pred_positions_flat.view(batch_size, num_joints, 3)
        final_rotations = pred_rotations_flat.view(batch_size, num_joints, 6)

        return final_positions, final_rotations
