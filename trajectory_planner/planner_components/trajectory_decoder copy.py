import torch.nn as nn
import torch
from trajectory_planner.planner_components.attention import Attention
from trajectory_planner.planner_components.pose_mlp import PoseDecoder, PoseEncoder
from trajectory_planner.planner_components.obs_encoder import ObsEncoder
from trajectory_planner.planner_components.diffusion_components import SinusoidalPosEmb

import math
from einops import rearrange
import numpy as np 


"""
Based on DiT policy: https://github.com/SudeepDasari/dit-policy/blob/main/data4robotics/models/diffusion.py
"""

class ZeroScaleMod(nn.Module):
    """
    From: https://github.com/SudeepDasari/dit-policy/blob/main/data4robotics/models/diffusion.py

    Applied AFTER attention/FFN as the residual gate.
    Zero init so block starts as identity.
    """
    def __init__(self, D):
        super().__init__()
        self.act = nn.SiLU()
        self.scale = nn.Linear(D, D)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)

    def forward(self, x, cond):
        c = self.act(cond)
        scale = self.scale(c)
        for _ in range(x.dim() - scale.dim()):
            scale = scale.unsqueeze(-2)
        return x * scale


class ShiftScaleMod(nn.Module):
    """
    From: https://github.com/SudeepDasari/dit-policy/blob/main/data4robotics/models/diffusion.py
    Applied BEFORE attention or FFN. Modulates the normalized input.
    """
    def __init__(self, D):
        super().__init__()
        self.act = nn.SiLU()
        self.scale = nn.Linear(D, D)
        self.shift = nn.Linear(D, D)

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.scale.weight)
        nn.init.xavier_uniform_(self.shift.weight)
        nn.init.zeros_(self.scale.bias)
        nn.init.zeros_(self.shift.bias)

    def forward(self, x, cond):
        c = self.act(cond)
        scale = self.scale(c)
        shift = self.shift(c)
        for _ in range(x.dim() - scale.dim()):
            scale = scale.unsqueeze(-2)
            shift = shift.unsqueeze(-2)
        return x * scale + shift


class AdaLN(nn.Module):
    """
    Normalizes and then scale, shift. Apply this before attention blocks to follow DiT arch 
    paper: https://arxiv.org/pdf/2212.09748
    
    returns: 
        - gamma, beta, alpha

        ! IMP: 
        - alpha is the scale term used in this method too 
    """
    def __init__(self, cond_dim, D):
        super().__init__()
        self.norm = nn.LayerNorm(D, elementwise_affine=False)
        self.silu = nn.SiLU()
        self.proj = nn.Linear(D, 3 * D)
        # zero init as per paper -> mlp is supposed to output 0 for alpha init
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, cond):
        """
        x: (B, T, K, D) 
        cond: (B, D)
        where 
            - T is timesteps 
            - K is k_items to denoise (robot + k-1 nearest objects)
        """
        terms = self.proj(self.silu(cond))  # (B, 3*D)
        gamma, beta, alpha = terms.chunk(3, dim=-1)
        out = self.norm(x) * (1 + gamma[:, None, None, :]) + beta[:, None, None, :]
        return (out, alpha)


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar diffusion timesteps into vector representations.
    Sinusoidal encoding -> learned MLP.
    From: https://github.com/ZhengYinan-AIR/Diffusion-Planner/blob/main/diffusion_planner/model/module/dit.py
    """
    def __init__(self, D, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, D, bias=True),
            nn.SiLU(),
            nn.Linear(D, D, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        t: (B,) — 1D tensor of timestep indices (can be fractional)
        dim: output dimension
        returns: (B, dim)
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        """
        t: (B,) — diffusion timestep
        returns: (B, D)
        """
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)


class FiLMLayer(nn.Module):
    """
    Produces scale and shift from the conditioning vector
    """
    def __init__(self, cond_dim, D):
        super().__init__()
        self.proj = nn.Linear(cond_dim, D * 2)

    def forward(self, x, cond):
        """
        x: (B, T, K, D) 
        cond: (B, D)
        where 
            - T is timesteps 
            - K is k_items to denoise (robot + k-1 nearest objects)
        """
        gamma, beta = self.proj(cond).chunk(2, dim=1)  # each should be (B, D)
        # Broadcast over T, K dims
        gamma = gamma[:, None, None, :]
        beta = beta[:, None, None, :]
        return gamma * x + beta
    

class MixerBlock(nn.Module):
    """
    from: https://github.com/ZhengYinan-AIR/Diffusion-Planner/blob/main/diffusion_planner/model/module/mixer.py
    """
    def __init__(self, tokens_mlp_dim, channels_mlp_dim, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels_mlp_dim)
        self.channels_mlp = nn.Sequential(
            nn.Linear(channels_mlp_dim, channels_mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels_mlp_dim, channels_mlp_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(channels_mlp_dim)
        self.tokens_mlp = nn.Sequential(
            nn.Linear(tokens_mlp_dim, tokens_mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(tokens_mlp_dim, tokens_mlp_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # ! Come back and check shapes here
        y = self.norm1(x)
        y = y.permute(0, 2, 1)
        y = self.tokens_mlp(y)
        y = y.permute(0, 2, 1)
        x = x + y
        y = self.norm2(x)
        return x + self.channels_mlp(y)


class SelfAttentionBlock(nn.Module):
    def __init__(self, D, num_heads, dim_feedforward=None, dropout=0.1):
        super().__init__()

        if dim_feedforward is None:
            dim_feedforward = 4 * D

        self.self_attn = Attention(D, num_heads, dropout)
        self.norm1 = nn.LayerNorm(D)
        self.norm2 = nn.LayerNorm(D)

        self.linear1 = nn.Linear(D, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, D)
        self.act = nn.GELU()

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x, pos=None):
        # ! TODO: add shape 
        if pos is None:
            x_pos = x
        else:
            x_pos = x + pos[None, :, :]
        
        x = self.norm1(x + self.dropout1(self.self_attn(x_pos)))

        # FFN
        x2 = self.linear2(self.dropout2(self.act(self.linear1(x))))
        x = self.norm2(x + self.dropout3(x2))
        return x


class ObstacleRayEncoder(nn.Module):
    def __init__(self, D, dropout=0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(2, D),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(D, D),
            nn.Dropout(dropout),
        )

    def forward(self, rays):
        """
        rays: (B, N_rays, 2) -> each ray's (dx, dy) hit point
        returns: (B, N_rays, D) -> one token per ray
        """
        return self.proj(rays)
    
# class ObstacleRayEncoder(nn.Module):
#     """
#     Enocde ray cast obstacle distances via MLP mixer 
#     similar to: https://arxiv.org/pdf/2501.15564

#     Input: (B, n_rays, 2) -> 2 comes from dx, dy from the robot at current timestep 
#     Output: (B, 1, D) -> single summary token 
#     """
#     def __init__(self, n_rays, D, channels_dim=64, tokens_dim=32, depth=2, dropout=0.1):
#         super().__init__()
#         self.channel_proj = nn.Sequential(
#             nn.Linear(2, channels_dim),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(channels_dim, channels_dim),
#             nn.Dropout(dropout)
#         )
#         self.token_proj = nn.Sequential(
#             nn.Linear(n_rays, tokens_dim),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(channels_dim, channels_dim),
#             nn.Dropout(dropout)
#         )
#         self.blocks = nn.ModuleList([
#             MixerBlock(tokens_dim, channels_dim, dropout) for _ in range(depth)
#         ])
#         self.norm = nn.LayerNorm(channels_dim)
#         self.out_proj = nn.Sequential(
#             nn.Linear(channels_dim, D),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(D, D),
#             nn.Dropout(dropout)
#         )
    
#     def forward(self, rays):
#         """
#         rays: (B, N_rays, 2)
#         returns: (B, 1, D)
#         """
#         x = self.channel_proj(rays)  # (B, N_rays, channels_dim)
#         x = rearrange(x, "B N_rays channels_dim -> B channels_dim N_rays")
#         x = self.token_proj(x) 
#         x = rearrange(x, "B channels_dim tokens_dim -> B tokens_dim channels_dim")
#         for block in self.blocks:
#             x = block(x)
#         x = x.mean(dim=1)  # (B, channels_dim)
#         x = self.out_proj(self.norm(x))  # (B, D)
#         return x[:, None, :]
    

class MovableObjEncoder(nn.Module):
    """
    Encode other movable object positions

    Input: (B, N_movable, 2) -> 2 from (x, y) per object (relative positions)
    Output: (B, N_movable, D) -> one token per object
    """
    def __init__(self, D, dropout=0.1):
        super().__init__()
        self.D = D
        self.proj = nn.Sequential(
            nn.Linear(2, D),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(D, D),
            nn.Dropout(dropout)
        )

    def forward(self, positions):
        """
        args: positions: (B, N_movable, 2)
        returns: (B, N_movable, D)
        """
        return self.proj(positions)


class ContextEncoder(nn.Module):
    """
    Scene context encoder -> produces tokens that are used for cross-attn in the decoder 

    Encodes: 
        - Static obstacle ray-cast points w/ MLP mixer -> 1 summary token
        - Movable object positions w/ MLP -> N_movable tokens (1 per movable object)
            ! may change this to MLP mixer
    
    Fuses all tokens w/ self-attn
    """
    def __init__(self, D, n_rays, n_movable, num_heads=6, fusion_depth=2, dropout=0.1):
        super().__init__()
        self.D = D 
        self.n_scene_tokens = 1 + n_movable

        self.obstacle_encoder = ObstacleRayEncoder(D=D, dropout=dropout)
        self.movable_encoder = MovableObjEncoder(D=D, dropout=dropout)

        # position emb: (x, y, one_hot_encoding for type) -> D
        # ex:
            # obstacle_summary: [x, y, 1, 0]
            # movable_box: [x, y, 0, 1]
        self.pos_emb = nn.Linear(4, D)

        # self attn over all scene tokens 
        self.fusion = nn.ModuleList([
            SelfAttentionBlock(D, num_heads, dropout=dropout) for _ in range(fusion_depth)
        ])
        self.fusion_norm = nn.LayerNorm(D)

    def forward(self, obstacle_rays, movable_positions):
        """
        args:
            - obstacle_rays: (B, N_rays, 2) -> ray cast hit points relative to robot at current timestep
            - movable_positions: (B, N_movable, 2) -> other box positions, also relative to robot at current timestep

        returns: scene_tokens (B, N_scene, D)
        """
        B = obstacle_rays.shape[0]
        N_rays = obstacle_rays.shape[1]
        N_mov = movable_positions.shape[1]

        obs_tokens = self.obstacle_encoder(obstacle_rays)  # (B, N_rays, D)
        mov_tokens = self.movable_encoder(movable_positions)  # (B, N_movable, D)
        scene_tokens = torch.cat([obs_tokens, mov_tokens], dim=1)

        # position embedds
        # for the rays (static obs)
        ray_type = torch.zeros(B, N_rays, 2, device=obstacle_rays.device)
        ray_type[:, :, 0] = 1.0
        ray_pos = torch.cat([obstacle_rays, ray_type], dim=-1)  # (B, N_rays, 4)

        # for the movable boxes
        mov_type = torch.zeros(B, N_mov, 2, device=movable_positions.device)
        mov_type[:, :, 1] = 1.0
        mov_pos = torch.cat([movable_positions, mov_type], dim=-1)  # (B, N_movable, 4)

        # all scene tokens 
        all_pos = torch.cat([ray_pos, mov_pos], dim=1)  # (B, N_rays + N_movable, 4)
        scene_tokens = scene_tokens + self.pos_emb(all_pos)

        for block in self.fusion:
            scene_tokens = block(scene_tokens)
        
        out = self.fusion_norm(scene_tokens)
        return out 

# ! CLAUDE did everything below here, check this 
class DiTBlock(nn.Module):
    """
    DiT block for NPIN trajectory denoising.
    Uses ShiftScaleMod (xavier init) before and ZeroScaleMod (zero init) after
    for the adaLN-modulated path, matching Dasari et al.'s dit-policy.
    Cross-attention follows Diffusion Planner: no residual, no gate.
    """
    def __init__(self, D, num_heads, dropout=0.0, mlp_ratio=4.0):
        super().__init__()
        mlp_hidden = int(D * mlp_ratio)

        # --- adaLN self-attention ---
        self.norm1 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(D, num_heads, dropout, batch_first=True)
        self.attn_mod1 = ShiftScaleMod(D)   # before: xavier init
        self.attn_mod2 = ZeroScaleMod(D)    # after: zero init (gate)

        # --- adaLN FFN ---
        self.norm2 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.mlp1 = nn.Sequential(
            nn.Linear(D, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, D),
        )
        self.ffn_mod1 = ShiftScaleMod(D)    # before: xavier init
        self.ffn_mod2 = ZeroScaleMod(D)     # after: zero init (gate)

        # --- Cross-attention to scene (no residual, no gate, no adaLN) ---
        self.norm3 = nn.LayerNorm(D)
        self.cross_attn = nn.MultiheadAttention(D, num_heads, dropout, batch_first=True)

        # --- FFN after cross-attention (no residual) ---
        self.norm4 = nn.LayerNorm(D)
        self.mlp2 = nn.Sequential(
            nn.Linear(D, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, D),
        )

        self.reset_parameters()

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # Re-apply mod-specific inits
        self.attn_mod1.reset_parameters()
        self.attn_mod2.reset_parameters()
        self.ffn_mod1.reset_parameters()
        self.ffn_mod2.reset_parameters()

    def forward(self, x, cross_c, y, attn_mask=None):
        """
        x: (B, K, D) — object trajectory tokens
        cross_c: (B, N_scene, D) — scene context
        y: (B, D) — adaLN conditioning
        attn_mask: (B, K) bool — optional padding mask
        """
        # 1. adaLN self-attention (residual + gate)
        x2 = self.attn_mod1(self.norm1(x), y)
        x2 = self.self_attn(x2, x2, x2, key_padding_mask=attn_mask)[0]
        x = self.attn_mod2(x2, y) + x

        # 2. adaLN FFN (residual + gate)
        x2 = self.ffn_mod1(self.norm2(x), y)
        x2 = self.mlp1(x2)
        x = self.ffn_mod2(x2, y) + x

        # 3. Cross-attention to scene (with residual)
        x = x + self.cross_attn(self.norm3(x), cross_c, cross_c)[0]

        # 4. FFN after cross-attention (with residual)
        x = x + self.mlp2(self.norm4(x))

        return x


class FinalLayer(nn.Module):
    """
    Final output layer: ShiftScaleMod modulation + MLP projection.
    """
    def __init__(self, D, output_dim):
        super().__init__()
        self.norm_final = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.mod = ShiftScaleMod(D)
        self.proj = nn.Sequential(
            nn.Linear(D, D * 4, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(D * 4, output_dim, bias=True),
        )
        self.reset_parameters()

    def reset_parameters(self):
        self.mod.reset_parameters()
        # Zero-init final projection so output starts at zero
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x, y):
        """
        x: (B, K, D)
        y: (B, D)
        returns: (B, K, output_dim)
        """
        x = self.mod(self.norm_final(x), y)
        return self.proj(x)


class TrajDecoder(nn.Module):
    """
    DiT-style trajectory decoder for NPIN tasks.

    Architecture (following Diffusion Planner, Zheng et al. ICLR 2025):
        Scene encoder: obstacle rays (MLP) + movable objects (MLP) → fused scene tokens
        Input projection: per-object flattened trajectory → token
        Decoder: DiT blocks (adaLN self-attn + cross-attn to scene)
        Output: FinalLayer → predicted poses

    Input:
        noised_traj: (B, K, Ta*pose_dim) — flattened per-object future trajectories
        diffusion_t: (B,) — diffusion timestep
        target_xy: (B, 2) — target object position, anchor-relative
        goal_xy: (B, 2) — goal position, anchor-relative
        skill_token: (B,) — skill index
        obstacle_rays: (B, N_rays, 2) — ray-cast hit points, anchor-relative
        movable_positions: (B, N_movable, 2) — other object positions, anchor-relative

    Output:
        (B, K, Ta*pose_dim)
    """
    def __init__(self,
                 num_skills,
                 D=192,
                 num_heads=6,
                 num_layers=3,
                 n_future_steps=4,
                 pose_dim=2,
                 n_rays=32,
                 n_movable=3,
                 K=2,
                 dropout=0.1,
                 encoder_dropout=0.1,
                 encoder_fusion_depth=2,
                 mlp_ratio=4.0,
                 ):
        super().__init__()

        self.D = D
        self.K = K
        self.n_future_steps = n_future_steps
        self.pose_dim = pose_dim
        self.output_dim = n_future_steps * pose_dim

        # ===== Scene Encoder (for cross-attention context) =====
        self.scene_encoder = ContextEncoder(
            D=D,
            n_rays=n_rays,
            n_movable=n_movable,
            num_heads=num_heads,
            fusion_depth=encoder_fusion_depth,
            dropout=encoder_dropout,
        )

        # ===== Input projection: flattened trajectory → token =====
        self.preproj = nn.Sequential(
            nn.Linear(self.output_dim, 512),
            nn.GELU(),
            nn.Linear(512, D),
        )

        # ===== Agent type embedding (robot=0, target=1) =====
        self.agent_embedding = nn.Embedding(K, D)

        # ===== adaLN conditioning =====
        self.target_goal_mlp = nn.Sequential(
            nn.Linear(4, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.skill_embed = nn.Embedding(num_skills, D)
        self.t_embedder = TimestepEmbedder(D)

        # ===== Decoder blocks =====
        self.blocks = nn.ModuleList([
            DiTBlock(D, num_heads, dropout, mlp_ratio)
            for _ in range(num_layers)
        ])

        # ===== Output =====
        self.final_layer = FinalLayer(D, self.output_dim)

        self._init_weights()

        n_params = sum(p.numel() for p in self.parameters())
        print(f"NPIN TrajDecoder: {n_params:,} parameters")

    def _init_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.apply(_basic_init)

        # Re-apply mod-specific inits (overrides xavier on ZeroScaleMod)
        for block in self.blocks:
            block.reset_parameters()
        self.final_layer.reset_parameters()

        # Normal init on embeddings
        nn.init.normal_(self.agent_embedding.weight, std=0.02)
        nn.init.normal_(self.skill_embed.weight, std=0.02)

        # Normal init on timestep MLP
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

    def forward(self,
                noised_traj: torch.Tensor,
                diffusion_t: torch.Tensor,
                target_xy: torch.Tensor,
                goal_xy: torch.Tensor,
                skill_token: torch.Tensor,
                obstacle_rays: torch.Tensor,
                movable_positions: torch.Tensor,
                ):
        """
        Args:
            noised_traj: (B, K, Ta*pose_dim) — flattened noised future trajectories
            diffusion_t: (B,) — diffusion timestep
            target_xy: (B, 2) — target position, anchor-relative
            goal_xy: (B, 2) — goal position, anchor-relative
            skill_token: (B,) — skill vocab index
            obstacle_rays: (B, N_rays, 2) — ray-cast points, anchor-relative
            movable_positions: (B, N_movable, 2) — other objects, anchor-relative
        Returns:
            (B, K, Ta*pose_dim)
        """
        B, K, _ = noised_traj.shape

        # ===== Scene context for cross-attention =====
        scene_tokens = self.scene_encoder(obstacle_rays, movable_positions)  # (B, N_scene, D)

        # ===== Trajectory tokens =====
        x = self.preproj(noised_traj)  # (B, K, D)
        agent_ids = torch.arange(K, device=x.device)
        x = x + self.agent_embedding(agent_ids)[None, :, :]  # (B, K, D)

        # ===== adaLN conditioning =====
        tg_cond = self.target_goal_mlp(torch.cat([target_xy, goal_xy], dim=-1))  # (B, D)
        y = tg_cond + self.skill_embed(skill_token) + self.t_embedder(diffusion_t)  # (B, D)

        # ===== Decoder =====
        for block in self.blocks:
            x = block(x, scene_tokens, y)

        # ===== Output =====
        return self.final_layer(x, y)  # (B, K, Ta*pose_dim)







# OLDD TOO 
# class ObsSelfAttnEncoder(nn.Module):
#     """
#     post norm self attention encoder and the positional encoding is added to input at every layer
#     """
#     def __init__(self, D, num_heads, dim_feedforward=None, dropout=0.1):
#         super().__init__()

#         if dim_feedforward is None:
#             dim_feedforward = 4 * D

#         self.self_attn = Attention(D, num_heads, dropout)
#         self.norm1 = nn.LayerNorm(D)
#         self.norm2 = nn.LayerNorm(D)

#         self.linear1 = nn.Linear(D, dim_feedforward)
#         self.linear2 = nn.Linear(dim_feedforward, D)
#         self.act = nn.GELU()

#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#         self.dropout3 = nn.Dropout(dropout)

#     def reset_parameters(self):
#         for p in self.parameters():
#             if p.dim() > 1:
#                 nn.init.xavier_uniform_(p)

#     def forward(self, x, pos):
#         """
#         args: 
#             x: (B, N_spatial, D) observation tokens 
#             pos: (N_spatial, D) positional encoding -> added to each layer
#         returns: (B, N_spatial, D)
#         """
#         x_pos = x + pos[None, :, :]
#         x = self.norm1(x + self.dropout1(self.self_attn(x_pos)))

#         # FFN
#         x2 = self.linear2(self.dropout2(self.act(self.linear1(x))))
#         x = self.norm2(x + self.dropout3(x2))
#         return x


# class ObsTransformerEncoder(nn.Module):
#     """
#     stack of the self attention blocks above -> do it on obs tokens 

#     returns: per-layer outputs for the decoder blocks 
#     """
#     def __init__(self, D, num_heads, num_layers, dropout=0.1):
#         super().__init__()
#         # ! note double check shape later
#         self.pos_enc = SinusoidalPosEmb(D)
#         self.layers = nn.ModuleList(
#             [ObsSelfAttnEncoder(D, num_heads, dropout=dropout) for _ in range(num_layers)]
#         )
    
#     def forward(self, x):
#         """
#         args:
#             - x: (B, N_spatial, D) tokens from ObsEncoder 
#             ! NOTE: ObsEncoder is a CNN that maps mask/maps to tokens 
#                 ! -> DONT confuse it with the above transformer encoder
#         returns: list of (B, N_spatial, D), one per layer
#         """
#         N = x.shape[1]
#         pos = self.pos_enc(torch.arange(N, device=x.device))  # (N, D)

#         outputs = []
#         for layer in self.layers:
#             x = layer(x, pos)
#             outputs.append(x)

#         return outputs


# class TrajDecoderBlock(nn.Module):
#     """
#     info: 
#         - no cross attention -> obs enters through cond vector 
#         - Adapted this for multi object trajectories:
#             1. Temporal self-attention (per object across horizon timesteps)
#             2. Spatial self-attention (per timestep across the K objects)
#     """
#     def __init__(self, D, num_heads, dim_feedforward=None, dropout=0.1):
#         super().__init__()

#         if dim_feedforward is None:
#             dim_feedforward = 4 * D

#         # temp self attn 
#         self.temporal_attn = Attention(D, num_heads, dropout)
#         self.norm_temporal = nn.LayerNorm(D, elementwise_affine=False)
#         self.temporal_mod1 = ShiftScaleMod(D)
#         self.temporal_mod2 = ZeroScaleMod(D)
#         self.temporal_drop = nn.Dropout(dropout)

#         # spatial self attn
#         self.spatial_attn = Attention(D, num_heads, dropout)
#         self.norm_spatial = nn.LayerNorm(D, elementwise_affine=False)
#         self.spatial_mod1 = ShiftScaleMod(D)
#         self.spatial_mod2 = ZeroScaleMod(D)
#         self.spatial_drop = nn.Dropout(dropout)

#         # FFN
#         self.norm_ffn = nn.LayerNorm(D, elementwise_affine=False)
#         self.linear1 = nn.Linear(D, dim_feedforward)
#         self.linear2 = nn.Linear(dim_feedforward, D)
#         self.act = nn.GELU()
#         self.ffn_mod1 = ShiftScaleMod(D)
#         self.ffn_mod2 = ZeroScaleMod(D)
#         self.ffn_drop1 = nn.Dropout(dropout)
#         self.ffn_drop2 = nn.Dropout(dropout)

#     def reset_parameters(self):
#         for p in self.parameters():
#             if p.dim() > 1:
#                 nn.init.xavier_uniform_(p)

#         self.temporal_mod1.reset_parameters()
#         self.temporal_mod2.reset_parameters()
#         self.spatial_mod1.reset_parameters()
#         self.spatial_mod2.reset_parameters()
#         self.ffn_mod1.reset_parameters()
#         self.ffn_mod2.reset_parameters()

#     def forward(self, pose_tokens, cond):
#         """
#         args:  
#             - pose_tokens: (B, T, K, D)
#             - cond: (B, D) -> NOTE: should already combine the conditioning terms in the embedding space 
#         returns: (B, T, K, D)
#         """
#         B, T, K, D = pose_tokens.shape

#         # temporal self attn
#         x = rearrange(pose_tokens, "B T K D -> (B K) T D")
#         # ! IF issues, come back to this
#         cond_t = cond[:, None, :].expand(B, K, D).reshape(B * K, D)
#         x2 = self.temporal_mod1(self.norm_temporal(x), cond_t)
#         x2 = self.temporal_attn(x2)
#         x = self.temporal_mod2(self.temporal_drop(x2), cond_t) + x

#         x = rearrange(x, "(B K) T D -> B T K D", B=B, K=K)

#         # spatial self attention
#         x = rearrange(x, "B T K D -> (B T) K D")
#         cond_s = cond[:, None, :].expand(B, T, D).reshape(B * T, D)
#         x2 = self.spatial_mod1(self.norm_spatial(x), cond_s)
#         x2 = self.spatial_attn(x2)
#         x = self.spatial_mod2(self.spatial_drop(x2), cond_s) + x

#         x = rearrange(x, "(B T) K D -> B T K D", B=B, T=T)

#         # FFN
#         x_flat = rearrange(x, "B T K D -> (B T K) D")
#         cond_f = cond[:, None, None, :].expand(B, T, K, D).reshape(B * T * K, D)
#         x2 = self.ffn_mod1(self.norm_ffn(x_flat), cond_f)
#         x2 = self.linear2(self.ffn_drop1(self.act(self.linear1(x2))))
#         x2 = self.ffn_mod2(self.ffn_drop2(x2), cond_f)
#         x_flat = x2 + x_flat

#         x = rearrange(x_flat, "(B T K) D -> B T K D", B=B, T=T, K=K)
#         return x

# class FinalLayer(nn.Module):
#     """
#     adaLN modulation + linear projection to output dim.
#     All parameters zero-initialized so model output starts at zero.
#     """
#     def __init__(self, D, out_dim):
#         super().__init__()
#         self.norm = nn.LayerNorm(D, elementwise_affine=False)
#         self.linear = nn.Linear(D, out_dim, bias=True)
#         self.adaLN_mod = nn.Sequential(
#             nn.SiLU(),
#             nn.Linear(D, 2 * D, bias=True),
#         )

#     def reset_parameters(self):
#         for p in self.parameters():
#             nn.init.zeros_(p)

#     def forward(self, x, cond):
#         """
#         x: (B, T, K, D)
#         cond: (B, D)
#         returns: (B, T, K, out_dim)
#         """
#         shift, scale = self.adaLN_mod(cond).chunk(2, dim=-1)  # each (B, D)
#         x = self.norm(x) * scale[:, None, None, :] + shift[:, None, None, :]
#         x = self.linear(x)
#         return x


# class TrajDecoder(nn.Module):
#     """
#     Trajectory decoder for multi-object NPIN planning.

#     Architecture: shoutout claude for diagram
#         - top part: conditioning channel
#         - bottom part: poses -> pose tokens mapped by a PoseEncoder
#         CNN → spatial tokens → Transformer encoder (per-layer outputs)
#                                         ↓ mean pool per layer
#         Noised poses → pose tokens → Transformer decoder (adaLN modulated)
#                                         ↓
#                                    FinalLayer → noise prediction

#     Input:
#         - tau_t (B, Ta, K, 3) noised future deltas
#         - history (B, To, K, 3) clean past deltas
#         - occ_maps (B, 4, H, W) binary occupancy maps and target and goal: (distance transform heatmaps OR binary masks w/ a drawn circle)
#         - skill_token (B,) skill index
#         - diffusion_t (B,) diffusion timestep
#     Output: noise prediction (B, Ta, K, 3)
#     """
#     def __init__(self,
#                  num_skills,
#                  D=256,
#                  num_heads=8,
#                  num_layers=6,
#                  n_obs_steps=2,
#                  n_future_steps=4,
#                  k_items=5,
#                  obs_encoder_in_channels=4,
#                  use_history=True,
#                  dropout=0.1,
#                  ):
#         super().__init__()

#         self.D = D
#         self.k_items = k_items
#         self.use_history = use_history
#         self.n_obs_steps = n_obs_steps if use_history else 0
#         self.n_future_steps = n_future_steps
#         self.window_size = self.n_obs_steps + n_future_steps
#         self.tau_t_start = self.n_obs_steps

#         # conditioning path 
#         self.obs_cnn = ObsEncoder(in_channels=obs_encoder_in_channels, D=D)  # (B, 4, H, W) -> (B, N_spatial, D)
#         self.obs_transformer = ObsTransformerEncoder(D, num_heads, num_layers, dropout=dropout)

#         # denoising poses path
#         self.pose_encoder = PoseEncoder(in_dim=3, D=D)
#         # self.window_pos_embed = nn.Embedding(self.window_size, D)  # to id the temporal position in window

#         # Learned decoder positional encoding
#         # from attached paper/code above 
#         self.dec_pos = nn.Parameter(
#             torch.empty(1, self.window_size, 1, D), requires_grad=True
#         )
#         nn.init.xavier_uniform_(self.dec_pos.data.view(-1, D))

#         # more conditioning terms 
#         self.skill_embed = nn.Embedding(num_skills, D)
#         self.timestep_embed = nn.Sequential(
#             SinusoidalPosEmb(D),
#             nn.Linear(D, D * 4),
#             nn.GELU(),
#             nn.Linear(D * 4, D),
#         )

#         self.decoder_blocks = nn.ModuleList([
#             TrajDecoderBlock(D, num_heads, dropout=dropout)
#             for _ in range(num_layers)
#         ])

#         self.final_layer = FinalLayer(D, out_dim=3)

#         n_params = sum(p.numel() for p in self.parameters())
#         print(f"TrajDecoder: {n_params:,} parameters")

#     def forward(self,
#                 tau_t : torch.Tensor,
#                 history : torch.Tensor,
#                 occ_maps : torch.Tensor,
#                 skill_token : torch.Tensor,
#                 diffusion_t : torch.Tensor):
#         B, Ta, K = tau_t.shape[:3]
#         To = self.n_obs_steps
#         T = self.window_size

#         # encode obs
#         obs_tokens = self.obs_cnn(occ_maps)  # (B, N_spatial, D)
#         enc_layer_outputs = self.obs_transformer(obs_tokens)  # list of (B, N_spatial, D)

#         # # encode poses
#         # if self.use_history and history is not None:
#         #     window = torch.cat([history, tau_t], dim=1)  # (B, To+Ta, K, 3)
#         # else:
#         #     window = tau_t  # (B, Ta, K, 3)

#         # Encode history into a summary vector
#         hist_flat = rearrange(history, "B To K P -> (B To K) P")
#         hist_tokens = self.pose_encoder(hist_flat)
#         hist_tokens = rearrange(hist_tokens, "(B To K) D -> B (To K) D", B=B, To=To, K=K)
#         hist_summary = hist_tokens.mean(dim=1)  # (B, D)

#         x = rearrange(tau_t, "B Ta K P -> (B Ta K) P")
#         x = self.pose_encoder(x)
#         x = rearrange(x, "(B Ta K) D -> B Ta K D", B=B, Ta=Ta, K=K)

#         # add positional embeddings
#         # pos_ids = torch.arange(T, device=x.device)
#         x = x + self.dec_pos[:, :Ta, :, :]

#         # Decoder: receives per-layer conditioning from encoder
#         skill_cond = self.skill_embed(skill_token)  # (B, D)
#         time_cond = self.timestep_embed(diffusion_t)  # (B, D)

#         for block, enc_output in zip(self.decoder_blocks, enc_layer_outputs):
#             obs_summary = enc_output.mean(dim=1)  # (B, D)
#             # cond = obs_summary + skill_cond + time_cond + hist_summary  # (B, D)
#             cond = obs_summary + skill_cond + time_cond  # (B, D)
#             x = block(x, cond)

#         # Output -> noise pred for all Ta steps
#         final_obs = enc_layer_outputs[-1].mean(dim=1)
#         # final_cond = final_obs + skill_cond + time_cond + hist_summary
#         final_cond = final_obs + skill_cond + time_cond
#         noise_pred = self.final_layer(x, final_cond)  # (B, Ta, K, 3)
#         return noise_pred


# OLD: 
# class TrajDecoderBlock(nn.Module):
#     """
#     Decoder Block:
#         1. Causal self-attention of the poses over time (per object)
#         2. Self-attention across objects (per timestep)
#         3. Cross-attention: pose tokens will query the obs_embedding 
#         4. FiLM conditioning (skill + diffusion timestep)
#         5. Fully connected mlp
#     Args
#         - cond_dim: dim for conditioning terms
#         - D: embedding dim
#         - num_heads: num attention heads
#         - k_items: num of items to denoise (robot + k-1 nearest objects)
#     """
#     def __init__(self, cond_dim : int, D : int, num_heads : int, k_items : int, dropout=0.0):
#         super().__init__()

#         # each object attends to its own poses over the ENTIRE window (not causal)
#         # info in the left, center, right neighbor, and history (if applicable)
#         self.temporal_attn = Attention(D, num_heads, dropout)

#         # self-attn across objects at each timestep 
#         self.spatial_attn = Attention(D, num_heads, dropout)

#         # # cross-attn
#         # self.cross_attn = Attention(D, num_heads, dropout)

#         # self.film = FiLMLayer(cond_dim=D, D=D)
#         self.net = nn.Sequential(
#             # nn.LayerNorm(D),
#             nn.Linear(D, D * 4),
#             nn.GELU(),
#             nn.Linear(D * 4, D),
#             nn.Dropout(dropout),
#         )

#         self.adaLN_temporal = AdaLN(cond_dim, D)
#         self.adaLN_spatial = AdaLN(cond_dim, D)
#         # self.adaLN_cross = AdaLN(cond_dim, D)
#         self.adaLN_mlp = AdaLN(cond_dim, D)
#         # self.norm_temporal = nn.LayerNorm(D)
#         # self.norm_spatial = nn.LayerNorm(D)
#         # self.norm_cross = nn.LayerNorm(D)

#     def forward(self, pose_tokens : torch.Tensor, spatial_tokens : torch.Tensor, cond : torch.Tensor):
#         """
#         Args
#             pose_tokens: (B, T, K, D)
#             spatial_tokens: (B, N_spatial, D) where N_spatial depends on the map's size
#             cond: (B, D) (already encoded)
#         Return
#             (B, T, K, D)
#         """
#         B, T, K, D = pose_tokens.shape

#         # for pose tokens
#         # self-attn over time (so collapse the K-items dim)
#         resid = pose_tokens
#         (x, alpha_temporal) = self.adaLN_temporal(pose_tokens, cond)
#         x = rearrange(x, "B T K D -> (B K) T D")
#         x = self.temporal_attn(x)
#         x = rearrange(x, "(B K) T D -> B T K D", B=B, K=K)
#         x = (x * alpha_temporal[:, None, None, :]) + resid

#         # self-attn across objects (so collapse the time dim)
#         resid = x
#         (x, alpha_spatial) = self.adaLN_spatial(x, cond)
#         x = rearrange(x, "B T K D -> (B T) K D")
#         x = self.spatial_attn(x)
#         x = rearrange(x, "(B T) K D -> B T K D", B=B, T=T)
#         x = (x * alpha_spatial[:, None, None, :]) + resid

#         # # cross attn w/ spatial tokens 
#         # resid = x
#         # (x, alpha_cross) = self.adaLN_cross(x, cond)
#         # x = rearrange(x, "B T K D -> B (T K) D")
#         # x = self.cross_attn(x, context=spatial_tokens)
#         # x = rearrange(x, "B (T K) D -> B T K D", T=T, K=K)
#         # x = (x * alpha_cross[:, None, None, :]) + resid

#         # # TODO: check if film is done in the right location? Move it more upstream? 
#         # x = self.film(x, cond)

#         resid = x
#         (x, alpha_mlp) = self.adaLN_mlp(x, cond)
#         x = rearrange(x, "B T K D -> B (T K) D")
#         x = self.net(x)
#         x = rearrange(x, "B (T K) D -> B T K D", T=T, K=K)
#         x = (x * alpha_mlp[:, None, None, :]) + resid

#         return x

# class TrajDecoder(nn.Module):
#     """
#     Full model. 
#     ! Processes all Ta future steps at once 

#     Inputs: 
#         - poses: [hist_1, ..., hist_To, left, center, right]
#         where each element is (3, K) (To is horizon of past obs history to include for conditioning)
#         - occupancy maps + skill token + diffusion timestep
#     Output: predicted correlated noise (tilde_eps) for ALL Ta frames: (B, Ta, K, 3)
#     """
#     def __init__(self, 
#                  D : int = 256, 
#                  num_heads : int = 8,
#                  num_layers : int = 4, 
#                  n_obs_steps : int = 2,
#                  n_future_steps : int = 4,
#                  k_items : int = 5,
#                  num_skills : int = 3,
#                  obs_encoder_in_channels : int = 4,
#                  use_history : bool = False,
#                  dropout=0.0,
#                  ):
#         super().__init__()

#         self.D = D
#         self.k_items = k_items
#         self.use_history = use_history 
#         self.n_obs_steps = n_obs_steps if use_history else 0
#         self.n_future_steps = n_future_steps
#         self.window_size = self.n_obs_steps + n_future_steps
#         # self.window_size = self.n_obs_steps + 3  # 3 cuz left, center, right always
#         # self.center_idx = self.n_obs_steps + 1
#         self.tau_t_start = self.n_obs_steps

#         # encoders
#         self.obs_encoder = ObsEncoder(in_channels=obs_encoder_in_channels, D=D)
#         self.pose_encoder = PoseEncoder(in_dim=3, D=D)
#         self.pose_decoder = PoseDecoder(D=D, out_dim=3)

#         # window positional embedding (model needs to know which element is left, center, and right)
#         self.window_pos_embed = nn.Embedding(self.window_size, D)

#         # conditioning stuff
#         self.skill_embed = nn.Embedding(num_skills, D)
#         self.timestep_embed = nn.Sequential(
#             SinusoidalPosEmb(D),
#             nn.Linear(D, D * 4),
#             nn.GELU(),
#             nn.Linear(D * 4, D)
#         )

#         self.blocks = nn.ModuleList([])
#         for _ in range(num_layers):
#             self.blocks.append(TrajDecoderBlock(cond_dim=D, D=D, num_heads=num_heads, k_items=k_items, dropout=dropout))
#         self.final_adaLN = AdaLN(cond_dim=D, D=D)

#     def forward(self,
#                 tau_t : torch.Tensor,
#                 history : torch.Tensor,
#                 occ_maps : torch.Tensor,
#                 skill_token : torch.Tensor,
#                 diffusion_t : torch.Tensor):
#         """
#         Args:
#             tau_t: (B, Ta, K, 3)
#             history: (B, To, K, 3), clean past observations
#             occ_maps: (B, 4, H, W)
#             skill_token: (B,)
#             diffusion_t: (B,)
#         Returns:
#             noise_pred: (B, K, 3) - pred noise for center only
#         """
#         B, Ta, K = tau_t.shape[:3]
#         To = self.n_obs_steps
#         T = self.window_size

#         # window: (B, T, K, 3)
#         if self.use_history and history is not None:
#             window = torch.cat([history, tau_t], dim=1)
#         else:
#             window = tau_t

#         # encode poses to token space
#         x = rearrange(window, "B T K P -> (B T K) P")  # P is pose dim (3)
#         x = self.pose_encoder(x)
#         x = rearrange(x, "(B T K) D -> B T K D", B=B, T=T, K=K)

#         # add position embeddings
#         pos_ids = torch.arange(T, device=x.device)
#         pos_emb = self.window_pos_embed(pos_ids)  # (T, D)
#         x = x + pos_emb[None, :, None, :]

#         # conditioning
#         # encode the maps
#         spatial_tokens = self.obs_encoder(occ_maps)  # (B, N_spatial, D)
#         obs_summary = spatial_tokens.mean(dim=1)
#         cond = obs_summary + self.skill_embed(skill_token) + self.timestep_embed(diffusion_t)  # (B, D)

#         # NOTE: temporal attn sees full window 
#         for block in self.blocks:
#             x = block(x, spatial_tokens, cond)

#         # x = self.final_norm(x)
#         (x, _) = self.final_adaLN(x, cond)
#         # x = x * alpha_final[:, None, None, :]
#         tau_t_tokens = x[:, self.tau_t_start:, :, :]  # (B, Ta, K, D)
#         tau_t_tokens = rearrange(tau_t_tokens, "B Ta K D -> (B Ta K) D")
#         # TODO: this decoder could be a bottleneck?
#         noise_pred = self.pose_decoder(tau_t_tokens)
#         noise_pred = rearrange(noise_pred, "(B Ta K) P -> B Ta K P", B=B, Ta=Ta, K=K)
#         return noise_pred
