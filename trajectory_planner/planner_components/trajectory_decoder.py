import torch.nn as nn
import torch
# from trajectory_planner.planner_components.attention import Attention
# from trajectory_planner.planner_components.pose_mlp import PoseDecoder, PoseEncoder
from trajectory_planner.planner_components.obs_encoder import ObsEncoder
# from trajectory_planner.planner_components.diffusion_components import SinusoidalPosEmb

import math
from einops import rearrange
import numpy as np 


"""
Based on 
    - Diffusion planner: https://github.com/ZhengYinan-AIR/Diffusion-Planner
    - DiT policy: https://github.com/SudeepDasari/dit-policy/blob/main/data4robotics/models/diffusion.py
    - DiT: https://github.com/facebookresearch/DiT
    - Diffusion policy: https://github.com/real-stanford/diffusion_policy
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

        self.norm1 = nn.LayerNorm(D)
        self.self_attn = nn.MultiheadAttention(D, num_heads, dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(D)

        self.mlp = nn.Sequential(
            nn.Linear(D, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, D),
            nn.Dropout(dropout)
        )
        self.dropout1 = nn.Dropout(dropout)

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x, pos=None):
        # ! TODO: add shape 
        if pos is not None:
            x = x + pos[None, :, :]

        x = x + self.dropout1(self.self_attn(self.norm1(x), x, x)[0])
        x = x + self.mlp(self.norm2(x))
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
    

class BoxPoseMixerEncoder(nn.Module):
    """
    Per box MLP projection + MLP-mixer for cross box reasoning 

    Input: (B, N_boxes, box_pose_dim) where N_boxes is fixed 
    Output: (B, N_boxes, D) 
    """
    def __init__(self, box_pose_dim, D, N_boxes, mixer_depth=2, dropout=0.1):
        super().__init__()
        self.per_box_proj = nn.Sequential(
            nn.Linear(box_pose_dim, D), 
            nn.GELU(), 
            nn.Dropout(dropout), 
            nn.Linear(D, D),
            nn.Dropout(dropout)
        )
        self.mixer_blocks = nn.ModuleList([
            MixerBlock(tokens_mlp_dim=N_boxes, channels_mlp_dim=D, dropout=dropout) for _ in range(mixer_depth)
        ])
        self.norm = nn.LayerNorm(D)
    
    def forward(self, box_poses):
        """
        box_poses: (B, N_boxes, box_pose_dim) -> (B, N_boxes, D)
        """
        x = self.per_box_proj(box_poses)

        for block in self.mixer_blocks:
            x = block(x)
        return self.norm(x)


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
    Fuses all tokens w/ self-attn
    """
    def __init__(self, D : int, box_pose_dim, N_boxes : int, num_heads=4, static_map_n_channels=1, fusion_depth=2, dropout=0.1):
        super().__init__()
        self.D = D 
        # self.n_scene_tokens = 1 + n_movable

        # self.obstacle_encoder = ObstacleRayEncoder(D=D, dropout=dropout)
        # self.movable_encoder = MovableObjEncoder(D=D, dropout=dropout)

        self.box_encoder = BoxPoseMixerEncoder(box_pose_dim=box_pose_dim, D=D, N_boxes=N_boxes, dropout=dropout)
        self.static_encoder = ObsEncoder(in_channels=static_map_n_channels, D=D)
 
        # # position emb: (x, y, one_hot_encoding for type) -> D
        # # ex:
        #     # obstacle_summary: [x, y, 1, 0]
        #     # movable_box: [x, y, 0, 1]
        # self.pos_emb = nn.Linear(4, D)

        # target box current pose embed
        self.target_proj = nn.Sequential(
            nn.Linear(box_pose_dim, D), 
            nn.GELU(), 
            nn.Dropout(dropout),
            nn.Linear(D, D), 
            nn.Dropout(dropout)
        )

        self.type_embed = nn.Embedding(3, D)  # 0=movable box, 1=obstacle, 2=target

        # self attn over all scene tokens 
        self.fusion = nn.ModuleList([
            SelfAttentionBlock(D, num_heads, dropout=dropout) for _ in range(fusion_depth)
        ])
        self.norm = nn.LayerNorm(D)

    def forward(self, other_box_poses, static_map, target_pose):
        """
        args:
            # - obstacle_rays: (B, N_rays, 2) -> ray cast hit points relative to robot at current timestep
            # - movable_positions: (B, N_movable, 2) -> other box positions, also relative to robot at current timestep
            - other_box_poses: (B, N_boxes, box_pose_dim). This is other boxes that are near the robot. there are the N nearest boxes 
            - static_map: (B, 1, H, W)
            - target_pose: (B, box_pose_dim) -> target box current pose at obs_step 
        
        returns: scene_tokens (B, N_scene, D)
        """

        box_tokens = self.box_encoder(other_box_poses) + self.type_embed.weight[0]
        static_tokens = self.static_encoder(static_map) + self.type_embed.weight[1]
        target_tokens = self.target_proj(target_pose).unsqueeze(1) + self.type_embed.weight[2]

        scene = torch.cat([box_tokens, static_tokens, target_tokens], dim=1)

        for block in self.fusion:
            scene = block(scene)
        
        out = self.norm(scene)
        return out 

        # B = obstacle_rays.shape[0]
        # N_rays = obstacle_rays.shape[1]
        # N_mov = movable_positions.shape[1]

        # obs_tokens = self.obstacle_encoder(obstacle_rays)  # (B, N_rays, D)
        # mov_tokens = self.movable_encoder(movable_positions)  # (B, N_movable, D)
        # scene_tokens = torch.cat([obs_tokens, mov_tokens], dim=1)

        # # position embedds
        # # for the rays 
        # ray_type = torch.zeros(B, N_rays, 2, device=obstacle_rays.device)
        # ray_type[:, :, 0] = 1.0
        # ray_pos = torch.cat([obstacle_rays, ray_type], dim=-1)  # (B, N_rays, 4)

        # # for the movable boxes
        # mov_type = torch.zeros(B, N_mov, 2, device=movable_positions.device)
        # mov_type[:, :, 1] = 1.0
        # mov_pos = torch.cat([movable_positions, mov_type], dim=-1)  # (B, N_movable, 4)

        # # all scene tokens 
        # all_pos = torch.cat([ray_pos, mov_pos], dim=1)  # (B, N_rays + N_movable, 4)
        # scene_tokens = scene_tokens + self.pos_emb(all_pos)

        # for block in self.fusion:
        #     scene_tokens = block(scene_tokens)
        
        # out = self.fusion_norm(scene_tokens)
        # return out 


class DiTBlock(nn.Module):
    """
    Modified DiT block for trajectory denoising.
    adaLN modulated path matches DiT policy paper
    Cross-attention w/ the scene info 
    self attn across time and then space -> follows: https://arxiv.org/pdf/2102.05095
    """
    def __init__(self, D, num_heads, dropout=0.0, mlp_ratio=4.0):
        super().__init__()
        mlp_hidden = int(D * mlp_ratio)

        # temp self attn 
        self.temp_norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.temp_mod1 = ShiftScaleMod(D)
        self.temp_self_attn = nn.MultiheadAttention(D, num_heads, dropout, batch_first=True)
        self.temp_mod2 = ZeroScaleMod(D)

        # spatial self attn 
        self.spatial_norm = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.spatial_mod1 = ShiftScaleMod(D)
        self.spatial_self_attn = nn.MultiheadAttention(D, num_heads, dropout, batch_first=True)
        self.spatial_mod2 = ZeroScaleMod(D)

        # FFN w/ adaLN
        self.norm2 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.ffn_mod1 = ShiftScaleMod(D)
        self.mlp1 = nn.Sequential(
            nn.Linear(D, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, D),
        )
        self.ffn_mod2 = ZeroScaleMod(D)

        # cross-attn w/ the scene -> no adaLN
        # -> should be fine w/o adaLN since final layer has a shift scale
        self.norm3 = nn.LayerNorm(D)
        self.cross_attn = nn.MultiheadAttention(D, num_heads, dropout, batch_first=True)
        self.norm4 = nn.LayerNorm(D)
        self.mlp2 = nn.Sequential(
            nn.Linear(D, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, D),
        )

        self.reset_parameters()

    def reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        
        # apply mod-specific inits
        self.temp_mod1.reset_parameters()
        self.temp_mod2.reset_parameters()
        self.spatial_mod1.reset_parameters()
        self.spatial_mod2.reset_parameters()
        self.ffn_mod1.reset_parameters()
        self.ffn_mod2.reset_parameters()

    def forward(self, x, cross_c, y, spatial_mask=None):
        """
        x: (B, T, K, D) — robot and target object trajectory tokens -> takes in the full horizon (T_o + T_a)
        cross_c: (B, N_scene, D) — scene context
        y: (B, D) — adaLN conditioning
        spatial_mask: used for phase A denoising process to mask the target object traj 
                    tokens in x since its not supposed to have that info 
        """
        B, T, K, D = x.shape

        # temporal self-attn
        x = rearrange(x, "B T K D -> (B K) T D")
        y_t = y[:, None, :].expand(B, K, D).reshape(B * K, D)
        x2 = self.temp_mod1(self.temp_norm(x), y_t)
        x2 = self.temp_self_attn(x2, x2, x2)[0]
        x = self.temp_mod2(x2, y_t) + x

        # spatial self-attn -> skip when K=1 since that's phase A, only the robot 
        if K > 1:
            x = rearrange(x, "(B K) T D -> (B T) K D", B=B)
            y_s = y[:, None, :].expand(B, T, D).reshape(B * T, D)
            x2 = self.spatial_mod1(self.spatial_norm(x), y_s)
            x2 = self.spatial_self_attn(x2, x2, x2, attn_mask=spatial_mask)[0]
            x = self.spatial_mod2(x2, y_s) + x
            x = rearrange(x, "(B T) K D -> B T K D", B=B, T=T)
        else:
            x = rearrange(x, "(B K) T D -> B T K D", B=B)

        # FFN w/ adaLN 
        y_ffn = y[:, None, None, :].expand(B, T, K, D)
        x2 = self.ffn_mod1(self.norm2(x), y_ffn)
        x2 = self.mlp1(x2)
        x = self.ffn_mod2(x2, y_ffn) + x

        # cross-attention to scene 
        x_flat = rearrange(x, "B T K D -> B (T K) D")  # flatten to traj tokens for use in cross-attn 
        x_flat = x_flat + self.cross_attn(self.norm3(x_flat), cross_c, cross_c)[0]
        x_flat = x_flat + self.mlp2(self.norm4(x_flat))
        x = rearrange(x_flat, "B (T K) D -> B T K D", T=T, K=K)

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
            nn.Linear(D, D * 4),
            nn.GELU(),
            nn.Linear(D * 4, output_dim),
        )

    def reset_parameters(self):
        self.mod.reset_parameters()
        # Zero-init final projection so output starts at zero
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x, y):
        """
        x: (B, T, K, D)
        y: (B, D)
        returns: (B, T, K, output_dim)
        """
        B, Ta, K, D = x.shape
        y_ffn = y[:, None, None, :].expand(B, Ta, K, D)
        x = self.mod(self.norm_final(x), y_ffn)
        return self.proj(x)



class CausalTrajDecoder(nn.Module):
    """
    Casual 2 phase traj decoder. 1 network for the 2 forward pass phases 

    Phase A: robot 
        - k=0: [robot hist + noisy robot future] 
        - k=1: [target obj hist + noisy future traj] -> THIS IS MASKED OUT for this phase, so might just be 0s
        - cross attention: scene tokens only 

    Phase B: target object
        - k=0: [robot hist + denoised robot traj from phase A (frozen)]
        - k=1: [target obj hist + noisy future obj traj]
        - cross-attn: scene tokens + denoised robot traj tokens 
        - full spatial self-attn 

    Input: full window -> [past_history_clean + future noisy trajs]
    Output: Noise preds for future trajs 
    """
    def __init__(self,
                 num_skills,
                 K=2,  # just robot and target obj 
                 D=256,
                 num_heads=6,
                 num_layers=4,
                 n_obs_steps=2,
                 n_future_steps=4,
                 pose_dim=4,
                 goal_dim=4, 
                 box_pose_dim=4,
                 N_boxes=5,
                 static_map_n_channels=1,
                 dropout=0.1,
                 encoder_dropout=0.1,
                 encoder_fusion_depth=2,
                 mlp_ratio=4.0,
                 ):
        super().__init__()

        self.D = D
        self.K = K
        self.n_future_steps = n_future_steps
        self.n_obs_steps = n_obs_steps 
        self.pose_dim = pose_dim
        self.window_len = n_obs_steps + n_future_steps

        # scene encoder (NOTE: goal not included here, that goes to adaLN)
        self.scene_encoder = ContextEncoder(
            D=D, box_pose_dim=box_pose_dim, N_boxes=N_boxes, num_heads=num_heads,
            static_map_n_channels=static_map_n_channels, fusion_depth=encoder_fusion_depth, dropout=encoder_dropout
        )

        # proj for the poses
        self.proj = nn.Sequential(
            nn.Linear(pose_dim, D),
            nn.GELU(),
            nn.Linear(D, D)
        )

        # embeddings 
        self.traj_embedding = nn.Embedding(K, D)  # pos embedd -> used to differentiate between robot and target obj traj -> need it for phase B still 
        # ! does this need to be params, I saw some repo did this but now I forgot where
        self.temporal_pos_emb = nn.Parameter(torch.zeros(1, n_obs_steps + n_future_steps, 1, D))  # differentiate timesteps in action horizon 
        self.phase_embed = nn.Embedding(2, D)  # model needs to know which phase of overall process

        # # project denoised robot window from phase A (used in phase B)
        # self.robot_traj_to_cross = nn.Sequential(
        #     nn.Linear(pose_dim, D), 
        #     nn.GELU(),
        #     nn.Linear(D, D)
        # )

        # adaLn global cond: skill + timestep + goal 
        self.skill_embed = nn.Embedding(num_skills, D)
        self.t_embedder = TimestepEmbedder(D)
        self.goal_mlp = nn.Sequential(
            nn.Linear(goal_dim, D),
            nn.GELU(),
            nn.Linear(D, D)
        )  

        # DiT blocks 
        self.blocks = nn.ModuleList([
            DiTBlock(D, num_heads, dropout, mlp_ratio) for _ in range(num_layers)
        ])

        self.final_layer = FinalLayer(D, pose_dim)
        self._init_weights()

        n_params = sum(p.numel() for p in self.parameters())
        print(f"CausalTrajDecoder: {n_params:,} parameters")

    def _init_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.apply(_basic_init)
        for block in self.blocks:
            block.reset_parameters()
        self.final_layer.reset_parameters()
        nn.init.normal_(self.traj_embedding.weight, std=0.02)
        nn.init.normal_(self.skill_embed.weight, std=0.02)
        nn.init.normal_(self.phase_embed.weight, std=0.02)
        nn.init.xavier_uniform_(self.temporal_pos_emb.data.view(-1, self.D))
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

    def _spatial_mask(self, phase : str, device):
        """
        args:
            - phase: either "A" or "B"

        Phase A: block robot (k=0) from attending to object slot (k=1)
                 object (k=1) can only self-attend (can't see robot)
        Phase B: object slot can attend to the robot, but not the other way since the robot traj is fixed now
        """
        if phase == "B":
            mask = torch.zeros(self.K, self.K, dtype=torch.bool, device=device)
            mask[0, 1] = True  # robot shouldn't attend to the noisy obj traj since it would corrupt it -> robot traj is fixed now 
            return mask
        
        return None

    def encoder_scene(self, other_box_poses, static_map, target_pose): 
        """
        Encode once, share across both phase
        """
        return self.scene_encoder(other_box_poses, static_map, target_pose)

    def forward_phase(self, active_window, diffusion_t, skill_token, goal_pose, 
                      scene_tokens, phase : str, robot_window=None):
        """
        this is a single phase of the diffusion process 

        args:
            - active_window: (B, T, pose_dim) -> [clean hist + noisy future traj] for robot OR object
            - goal_pose: (B, goal_dim)
            - scene_tokens: (B, N_scene, D)
            - phase: "A" for robot and "B" for object
            - robot_window: (B, T, pose_dim) -> FOR PHASE B ONLY, this is the denoised robot full window (w/ past history)

        return: (B, T, pose_dim) noise pred for full window -> caller slices n_obs_steps for future portion 
        """
        B, T = active_window.shape[:2]

        device = active_window.device

        if phase == "A": 
            x_input = active_window.unsqueeze(2)  # (B, T, 1, pose_dim)
        else:
            if robot_window is None:
                raise ValueError("Need to pass in robot traj for phase B of denoising")

            x_input = torch.cat([robot_window.unsqueeze(2), active_window.unsqueeze(2)], dim=2)
        
        x = self.proj(x_input)  # (B, T, K, D)
        x = x + self.temporal_pos_emb

        if phase == "B":
            traj_ids = torch.arange(2, device=device)
            x = x + self.traj_embedding(traj_ids)[None, None, :, :]

        if phase == "A":
            x = x + self.phase_embed.weight[0]
        else:
            x = x + self.phase_embed.weight[1]
        
        # cross attn w/ scene
        cross_scene = scene_tokens

        # ! ignore this, was a bad idea -> not all the robot timesteps should be used in attn cuz timestep 20 doesn't affter box at timestep 4  
        # ! but may bring back if it somehow performs better 
        # if phase == "B":
        #     # robot_tokens = self.robot_traj_to_cross(robot_window)  # (B, T, D)
        #     # ! should be fine in this case since objs in scene should remain static 
        #     cross_scene = torch.cat([scene_tokens, robot_tokens], dim=1)  # (B, T + N_scene, D)

        # adaLn global cond 
        y = self.skill_embed(skill_token) + self.t_embedder(diffusion_t) + self.goal_mlp(goal_pose)

        spatial_mask = self._spatial_mask(phase=phase, device=device)
        for block in self.blocks:
            x = block(x, cross_scene, y, spatial_mask=spatial_mask)

        # extract obj or robot output 
        active_k = 0 if phase == "A" else 1
        x_out = x[:, :, active_k, :].unsqueeze(2)

        out = self.final_layer(x_out, y).squeeze(2)
        return out 

    def forward(self, robot_window, obj_window, diffusion_t,
                skill_token, goal_pose, other_box_poses,
                static_map, target_pose, robot_window_for_phase_b=None):
        """
        ! NOTE: use for training only
        Models P(robot) and P(object | robot).
        robot_window: (B, To + Ta, pose_dim) -> [clean history + noisy future at timestep t]
        obj_window: (B, To + Ta, pose_dim) -> [clean history + noisy future at timestep t]
        robot_window_for_phase_b: (B, To + Ta, pose_dim) -> robot noised to the next (more denoised) timestep.
            Matches inference where Phase B sees robot after one DDIM step.
        """
        scene_tokens = self.encoder_scene(other_box_poses, static_map, target_pose)

        robot_eps = self.forward_phase(
            robot_window, diffusion_t, skill_token, goal_pose,
            scene_tokens, phase="A"
        )

        # skip phase B for NavigateTo (token 0) — object is stationary
        object_eps = torch.zeros_like(robot_eps)
        pb_mask = skill_token != 0  # samples that need phase B
        if pb_mask.any():
            idx = pb_mask.nonzero(as_tuple=True)[0]
            object_eps[idx] = self.forward_phase(
                obj_window[idx], diffusion_t[idx], skill_token[idx], goal_pose[idx],
                scene_tokens[idx], phase="B", robot_window=robot_window_for_phase_b[idx]
            )

        return robot_eps, object_eps  # NOTE: both (B, To + Ta, pose_dim) so truncate to n_future_steps

        


        


class TrajDecoder(nn.Module):
    """
    DiT-based trajectory decoder for diffusion

    Architecture (based on DiffusionPlanner and few other papers):
        Scene encoder: obstacle rays (MLP) + movable objects (MLP) -> fused scene tokens
        Input projection: per-step pose -> D (applied to each (timestep, object) pair)
        Decoder: DiT blocks (temporal + spatial self-attn, adaLN, cross-attn to scene)
        Output: FinalLayer -> predicted noise per (timestep, object)

    Input:
        noised_traj: (B, K, Ta * pose_dim), flattened per-object future trajectories
        diffusion_t: (B,) - diffusion timestep
        target_xy: (B, 2) - target object position, anchor-relative
        goal_xy: (B, 2) - goal position, anchor-relative
        skill_token: (B,) - skill index
        obstacle_rays: (B, N_rays, 2) - ray-cast hit points, anchor-relative
        movable_positions: (B, N_movable, 2) - other object positions, anchor-relative

    Output: (B, K, Ta * pose_dim)
    """
    def __init__(self,
                 num_skills,
                 K=2,
                 D=256,
                 num_heads=6,
                 num_layers=4,
                 n_future_steps=4,
                 pose_dim=2,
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

        # scene Encoder (used for cross-attention context)
        self.scene_encoder = ContextEncoder(
            D=D,
            num_heads=num_heads,
            fusion_depth=encoder_fusion_depth,
            dropout=encoder_dropout,
        )

        # input projection: per-step pose -> D
        self.preproj = nn.Sequential(
            nn.Linear(pose_dim, D),
            nn.GELU(),
            nn.Linear(D, D),
        )

        self.agent_embedding = nn.Embedding(K, D)  # pos embedd -> used to differentiate between robot and target obj 
        # ! does this need to be params, I saw some repo did this but now I forgot where
        self.temporal_pos_emb = nn.Parameter(torch.zeros(1, n_future_steps, 1, D))  # differentiate timesteps in action horizon 

        # adaLn condition terms
        self.target_goal_mlp = nn.Sequential(
            nn.Linear(4, D),
            nn.GELU(),
            nn.Linear(D, D),
        )  # used to embeded the target and goal positions 
        self.skill_embed = nn.Embedding(num_skills, D)
        self.t_embedder = TimestepEmbedder(D)

        # decoder DiT
        self.blocks = nn.ModuleList([
            DiTBlock(D, num_heads, dropout, mlp_ratio) for _ in range(num_layers)
        ])

        self.final_layer = FinalLayer(D, self.pose_dim)
        self._init_weights()

        n_params = sum(p.numel() for p in self.parameters())
        print(f"TrajDecoder: {n_params} parameters")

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

        # init on embeddings
        nn.init.normal_(self.agent_embedding.weight, std=0.02)
        nn.init.xavier_uniform_(self.temporal_pos_emb.data.view(-1, self.D))
        nn.init.normal_(self.skill_embed.weight, std=0.02)

        # init on timestep MLP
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
        B, K, _ = noised_traj.shape
        Ta = self.n_future_steps

        scene_tokens = self.scene_encoder(obstacle_rays, movable_positions)  # (B, N_scene, D)

        # project per-step poses
        x = rearrange(noised_traj, "B K (Ta pose_dim) -> B Ta K pose_dim", Ta=Ta, pose_dim=self.pose_dim)
        x = self.preproj(x)  # (B, Ta, K, D)

        # add position embs
        agent_ids = torch.arange(K, device=x.device)
        x = x + self.agent_embedding(agent_ids)[None, None, :, :]  # do broadcast over B, Ta
        x = x + self.temporal_pos_emb  # broadcasts over B, K

        # adaLN conditining
        tg_cond = self.target_goal_mlp(torch.cat([target_xy, goal_xy], dim=-1))  # (B, D)
        y = tg_cond + self.skill_embed(skill_token) + self.t_embedder(diffusion_t)  # (B, D)

        # DiT blocks 
        for block in self.blocks:
            x = block(x, scene_tokens, y)

        x = self.final_layer(x, y)
        x = rearrange(x, "B Ta K pose_dim -> B K (Ta pose_dim)")
        return x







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
