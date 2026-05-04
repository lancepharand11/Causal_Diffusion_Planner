import torch.nn as nn
import torch
# from trajectory_planner.planner_components.attention import Attention
# from trajectory_planner.planner_components.pose_mlp import PoseDecoder, PoseEncoder
from trajectory_planner.planner_components.obs_encoder import (
    ObsEncoder, PatchObsEncoder, SegmentedMapEncoder,
)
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

R = lambda theta: np.asarray([
    [np.cos(theta), -np.sin(theta)],
    [np.sin(theta), np.cos(theta)]
])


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

    def forward(self, x, mask=None):
        """
        ! IMP: true in mask means ignore in attn (opposite of valid box mask)
        """
        attn_mask = ~mask if mask is not None else None
        x_norm = self.norm1(x)
        x = x + self.dropout1(self.self_attn(x_norm, x_norm, x_norm, key_padding_mask=attn_mask)[0])
        x = x + self.mlp(self.norm2(x))
        return x


class BoxPoseMixerEncoder(nn.Module):
    """
    Per box MLP projection + MLP-mixer for cross box reasoning 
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
    
    def forward(self, box_poses, box_mask):
        """
        args:
            - box_poses: (B, N_boxes, n_obs_steps * box_pose_dim)
            - box_mask: (B, N_boxes) -> True for valid, False for an nan that was added for padding 
        # ! IMP: be sure to replace nans with 0s before passing the box poses in
        """

        x = self.per_box_proj(box_poses)
        x = x * box_mask.unsqueeze(-1)  # apply mask before and after each block 

        for block in self.mixer_blocks:
            x = block(x)
            x = x * box_mask.unsqueeze(-1)
        
        return self.norm(x)


class ContextEncoder(nn.Module):
    """
    Scene context encoder -> produces tokens that are used for cross-attn in the decoder 
    Fuses all tokens w/ self-attn
    """
    def __init__(self, D : int, box_pose_dim, N_boxes : int, map_size : int, n_obs_steps=2,
                 num_heads=4, static_map_n_channels=1, movable_map_n_channels=3,
                 fusion_depth=2, patch_size=8, dropout=0.1):
        super().__init__()
        self.D = D
        # self.n_scene_tokens = 1 + n_movable

        # self.obstacle_encoder = ObstacleRayEncoder(D=D, dropout=dropout)
        # self.movable_encoder = MovableObjEncoder(D=D, dropout=dropout)
        # self.static_encoder = ObsEncoder(in_channels=map_n_channels, D=D)
        # self.movable_encoder = ObsEncoder(in_channels=map_n_channels, D=D)

        self.box_pos_encoder = BoxPoseMixerEncoder(box_pose_dim=box_pose_dim * n_obs_steps, D=D, N_boxes=N_boxes, dropout=dropout)
        self.static_encoder = PatchObsEncoder(
            in_channels=static_map_n_channels, D=D, map_size=map_size, patch_size=patch_size)
        # 3-channel segmented movable map [robot, target_box, goal_slot] -> ResBlock CNN
        self.movable_encoder = SegmentedMapEncoder(
            in_channels=movable_map_n_channels, D=D, map_size=map_size)

        # # position emb: (x, y, one_hot_encoding for type) -> D
        # # ex:
        #     # obstacle_summary: [x, y, 1, 0]
        #     # movable_box: [x, y, 0, 1]
        # self.pos_emb = nn.Linear(4, D)

        # # target box current pose embed
        # self.target_proj = nn.Sequential(
        #     nn.Linear(box_pose_dim, D), 
        #     nn.GELU(), 
        #     nn.Dropout(dropout),
        #     nn.Linear(D, D), 
        #     nn.Dropout(dropout)
        # )

        # 0=movable box position, 1=movable box orientation in map, 2=obstacle
        self.type_embed = nn.Embedding(3, D)

        # self attn over all scene tokens 
        self.fusion = nn.ModuleList([
            SelfAttentionBlock(D, num_heads, dropout=dropout) for _ in range(fusion_depth)
        ])
        self.norm = nn.LayerNorm(D)

    def forward(self, other_box_poses, static_map, movable_map, box_mask):
        """
        args:
            - other_box_poses: (B, N_boxes, n_obs_steps, box_pose_dim).
                This is other boxes that are near the robot. there are the N nearest boxes over n_obs_steps
            - static_map: (B, 1, H, W)
            - movable_map: (B, 1, H, W)
            - box_mask: (B, N_boxes) -> tells which boxes are real (had to pad w/ nans since variable amount of boxes)
            # - target_pose: (B, box_pose_dim) -> target box current pose at obs_step

        returns:
            - scene_tokens: (B, N_scene, D)
            - scene_kpm: (B, N_scene) bool, True=valid — to mask padded box slots in downstream cross-attn
        """
        other_box_poses_flat = rearrange(other_box_poses, "B N To P -> B N (To P)")
        box_pos_tokens = self.box_pos_encoder(other_box_poses_flat, box_mask) + self.type_embed.weight[0]
        box_enc_tokens = self.movable_encoder(movable_map) + self.type_embed.weight[1]
        static_tokens = self.static_encoder(static_map) + self.type_embed.weight[2]
        # target_tokens = self.target_proj(target_pose).unsqueeze(1) + self.type_embed.weight[3]

        scene = torch.cat([box_pos_tokens, box_enc_tokens, static_tokens], dim=1)

        # build mask for self attn
        B = box_mask.shape[0]
        n_other = box_enc_tokens.shape[1] + static_tokens.shape[1]
        other_mask = torch.ones(B, n_other, dtype=torch.bool, device=box_mask.device)
        comb_mask = torch.cat([box_mask, other_mask], dim=1)  # (B, N_scene)

        for block in self.fusion:
            scene = block(scene, mask=comb_mask)

        out = self.norm(scene)
        return out, comb_mask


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

        # # TEST: replace temporal self-attn with depthwise-on-T 1D conv (kernel=3, stride=1, padding=1 to preserve T)
        # self.temp_conv = nn.Conv1d(D, D, kernel_size=3, stride=1, padding=1, padding_mode='replicate')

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

        # NEW: dedicated cross-attn for appr feature tokens ([box_rf, disp_vec_rf_unit]).
        # Separate from scene cross-attn so the small num of tokens signal doesn't compete
        # with a large number of movable map patch tokens for attention budget
        self.norm_appr = nn.LayerNorm(D)
        self.appr_cross_attn = nn.MultiheadAttention(D, num_heads, dropout, batch_first=True)

        self.reset_parameters()

        # cross-attention logging (off by default to avoid memory/compute cost)
        self._log_attn = False
        self._last_attn_weights = None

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

    def forward(self, x, y, cross_c=None, spatial_mask=None, scene_kpm=None, appr_tokens=None):
        """
        x: (B, T, K, D) — robot and target object trajectory tokens -> takes in the full horizon (T_o + T_a)
        cross_c: (B, N_scene, D) — scene context
        y: (B, D) — adaLN conditioning
        spatial_mask: used for phase A denoising process to mask the target object traj
                    tokens in x since its not supposed to have that info
        scene_kpm: (B, N_scene) bool, True=valid — padded-box slots in cross_c are masked out
        appr_tokens: (B, N_appr, D) appr feature tokens (box_rf, disp_vec)
        """
        B, T, K, D = x.shape

        # temporal mixing w/ adaLN
        x = rearrange(x, "B T K D -> (B K) T D")
        y_t = y[:, None, :].expand(B, K, D).reshape(B * K, D)
        x2 = self.temp_mod1(self.temp_norm(x), y_t)
        x2 = self.temp_self_attn(x2, x2, x2)[0]
        x = self.temp_mod2(x2, y_t) + x

        # spatial self-attn w/ adaLn -> skip when K=1 since that's phase A, only the robot 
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
        if cross_c is not None: 
            x_flat = rearrange(x, "B T K D -> B (T K) D")  # flatten to traj tokens for use in cross-attn
            cross_kpm = ~scene_kpm if scene_kpm is not None else None  # True=ignore
            attn_out, attn_w = self.cross_attn(
                self.norm3(x_flat), cross_c, cross_c,
                key_padding_mask=cross_kpm,
                need_weights=self._log_attn,
                average_attn_weights=False,
            )
            x_flat = x_flat + attn_out
            if self._log_attn:
                self._last_attn_weights = attn_w.detach()  # (B, H, T_q, N_scene)

            # NEW: approach cross-attn -> own attention budget
            # Runs after scene so trajectory tokens have absorbed scene context first,
            # then refine with the precise numerical goal direction.
            if appr_tokens is not None:
                appr_out, _ = self.appr_cross_attn(
                    self.norm_appr(x_flat), appr_tokens, appr_tokens,
                    need_weights=False,
                )
                x_flat = x_flat + appr_out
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
                 robot_pose_dim=4,
                 box_pose_dim=2,
                 goal_dim=2,
                 N_boxes=5,
                 map_size=128,
                 static_map_n_channels=1,
                 movable_map_n_channels=3,
                 patch_size=8,
                 dropout=0.1,
                 encoder_dropout=0.1,
                 encoder_fusion_depth=2,
                 mlp_ratio=4.0,
                 no_scene_encoder=False,
                 ):
        super().__init__()

        self.D = D
        self.K = K
        self.n_future_steps = n_future_steps
        self.n_obs_steps = n_obs_steps
        self.robot_pose_dim = robot_pose_dim
        self.box_pose_dim = box_pose_dim
        self.window_len = n_obs_steps + n_future_steps
        self.no_scene_encoder = no_scene_encoder

        # scene encoder (NOTE: goal not included here, that goes to adaLN)
        if not no_scene_encoder:
            self.scene_encoder = ContextEncoder(
                D=D, box_pose_dim=box_pose_dim, N_boxes=N_boxes, map_size=map_size, n_obs_steps=n_obs_steps,
                num_heads=num_heads,
                static_map_n_channels=static_map_n_channels,
                movable_map_n_channels=movable_map_n_channels,
                patch_size=patch_size,
                fusion_depth=encoder_fusion_depth, dropout=encoder_dropout
            )
        else:
            # 3-channel segmented movable map [robot, target_box, goal_slot]
            self.movable_encoder = SegmentedMapEncoder(
                in_channels=movable_map_n_channels, D=D, map_size=map_size)

        # proj for the robot poses
        self.robot_proj = nn.Sequential(
            nn.Linear(self.robot_pose_dim, D),
            nn.GELU(),
            nn.Linear(D, D)
        )

        # proj for the box poses
        self.box_proj = nn.Sequential(
            nn.Linear(self.box_pose_dim, D),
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

        # adaLn global cond: skill + timestep + goal + target current pose
        self.skill_embed = nn.Embedding(num_skills, D)
        self.t_embedder = TimestepEmbedder(D)
        # self.goal_mlp = nn.Sequential(
        #     nn.Linear(goal_dim, D),
        #     nn.GELU(),
        #     nn.Linear(D, D)
        # )
        # self.target_pose_mlp = nn.Sequential(
        #     nn.Linear(box_pose_dim, D),
        #     nn.GELU(),
        #     nn.Linear(D, D)
        # )
        self.cond_fusion = nn.Sequential(
            nn.Linear(3*D, D), 
            nn.GELU(), 
            nn.Linear(D, D)
        )

        # OLD: 5D geom_mlp (box_rf + disp_vec_rf_unit + dist) fed into adaLN cond_fusion
        # self.geom_mlp = nn.Sequential(
        #     nn.Linear(5, D),
        #     nn.GELU(),
        #     nn.Linear(D, D)
        # )

        # split appr feature into adaLN scalar (dist) + two cross-attn tokens
        # cond_fusion stays 3*D -> D so adaLN inputs size is unchanged.
        # the 2 spatial tokens (box position, push direction) go through the own cross attn
        self.dist_mlp = nn.Sequential(
            nn.Linear(1, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.box_token_proj = nn.Sequential(
            nn.Linear(2, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.dir_token_proj = nn.Sequential(
            nn.Linear(2, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        # # current robot pose at obs_step in WORLD frame: [x, y, sin(theta), cos(theta)]
        # self.robot_pose_mlp = nn.Sequential(
        #     nn.Linear(4, D),
        #     nn.GELU(),
        #     nn.Linear(D, D)
        # )

        self.blocks = nn.ModuleList([
            DiTBlock(D, num_heads, dropout, mlp_ratio) for _ in range(num_layers)
        ])

        self.phase_A_final_layer = FinalLayer(D, robot_pose_dim)
        self.phase_B_final_layer = FinalLayer(D, box_pose_dim)

        # scene token group sizes for attention logging.
        # Both encoders produce (map_size/8)^2 tokens by design (movable=/8,
        # static patch_size=8). Assert they match.
        if not no_scene_encoder:
            n_movable = self.scene_encoder.movable_encoder.pos_embed.shape[1]
            n_static = self.scene_encoder.static_encoder.pos_embed.shape[1]
            assert n_movable == n_static, (
                f"movable ({n_movable}) and static ({n_static}) token counts diverged — "
                f"check patch_size matches SegmentedMapEncoder's /8 downsampling."
            )
            n_patches = n_movable
            self.scene_group_slices = {
                'box_pose': slice(0, N_boxes),
                'movable_patches': slice(N_boxes, N_boxes + n_patches),
                'static_patches': slice(N_boxes + n_patches, N_boxes + 2 * n_patches),
            }
            self.n_map_patches_per_side = int(n_patches ** 0.5)
        else:
            n_patches = self.movable_encoder.pos_embed.shape[1]
            self.scene_group_slices = {
                'movable_patches': slice(0, n_patches),
            }
            self.n_map_patches_per_side = int(n_patches ** 0.5)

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
        self.phase_A_final_layer.reset_parameters()
        self.phase_B_final_layer.reset_parameters()
        nn.init.normal_(self.traj_embedding.weight, std=0.02)
        nn.init.normal_(self.skill_embed.weight, std=0.02)
        nn.init.normal_(self.phase_embed.weight, std=0.02)
        nn.init.xavier_uniform_(self.temporal_pos_emb.data.view(-1, self.D))
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

    def _spatial_mask(self, phase : str, device):
        """
        Phase A: K=1 so spatial self-attn is skipped -> no mask needed
        Phase B: block robot (k=0) from attending to noisy object (k=1) so robot conditioning stays clean across blocks
        """
        if phase == "A":
            return None
        mask = torch.zeros(self.K, self.K, dtype=torch.bool, device=device)
        mask[0, 1] = True
        return mask
    
    @staticmethod
    def to_robot_frame(world_xy, robot_xy, robot_heading):
        """
        Converts world (x, y) into the robot frame.
        Same rotation as the occupancy maps: rotate (world_xy - robot_xy)
        by R(pi/2 - robot_heading).

        ! IMP: pass robot_xy / robot_heading at the current timestep (obs_step).

        Returns same type/shape as world_xy.
        """
        if torch.is_tensor(world_xy):
            delta = world_xy - robot_xy
            theta = math.pi / 2.0 - robot_heading
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            dx = delta[..., 0]
            dy = delta[..., 1]
            x_rf = cos_t * dx - sin_t * dy
            y_rf = sin_t * dx + cos_t * dy
            return torch.stack([x_rf, y_rf], dim=-1)

        delta_pos = world_xy - robot_xy
        return R(np.pi / 2 - robot_heading) @ delta_pos

    @staticmethod
    def from_robot_frame(rf_xy, robot_xy, robot_heading):
        """
        Inverse of to_robot_frame -> maps robot-frame (x, y) back to world
        """
        if torch.is_tensor(rf_xy):
            theta = math.pi / 2.0 - robot_heading
            cos_t = torch.cos(theta)
            sin_t = torch.sin(theta)
            xr = rf_xy[..., 0]
            yr = rf_xy[..., 1]
            # transpose of rot matrix
            dx = cos_t * xr + sin_t * yr
            dy = -sin_t * xr + cos_t * yr
            return torch.stack([dx + robot_xy[..., 0], dy + robot_xy[..., 1]], dim=-1)

        theta = np.pi / 2.0 - robot_heading
        inv_rot = np.asarray([[np.cos(theta),  np.sin(theta)],
                              [-np.sin(theta), np.cos(theta)]])
        return inv_rot @ rf_xy + robot_xy

    @staticmethod
    def from_robot_frame_4d(rf_4d, robot_xy, robot_heading):
        """
        Inverse of the (x, y, sin, cos) rotation done in dataset / obs_builder.
        Maps robot-frame 4D pose -> world frame.

        Works on torch tensors and numpy arrays. rf_4d: (..., 4) [x, y, sin, cos].
        """
        xy_world = CausalTrajDecoder.from_robot_frame(
            rf_4d[..., :2], robot_xy, robot_heading)

        if torch.is_tensor(rf_4d):
            sin_obs = torch.sin(robot_heading)
            cos_obs = torch.cos(robot_heading)
            sin_rf = rf_4d[..., 2]
            cos_rf = rf_4d[..., 3]
            sin_world = sin_rf * sin_obs - cos_rf * cos_obs
            cos_world = sin_rf * cos_obs + cos_rf * sin_obs
            return torch.stack([xy_world[..., 0], xy_world[..., 1], sin_world, cos_world], dim=-1)

        sin_obs = np.sin(robot_heading)
        cos_obs = np.cos(robot_heading)
        sin_rf = rf_4d[..., 2]
        cos_rf = rf_4d[..., 3]
        sin_world = sin_rf * sin_obs - cos_rf * cos_obs
        cos_world = sin_rf * cos_obs + cos_rf * sin_obs
        return np.stack([xy_world[..., 0], xy_world[..., 1], sin_world, cos_world], axis=-1)
    
    def encoder_scene(self, other_box_poses, static_map, movable_map, box_mask):
        """
        Encode once, share across both phase.
        When no_scene_encoder=True, only the movable occupancy map is encoded
        """
        if self.no_scene_encoder:
            scene_tokens = self.movable_encoder(movable_map)
            scene_kpm = torch.ones(
                scene_tokens.shape[:2], dtype=torch.bool, device=scene_tokens.device
            )
            return scene_tokens, scene_kpm

        return self.scene_encoder(other_box_poses, static_map, movable_map, box_mask)

    def forward_phase(self, active_window, diffusion_t, skill_token, goal_pos,
                      target_pose, robot_pose, scene_tokens, scene_kpm, phase : str, robot_window=None):
        """
        this is a single phase of the diffusion process

        args:
            - target_pose: (B, box_pose_dim) -> WORLD-frame target box pose at obs_step
            - robot_pose: (B, 3) -> WORLD-frame robot pose (x, y, theta) at obs_step,
                                    used to rotate world-frame goal/target into the robot frame
            - active_window: (B, T, pose_dim) -> [clean hist + noisy future traj] for robot OR object
                - NOTE: pose_dim varies here. xy is in obs-step robot frame.
            - goal_pos: (B, goal_dim) -> WORLD-frame goal from the GTSP planner for the skill
                                          (both robot and target object share this in common)
            - scene_tokens: (B, N_scene, D) -> same for both phases
            - phase: "A" for robot and "B" for object
            - robot_window: (B, T, pose_dim) -> FOR PHASE B ONLY, this is the denoised robot full window (w/ past history)

        return: (B, T, pose_dim) noise pred for full window -> caller slices n_obs_steps for future portion
        """
        device = active_window.device

        if phase == "A":
            x_input = active_window.unsqueeze(2)  # (B, T, 1, pose_dim)
            x = self.robot_proj(x_input)  # (B, T, 1, D)
        else:
            if robot_window is None:
                raise ValueError("Need to pass in robot traj for phase B of denoising")

            robot = robot_window.unsqueeze(2)
            robot = self.robot_proj(robot)  # (B, T, 1, D)
            box = active_window.unsqueeze(2)
            box = self.box_proj(box)
            x = torch.cat([robot, box], dim=2)
        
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

        box_rf = self.to_robot_frame(target_pose[..., :2], robot_pose[..., :2], robot_pose[..., 2])
        # goal_pos_rf = self.to_robot_frame(goal_pos, robot_pose[..., :2], robot_pose[..., 2])
        disp_vec = goal_pos - target_pose[..., :2]  # ! keeping this in the world frame for now since mode 2 push is horizontal/vertical w.r.t world
        # dist = disp_vec.norm(dim=-1, keepdim=True)
        disp_vec_rf = self.to_robot_frame(disp_vec, torch.zeros_like(disp_vec), robot_pose[..., 2])
        dist = disp_vec_rf.norm(dim=-1, keepdim=True) + 1e-7  # in case its small
        disp_vec_rf_unit = disp_vec_rf / dist
        # print(f"Skill token is {skill_token}")
        # print(f"Disp vec: {disp_vec_rf}")
        # print(f"dist: {dist}")
        # OLD: appr_feat = torch.cat([box_rf, disp_vec_rf_unit, dist], dim=-1)

        # build 2 tokens for approaching the box feature
        # Token 0 = box position (where the box is, robot frame)
        # Token 1 = push direction (where the box is going, robot frame, unit vector)
        # dist stays in adaLN cuz it's a scalar so no spatial components to attend to 
        box_tok = self.box_token_proj(box_rf).unsqueeze(1)
        dir_tok = self.dir_token_proj(disp_vec_rf_unit).unsqueeze(1)
        appr_tok = torch.cat([box_tok, dir_tok], dim=1)  # (B, 2, D)

        # robot_pose_4d = torch.stack([
        #     robot_pose[..., 0],
        #     robot_pose[..., 1],
        #     torch.sin(robot_pose[..., 2]),
        #     torch.cos(robot_pose[..., 2]),
        # ], dim=-1)

        # OLD: adaLn global cond -> 5D geom_mlp(appr_feat)
        # y = self.cond_fusion(
        #     torch.cat([self.skill_embed(skill_token), self.t_embedder(diffusion_t), self.geom_mlp(appr_feat)], dim=-1)
        #     # + self.goal_mlp(goal_pose_rf) + self.target_pose_mlp(box_rf)
        # )

        # adaLN cond is now skill + t + dist
        y = self.cond_fusion(
            torch.cat([self.skill_embed(skill_token), self.t_embedder(diffusion_t), self.dist_mlp(dist)], dim=-1)
        )

        spatial_mask = self._spatial_mask(phase=phase, device=device)
        for block in self.blocks:
            x = block(x, y, cross_c=cross_scene, spatial_mask=spatial_mask, scene_kpm=scene_kpm,
                      appr_tokens=appr_tok)

        # extract obj or robot output 
        active_k = 0 if phase == "A" else 1
        x_out = x[:, :, active_k, :].unsqueeze(2)

        if phase == "A":
            out = self.phase_A_final_layer(x_out, y).squeeze(2)
        else:
            out = self.phase_B_final_layer(x_out, y).squeeze(2)

        return out 

    def forward(self, robot_window, obj_window, diffusion_t,
                skill_token, goal_pose, target_pose, robot_pose, other_box_poses,
                static_map, movable_map, box_mask, robot_window_for_phase_b=None):
        """
        ! NOTE: use for training only
        Models P(robot) and P(object | robot).
        robot_window: (B, To + Ta, robot_pose_dim) -> [clean history + noisy future at timestep t],
                       xy in obs-step robot frame
        obj_window: (B, To + Ta, box_pose_dim) -> [clean history + noisy future at timestep t],
                       xy in obs-step robot frame
        goal_pose: (B, goal_dim) -> WORLD-frame goal at obs_step
        target_pose: (B, box_pose_dim) -> WORLD-frame target box pose at obs_step (adaLN cond)
        robot_pose: (B, 3) -> WORLD-frame robot pose at obs_step, anchors the local robot frame
        robot_window_for_phase_b: (B, To + Ta, robot_pose_dim) -> robot noised to the next (more denoised) timestep.
        """
        B, T = robot_window.shape[:2]

        scene_tokens, scene_kpm = self.encoder_scene(other_box_poses, static_map, movable_map, box_mask)

        robot_eps = self.forward_phase(
            robot_window, diffusion_t, skill_token, goal_pose,
            target_pose, robot_pose, scene_tokens, scene_kpm, phase="A"
        )

        # skip phase B for non pushBoxToGoal -> object is stationary
        object_eps = torch.zeros(B, T, self.box_pose_dim, device=robot_eps.device)
        pb_mask = skill_token == 1  # samples that need phase B
        if pb_mask.any():
            idx = pb_mask.nonzero(as_tuple=True)[0]
            scene_tokens_b = None if scene_tokens is None else scene_tokens[idx]
            scene_kpm_b = None if scene_kpm is None else scene_kpm[idx]
            object_eps[idx] = self.forward_phase(
                obj_window[idx], diffusion_t[idx], skill_token[idx], goal_pose[idx],
                target_pose[idx], robot_pose[idx], scene_tokens_b, scene_kpm_b, phase="B",
                robot_window=robot_window_for_phase_b[idx]
            ).to(object_eps.dtype)

        return robot_eps, object_eps  # NOTE: both (B, To + Ta, pose_dim) so truncate to n_future_steps


def log_cross_attention(model, writer, epoch: int):
    """
    Log cross-attention diagnostics (entropy, per-group mass, spatial heatmaps)
    from DiTBlock._last_attn_weights to tensorboard.
    Call after one forward pass with _log_attn=True on all blocks.

    NOTE: logged weights come from whichever phase ran last in the forward pass
    (Phase B for PushBoxToGoal batches, Phase A for NavigateTo-only batches).
    """
    import matplotlib.pyplot as plt

    group_slices = model.scene_group_slices
    patch_side = model.n_map_patches_per_side

    # spatial heatmap from last block, sample 0 (before freeing weights)
    last_aw = model.blocks[-1]._last_attn_weights
    if last_aw is not None:
        # last_aw[0]: (H, T_q, N_scene) -> average over heads and query tokens
        aw0 = last_aw[0].float().mean(dim=(0, 1))  # (N_scene,)
        for tag, key in [("attn/spatial/movable", 'movable_patches'),
                         ("attn/spatial/static", 'static_patches')]:
            if key not in group_slices:
                continue
            hm = aw0[group_slices[key]].reshape(patch_side, patch_side).cpu().numpy()
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(hm, cmap='viridis')
            ax.set_title(tag.split("/")[-1])
            ax.axis('off')
            writer.add_figure(tag, fig, epoch)
            plt.close(fig)

    for i, block in enumerate(model.blocks):
        aw = block._last_attn_weights  # (B, H, T_q, N_scene)
        if aw is None:
            continue
        aw = aw.float()

        # entropy: H = -sum_j p_j log(p_j), averaged over B, H, T_q
        p = aw.clamp(min=1e-10)
        entropy = -(p * p.log()).sum(-1).mean()
        writer.add_scalar(f"attn/entropy/block_{i}", entropy.item(), epoch)

        # per-group attention mass
        for name, s in group_slices.items():
            mass = aw[..., s].sum(-1).mean()
            writer.add_scalar(f"attn/mass/block_{i}/{name}", mass.item(), epoch)

        block._last_attn_weights = None  # free memory
