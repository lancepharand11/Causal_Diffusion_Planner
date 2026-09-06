import torch.nn as nn
import torch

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

        # cross-attn w/ the block_kp -> no adaLN
        # -> should be fine w/o adaLN since final layer has a shift scale
        self.norm3 = nn.LayerNorm(D)
        self.blk_kp_cross_attn = nn.MultiheadAttention(D, num_heads, dropout, batch_first=True)
        
        # cross-attn w/ kp_disp 
        self.norm4 = nn.LayerNorm(D)
        self.kp_disp_cross_attn = nn.MultiheadAttention(D, num_heads, dropout, batch_first=True)

        self.norm5 = nn.LayerNorm(D)
        self.mlp2 = nn.Sequential(
            nn.Linear(D, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, D),
        )
        
        self.reset_parameters()

        # cross-attention logging (off by default to avoid memory/compute cost)
        self._log_attn = False
        self._last_attn_weights = None
        self._last_disp_attn_weights = None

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

    def forward(self, x, y, block_kp_t, kp_disp_t, spatial_mask=None):
        """
        x: (B, T, K, D) - robot and target object trajectory tokens -> takes in the full horizon (T_o + T_a)
        y: (B, D) - adaLN conditioning
        spatial_mask: phase B only. Blocks the clean est robot traj (k=0) from attending to the
            noisy object (k=1) so the clean robot conditioning doesn't absorb noise across blocks
        
        cross_attn:
            block_kp_t: (B, 16, D) - current block keypoints 
            kp_disp_t: (B, 16, D) - disp between block keypoints and goal keypoints 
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
        
        # cross-attn chain: block_kp -> kp_disp
        x_flat = rearrange(x, "B T K D -> B (T K) D")  # flatten to traj tokens 
        b_attn_out, b_w = self.blk_kp_cross_attn(self.norm3(x_flat), block_kp_t, block_kp_t, 
                                                 need_weights=self._log_attn, average_attn_weights=False)
        x_flat = x_flat + b_attn_out
        if self._log_attn:
            self._last_attn_weights = b_w.detach()
        
        disp_attn_out, disp_w = self.kp_disp_cross_attn(self.norm4(x_flat), kp_disp_t, kp_disp_t,
                                                        need_weights=self._log_attn, average_attn_weights=False)
        x_flat = x_flat + disp_attn_out
        if self._log_attn:
            self._last_disp_attn_weights = disp_w.detach()

        x_flat = x_flat + self.mlp2(self.norm5(x_flat))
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

    Robot phase 
        - k=0: [robot hist + noisy robot future] 
        - cross attention 

    Object phase
        - k=0: [robot hist + est of clean robot traj from phase A]
        - k=1: [target obj hist + noisy future obj traj]
        - cross-attn -> but mask the clean est robot traj from attending to the noisy traj 
            (dont want to corrupt it w/ noise)

    Input: full window -> [past_history_clean + future noisy trajs]
    Output: Noise preds for future trajs 
    """
    def __init__(self,
                 K=2,  # just robot and target obj
                 D=256,
                 num_heads=6,
                 num_layers=4,
                 n_obs_steps=2,
                 n_future_steps=4,
                 robot_pose_dim=2,
                 t_pose_dim=16,
                 dropout=0.1,
                 mlp_ratio=4.0,
                 gate_robot_cond=True,
                 ):
        super().__init__()

        self.D = D
        self.K = K
        self.n_future_steps = n_future_steps
        self.n_obs_steps = n_obs_steps
        self.robot_pose_dim = robot_pose_dim
        self.t_pose_dim = t_pose_dim
        self.window_len = n_obs_steps + n_future_steps
        self.gate_robot_cond = gate_robot_cond

        # Phase B robot conditioning gate. Blends the robot tokens toward a learned
        # "no robot info" vector by g = alpha_bar(t), the fraction of true signal the
        # proxy actually contains. At high t both the training proxy and the inference
        # Tweedie estimate get gated to ~0, so the train/inference mismatch is
        # suppressed by construction rather than left to the model to learn around.
        # ! Allocated unconditionally so state_dicts stay compatible across the ablation.
        self.null_robot = nn.Parameter(torch.zeros(D))

        # proj for the robot poses
        self.robot_proj = nn.Sequential(
            nn.Linear(self.robot_pose_dim, D),
            nn.GELU(),
            nn.Linear(D, D)
        )

        # proj for the T poses
        self.block_proj = nn.Sequential(
            nn.Linear(self.t_pose_dim, D),
            nn.GELU(),
            nn.Linear(D, D)
        )

        # embeddings 
        self.traj_embedding = nn.Embedding(K, D)  # pos embedd -> used to differentiate between robot and target obj traj -> need it for phase B still 
        # ! does this need to be params, I saw some repo did this but now I forgot where
        self.temporal_pos_emb = nn.Parameter(torch.zeros(1, n_obs_steps + n_future_steps, 1, D))  # differentiate timesteps in action horizon 
        self.phase_embed = nn.Embedding(2, D)  # model needs to know which phase of overall process
        self.kp_id_embed = nn.Embedding(8, D)  # model needs to know which corners of the block 
 
        # proj for cross attn tokens
        # NOTE: doing per keypoint proj (thats why its 2)
        self.block_kp_proj = nn.Sequential(
            nn.Linear(2, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.disp_vec_proj = nn.Sequential(
            nn.Linear(2, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        
        # adaLn global cond: timestep + both dist scalars
        self.t_embedder = TimestepEmbedder(D)
        self.dist_bg_mlp = nn.Sequential(
            nn.Linear(1, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.dist_rb_mlp = nn.Sequential(
            nn.Linear(1, D),
            nn.GELU(),
            nn.Linear(D, D),
        )

        self.cond_fusion = nn.Sequential(
            nn.Linear(3*D, D),
            nn.GELU(),
            nn.Linear(D, D)
        )

        self.blocks = nn.ModuleList([
            DiTBlock(D, num_heads, dropout, mlp_ratio)
            for _ in range(num_layers)
        ])

        self.phase_A_final_layer = FinalLayer(D, robot_pose_dim)
        self.phase_B_final_layer = FinalLayer(D, t_pose_dim)
        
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
        nn.init.normal_(self.null_robot, std=0.02)
        nn.init.normal_(self.traj_embedding.weight, std=0.02)
        nn.init.normal_(self.kp_id_embed.weight, std=0.02)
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
    
    def forward_phase(self, active_window, diffusion_t, kp_disp_vec,
                      block_kp_rf, dist_bg, dist_rb, phase : str, robot_window=None,
                      robot_gate=None):
        """
        this is a single phase of the diffusion process

        args:
            - active_window: (B, T, pose_dim) -> [clean hist + noisy future traj] for robot OR object
                            - NOTE: pose_dim varies here. robot_pose_dim=2, t_pose_dim=4
                              ([x, y, cos, sin]). xy is in obs-step robot frame
            - kp_disp_vec: (B, 2N) -> disp vector from the T block kp to the goal kp at obs_step
            - block_kp_rf: (B, 2N) -> robot frame block keypoints at obs_step
                          ! both are PER KEYPOINT (2N=16), NOT t_pose_dim -> the conditioning
                            stays keypoint-wise so rotation is visible to it
            - dist_bg: (B, 1) -> dist magnitude between centroid of t block and goal region
            - dist_rb: (B, 1) -> dist magnitude between agent and centroid of t block
            - phase: "A" for robot and "B" for object
            - robot_window: (B, T, pose_dim) -> FOR PHASE B ONLY, this is the clean robot est (w/ past history)
            - robot_gate: (B,) -> PHASE B ONLY, alpha_bar(t). Ignored unless gate_robot_cond=True.
                          ! must be passed (if used) for BOTH training and inference time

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

            # ! NEW: use a soft gate for if the robot traj is at high t -> uninformative so don't condition on it
            if self.gate_robot_cond and robot_gate is not None:
                g = robot_gate.view(-1, 1, 1, 1)
                robot = g * robot + (1.0 - g) * self.null_robot

            t_block = active_window.unsqueeze(2)
            t_block = self.block_proj(t_block)
            x = torch.cat([robot, t_block], dim=2)

        x = x + self.temporal_pos_emb

        if phase == "B":
            traj_ids = torch.arange(2, device=device)
            x = x + self.traj_embedding(traj_ids)[None, None, :, :]

        if phase == "A":
            x = x + self.phase_embed.weight[0]
        else:
            x = x + self.phase_embed.weight[1]

        B, _ = block_kp_rf.shape
        
        ids = torch.arange(8, device=device)
        
        # t_block_rf = (block_kp.reshape(-1, 2) - robot_pose).reshape(-1, self.t_pose_dim)
        block_kp_t = self.block_kp_proj(block_kp_rf.reshape(B, -1, 2)) + self.kp_id_embed(ids)
        
        kp_disp_t = self.disp_vec_proj(kp_disp_vec.reshape(B, -1, 2)) + self.kp_id_embed(ids)
        
        # diff = goal_pos.reshape(-1, 2).mean(axis=0) - block_kp.reshape(-1, 2).mean(axis=0)
        # dist = np.linalg.norm(x=diff)
        
        # adaLN cond is t + dist_bg + dist_rb
        y = self.cond_fusion(
            torch.cat([self.t_embedder(diffusion_t),
                       self.dist_bg_mlp(dist_bg), self.dist_rb_mlp(dist_rb)], dim=-1)
        )

        spatial_mask = self._spatial_mask(phase=phase, device=device)
        for block in self.blocks:
            x = block(x, y, block_kp_t=block_kp_t, kp_disp_t=kp_disp_t,
                      spatial_mask=spatial_mask)

        # extract obj or robot output 
        active_k = 0 if phase == "A" else 1
        x_out = x[:, :, active_k, :].unsqueeze(2)

        if phase == "A":
            out = self.phase_A_final_layer(x_out, y).squeeze(2)
        else:
            out = self.phase_B_final_layer(x_out, y).squeeze(2)

        return out 

    def forward_joint(self, robot_window, t_block_window, diffusion_t,
                      kp_disp_vec, block_kp_rf, dist_bg, dist_rb):
        """
        Joint forward -> models P(robot, object), no factorization.
        Both trajs are noised at the SAME diffusion_t and denoised together in one pass.

        Differences vs phase B:
            - robot tokens are NOISY (instead of clean conditioning)
            - no spatial mask -> robot and box attend to each other freely since both are
              being denoised together
            - both final layers fire -> noise pred for robot AND box

        args:
            - robot_window: (B, T, robot_pose_dim) -> [clean hist + NOISY future at t]
            - t_block_window: (B, T, t_block_pose_dim) -> [clean hist + NOISY future at t]
            - all other args match forward_phase()

        returns:
            - robot_eps: (B, T, robot_pose_dim) noise pred for the full window
            - box_eps: (B, T, t_block_pose_dim) noise pred for the full window
              -> caller slices [:, n_obs_steps:] for the future portion
        """
        device = robot_window.device

        # K=2 token stack: k=0 robot (noisy), k=1 box (noisy)
        robot = self.robot_proj(robot_window.unsqueeze(2))  # (B, T, 1, D)
        box = self.block_proj(t_block_window.unsqueeze(2))  # (B, T, 1, D)
        x = torch.cat([robot, box], dim=2)  # (B, T, 2, D)

        x = x + self.temporal_pos_emb

        # differentiate robot vs box tokens (same as phase B)
        traj_ids = torch.arange(2, device=device)
        x = x + self.traj_embedding(traj_ids)[None, None, :, :]

        B, _ = block_kp_rf.shape
        
        ids = torch.arange(8, device=device)

        # t_block_rf = (block_kp.reshape(-1, 2) - robot_pose).reshape(-1, self.t_pose_dim)
        block_kp_t = self.block_kp_proj(block_kp_rf.reshape(B, -1, 2)) + self.kp_id_embed(ids)

        kp_disp_t = self.disp_vec_proj(kp_disp_vec.reshape(B, -1, 2)) + self.kp_id_embed(ids)

        # adaLN cond is t + dist_bg + dist_rb
        y = self.cond_fusion(
            torch.cat([self.t_embedder(diffusion_t),
                       self.dist_bg_mlp(dist_bg), self.dist_rb_mlp(dist_rb)], dim=-1)
        )

        # ! joint: spatial_mask=None -> robot and box can attend across K freely (both noisy, both denoised)
        for block in self.blocks:
            x = block(x, y, block_kp_t=block_kp_t, kp_disp_t=kp_disp_t)

        # split outputs by K and project each through its own final layer
        robot_out = x[:, :, 0, :].unsqueeze(2)
        box_out = x[:, :, 1, :].unsqueeze(2)
        robot_eps = self.phase_A_final_layer(robot_out, y).squeeze(2)
        box_eps = self.phase_B_final_layer(box_out, y).squeeze(2)

        return robot_eps, box_eps

    def forward(self, robot_window, t_block_window, diffusion_t,
                kp_disp_vec, block_kp_rf, dist_bg, dist_rb,
                robot_window_for_phase_b=None, robot_gate=None, joint=False):
        """
        ! NOTE: training only. Sampling calls forward_phase / forward_joint directly.

        args:
            - robot_window: (B, T, robot_pose_dim) -> [clean hist + noisy future at t], robot frame
            - t_block_window: (B, T, t_pose_dim) -> [clean hist + noisy future at t], robot frame
            - kp_disp_vec / block_kp_rf / dist_bg / dist_rb -> cond, see forward_phase
            - robot_window_for_phase_b: (B, T, robot_pose_dim) -> the phase B robot
              conditioning proxy (robot re-noised to t - step_size). Required unless joint.
            - robot_gate: (B,) alpha_bar(t), only used when gate_robot_cond=True
            - joint: single joint pass instead of the 2-phase factorization

        returns: robot_eps (B, T, robot_pose_dim), block_eps (B, T, t_pose_dim)
                 -> caller slices [:, n_obs_steps:] for the future portion
        """
        # for joint training
        if joint:
            return self.forward_joint(
                robot_window, t_block_window, diffusion_t,
                kp_disp_vec, block_kp_rf, dist_bg, dist_rb
            )

        if robot_window_for_phase_b is None:
            raise ValueError("2-phase training needs robot_window_for_phase_b")

        robot_eps = self.forward_phase(
            robot_window, diffusion_t, kp_disp_vec, block_kp_rf, dist_bg, dist_rb, phase="A",
        )

        # Pin attention logging to Phase A: Phase A's stashed weights live in
        # block._last_*_attn_weights now; disable _log_attn before Phase B runs
        # so it doesn't overwrite them. The train loop re-enables next epoch.
        for block in self.blocks:
            block._log_attn = False

        block_eps = self.forward_phase(
            t_block_window, diffusion_t, kp_disp_vec, block_kp_rf, dist_bg, dist_rb, phase="B",
            robot_window=robot_window_for_phase_b, robot_gate=robot_gate,
        )

        return robot_eps, block_eps


def log_cross_attention(model, writer, epoch: int):
    """
    Log cross-attention diagnostics (entropy, per-group mass, spatial heatmaps)
    to tensorboard. Call after one forward pass with _log_attn=True on all blocks.

    Logs three separate cross-attns:
      - static       (own budget, runs first)  -> _last_static_attn_weights
      - scene        (box_pose + movable)      -> _last_attn_weights
      - approach     (box_tok, dir_tok)        -> _last_appr_attn_weights

    Logged weights are from Phase A only — CausalTrajDecoder.forward disables
    _log_attn after Phase A so Phase B doesn't overwrite the buffers.
    """
    import matplotlib.pyplot as plt

    group_slices = model.scene_group_slices
    movable_side = model.n_movable_per_side
    static_side = model.n_static_per_side

    # ---- static cross-attn (own budget) ----
    last_static = model.blocks[-1]._last_static_attn_weights
    if last_static is not None and static_side > 0:
        aw0 = last_static[0].float().mean(dim=(0, 1))  # (N_static,)
        hm = aw0.reshape(static_side, static_side).cpu().numpy()
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(hm, cmap='viridis')
        ax.set_title('static (own attn)')
        ax.axis('off')
        writer.add_figure("attn/spatial/static", fig, epoch)
        plt.close(fig)

    for i, block in enumerate(model.blocks):
        sw = block._last_static_attn_weights  # (B, H, T_q, N_static)
        if sw is None:
            continue
        sw = sw.float()
        p = sw.clamp(min=1e-10)
        entropy = -(p * p.log()).sum(-1).mean()
        writer.add_scalar(f"attn/static/block_{i}/entropy", entropy.item(), epoch)
        block._last_static_attn_weights = None

    # ---- scene cross-attn (box_pose + movable_patches) ----
    last_scene = model.blocks[-1]._last_attn_weights
    if last_scene is not None:
        aw0 = last_scene[0].float().mean(dim=(0, 1))  # (N_boxes + N_movable,)
        if 'movable_patches' in group_slices:
            hm = aw0[group_slices['movable_patches']].reshape(movable_side, movable_side).cpu().numpy()
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(hm, cmap='viridis')
            ax.set_title('movable')
            ax.axis('off')
            writer.add_figure("attn/spatial/movable", fig, epoch)
            plt.close(fig)

    for i, block in enumerate(model.blocks):
        aw = block._last_attn_weights  # (B, H, T_q, N_boxes + N_movable)
        if aw is None:
            continue
        aw = aw.float()

        p = aw.clamp(min=1e-10)
        entropy = -(p * p.log()).sum(-1).mean()
        writer.add_scalar(f"attn/entropy/block_{i}", entropy.item(), epoch)

        for name, s in group_slices.items():
            mass = aw[..., s].sum(-1).mean()
            writer.add_scalar(f"attn/mass/block_{i}/{name}", mass.item(), epoch)

        block._last_attn_weights = None

    # ---- approach cross-attn (2 tokens: 0=box position, 1=push direction) ----
    # Watches for collapse onto one token, which would mean the other carries no signal
    for i, block in enumerate(model.blocks):
        appr_w = block._last_appr_attn_weights  # (B, H, T_q, 2)
        if appr_w is None:
            continue
        appr_w = appr_w.float()

        box_mass = appr_w[..., 0].mean()
        dir_mass = appr_w[..., 1].mean()
        p = appr_w.clamp(min=1e-10)
        entropy = -(p * p.log()).sum(-1).mean()

        writer.add_scalar(f"attn/appr/block_{i}/box_tok_mass", box_mass.item(), epoch)
        writer.add_scalar(f"attn/appr/block_{i}/dir_tok_mass", dir_mass.item(), epoch)
        writer.add_scalar(f"attn/appr/block_{i}/entropy", entropy.item(), epoch)

        block._last_appr_attn_weights = None
