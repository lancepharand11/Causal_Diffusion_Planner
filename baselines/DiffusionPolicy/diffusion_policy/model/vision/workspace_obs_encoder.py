import torch
import torch.nn as nn
from baselines.DiffusionPolicy.diffusion_policy.model.common.module_attr_mixin import ModuleAttrMixin
from trajectory_planner.planner_components.obs_encoder import BoxPoseMixerEncoder


class OccMapEncoder(nn.Module):
    def __init__(self, map_h, map_w, in_channels=1, out_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat_dim = self.net(torch.zeros(1, in_channels, map_h, map_w)).shape[1]
        self.proj = nn.Linear(flat_dim, out_dim)

    def forward(self, x):
        # x: (B, C, H, W) -> (B, out_dim)
        return self.proj(self.net(x))


class WorkspaceObsEncoder(ModuleAttrMixin):
    """
    Encodes WorkspaceDataset obs dict -> (B, output_dim) global cond vector
    
    Each input is reduced to a flat vector then concatenated and projected to an embedding dim

    Inputs:
        - image (B, To, C, H, W): per-frame RGB backbone -> flatten over time
        - robot_traj (B, To, 4): reshape -> (B, To*4)
        - target_traj (B, To, 2): reshape -> (B, To*2)
        - goal_pose (B, 2): appended as 2 raw scalars
        - static_map (B, 2, H_m, W_m): OccMapEncoder
        - movable_map (B, 3, H_m, W_m): OccMapEncoder
        - movable_positions (B, K, To, 2): BoxPoseMixerEncoder + valid-count mean pool
        - box_mask (B, K): consumed by the box mixer
        - skill_token (B,) int64: nn.Embedding

    Output: (B, output_dim) global cond vector for FiLM in the UNet.
    """

    # Signals to policy.py that this encoder handles temporal aggregation
    # internally, so policy must NOT flatten (B, To, ...) to (B*To, ...) before
    # calling forward().
    handles_temporal = True

    def __init__(self,
                 rgb_model,
                 rgb_feat_dim,
                 map_h,
                 map_w,
                 n_obs_steps,
                 k_nearest,
                 n_skills=2,
                 map_feat_dim=64,
                 skill_embed_dim=16,
                 output_dim=512,
                 static_map_n_channels=2,
                 movable_map_n_channels=3,
                 box_mixer_dim=128,
                 box_mixer_depth=2,
                 box_mixer_dropout=0.1,
                 no_image_obs=False):
        super().__init__()

        self.n_obs_steps = n_obs_steps
        self.k_nearest = k_nearest
        self._output_dim = output_dim
        self.no_image_obs = bool(no_image_obs)

        # rgb_model is intentionally unset when no_image_obs so the ResNet
        # is excluded from the parameter count and DDP graph
        self.rgb_model = None if self.no_image_obs else rgb_model
        self.static_map_enc = OccMapEncoder(map_h, map_w,
                                            in_channels=static_map_n_channels,
                                            out_dim=map_feat_dim)
        self.movable_map_enc = OccMapEncoder(map_h, map_w,
                                             in_channels=movable_map_n_channels,
                                             out_dim=map_feat_dim)
        self.skill_embed = nn.Embedding(n_skills, skill_embed_dim)

        # per-box MLP + MLP-mixer for encoding nearby boxes
        # then masked mean pool before joining the concat
        self.box_mixer = BoxPoseMixerEncoder(
            box_pose_dim=n_obs_steps * 2,
            D=box_mixer_dim,
            N_boxes=k_nearest,
            mixer_depth=box_mixer_depth,
            dropout=box_mixer_dropout,
        )

        # flat feature sizes per modality
        rgb_flat = 0 if self.no_image_obs else (n_obs_steps * rgb_feat_dim)
        total_flat = (
            rgb_flat  # rgb (0 when no_image_obs)
            + n_obs_steps * 4  # robot_traj
            + n_obs_steps * 2  # target_traj
            + 2  # goal_pose
            + map_feat_dim  # static_map
            + map_feat_dim  # movable_map
            + box_mixer_dim  # box mixer pooled
            + skill_embed_dim  # skill_embed
        )

        self.proj = nn.Sequential(
            nn.Linear(total_flat, total_flat // 2),
            nn.ReLU(),  # ! shouldve used Gelu may change this later 
            nn.Linear(total_flat // 2, output_dim),
        )

    def output_shape(self):
        """Returns (output_dim,), used by policy.py to set global_cond_dim."""
        return (self._output_dim,)

    def forward(self, obs_dict):
        """
        Args (after slicing to n_obs_steps where applicable):
            image (B, To, C, H, W)
            robot_traj (B, To, 4)
            target_traj (B, To, 2)
            goal_pose (B, 2)
            static_map (B, static_map_n_channels, H_m, W_m)
            movable_map (B, movable_map_n_channels, H_m, W_m)
            movable_positions (B, K, To, 2)
            box_mask (B, K) float
            skill_token (B,) int64

        Returns (B, output_dim) float tensor.
        """
        B = obs_dict['robot_traj'].shape[0]
        feats = []

        if not self.no_image_obs:
            # RGB image: per-frame backbone, then flatten over time
            img = obs_dict['image']
            img_flat = img.reshape(B * self.n_obs_steps, *img.shape[2:])
            rgb_feat = self.rgb_model(img_flat.float())
            feats.append(rgb_feat.reshape(B, -1))  # (B, To*F)

        # robot pose, flattened
        feats.append(obs_dict['robot_traj'].reshape(B, -1))  # (B, To*4)

        # target trajectory, flattened
        feats.append(obs_dict['target_traj'].reshape(B, -1))  # (B, To*2)

        # goal pose, raw 2 scalars into the concat (self.proj is the only learned mixing)
        feats.append(obs_dict['goal_pose'])  # (B, 2)

        # occupancy maps
        feats.append(self.static_map_enc(obs_dict['static_map'].float()))    # (B, map_feat_dim)
        feats.append(self.movable_map_enc(obs_dict['movable_map'].float()))  # (B, map_feat_dim)

        # movable positions: mixer + valid-count mean pool
        mov = obs_dict['movable_positions']  # (B, K, To, 2)
        mask = obs_dict['box_mask'].float()  # (B, K)
        box_poses = mov.reshape(B, mov.shape[1], -1)  # (B, K, To*2)
        box_feats = self.box_mixer(box_poses, mask)   # (B, K, D_mix)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        feats.append(box_feats.sum(dim=1) / denom)    # (B, D_mix)

        # skill token
        feats.append(self.skill_embed(obs_dict['skill_token']))  # (B, skill_embed_dim)

        return self.proj(torch.cat(feats, dim=-1))  # (B, output_dim)
