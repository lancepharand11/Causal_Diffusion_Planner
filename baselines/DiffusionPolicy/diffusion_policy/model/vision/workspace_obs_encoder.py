"""
WorkspaceObsEncoder — multi-modal obs encoder for the DP baseline.

Handles all modalities produced by WorkspaceDataset:

    image            (B, To, C, H, W)    → per-frame RGB backbone
    robot_traj       (B, To, 4)          → flattened
    target_traj      (B, n_obs, 2)       → flattened
    goal_pose        (B, 2)              → passed through
    static_map       (B, 1, H_m, W_m)   → small CNN
    movable_map      (B, 1, H_m, W_m)   → small CNN
    movable_positions(B, K, n_obs, 2)   → masked + flattened
    box_mask         (B, K)   float      → appended raw
    skill_token      (B,)     int64      → nn.Embedding

Returns a single (B, output_dim) global conditioning vector.

NOTE: this encoder handles temporal aggregation internally
(sets `handles_temporal = True`), so policy.py must NOT
reshape the obs dict per-timestep before calling it.
"""
import torch
import torch.nn as nn
from diffusion_policy.model.common.module_attr_mixin import ModuleAttrMixin


class OccMapEncoder(nn.Module):
    """
    Small CNN for a single-channel binary occupancy map (1, H, W).
    Two conv+pool stages → linear projection → out_dim.
    """

    def __init__(self, map_h: int, map_w: int, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat_dim = self.net(torch.zeros(1, 1, map_h, map_w)).shape[1]
        self.proj = nn.Linear(flat_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, H, W) → (B, out_dim)
        return self.proj(self.net(x))


class WorkspaceObsEncoder(ModuleAttrMixin):
    """
    Encodes WorkspaceDataset obs dict → (B, output_dim) global cond vector.

    Constructor args
    ----------------
    rgb_model       : nn.Module  (B*To, C, H, W) → (B*To, rgb_feat_dim)
    rgb_feat_dim    : int        output dim of rgb_model
    map_h, map_w    : int        spatial size of occ maps
    n_obs_steps     : int        To — observation window length
    k_nearest       : int        K — nearby boxes tracked
    n_skills        : int        vocabulary size for skill token (default 2)
    map_feat_dim    : int        CNN output dim per occ map (default 64)
    skill_embed_dim : int        skill embedding dim (default 16)
    output_dim      : int        final projection output size (default 512)
    """

    # Signals to policy.py that this encoder handles temporal aggregation
    # internally, so policy must NOT flatten (B, To, ...) to (B*To, ...) before
    # calling forward().
    handles_temporal: bool = True

    def __init__(self,
                 rgb_model: nn.Module,
                 rgb_feat_dim: int,
                 map_h: int,
                 map_w: int,
                 n_obs_steps: int,
                 k_nearest: int,
                 n_skills: int = 2,
                 map_feat_dim: int = 64,
                 skill_embed_dim: int = 16,
                 output_dim: int = 512):
        super().__init__()

        self.n_obs_steps = n_obs_steps
        self.k_nearest = k_nearest
        self._output_dim = output_dim

        self.rgb_model = rgb_model
        self.static_map_enc = OccMapEncoder(map_h, map_w, map_feat_dim)
        self.movable_map_enc = OccMapEncoder(map_h, map_w, map_feat_dim)
        self.skill_embed = nn.Embedding(n_skills, skill_embed_dim)

        # Flat feature sizes:
        #   rgb               : To * rgb_feat_dim
        #   robot_pose        : To * 4
        #   target_history    : n_obs * 2  (n_obs == To)
        #   goal_pose         : 2
        #   static_map        : map_feat_dim
        #   movable_map       : map_feat_dim
        #   movable_positions : K * n_obs * 2
        #   box_mask          : K
        #   skill_embed       : skill_embed_dim
        total_flat = (
            n_obs_steps * rgb_feat_dim
            + n_obs_steps * 4
            + n_obs_steps * 2
            + 2
            + map_feat_dim
            + map_feat_dim
            + k_nearest * n_obs_steps * 2
            + k_nearest
            + skill_embed_dim
        )

        self.proj = nn.Sequential(
            nn.Linear(total_flat, total_flat // 2),
            nn.ReLU(),
            nn.Linear(total_flat // 2, output_dim),
        )

    # ------------------------------------------------------------------
    def output_shape(self):
        """Returns (output_dim,) — used by policy.py to set global_cond_dim."""
        return (self._output_dim,)

    # ------------------------------------------------------------------
    def forward(self, obs_dict: dict) -> torch.Tensor:
        """
        Parameters
        ----------
        obs_dict : dict with keys (after slicing to n_obs_steps where applicable)
            image              (B, To, C, H, W)
            robot_traj         (B, To, 4)
            target_traj        (B, To, 2)
            goal_pose          (B, 2)
            static_map         (B, 1, H_m, W_m)
            movable_map        (B, 1, H_m, W_m)
            movable_positions  (B, K, To, 2)
            box_mask           (B, K)   float
            skill_token        (B,)     int64
    s
        Returns
        -------
        (B, output_dim) float tensor
        """
        B = obs_dict['image'].shape[0]
        feats = []

        # ── RGB image ──────────────────────────────────────────────────
        img = obs_dict['image']                            # (B, To, C, H, W)
        img_flat = img.reshape(B * self.n_obs_steps, *img.shape[2:])
        rgb_feat = self.rgb_model(img_flat.float())        # (B*To, F)
        feats.append(rgb_feat.reshape(B, -1))              # (B, To*F)

        # ── Robot pose ─────────────────────────────────────────────────
        feats.append(obs_dict['robot_traj'].reshape(B, -1))   # (B, To*4)

        # ── Target trajectory ──────────────────────────────────────────
        feats.append(obs_dict['target_traj'].reshape(B, -1))  # (B, To*2)

        # ── Goal pose ──────────────────────────────────────────────────
        feats.append(obs_dict['goal_pose'])                     # (B, 2)

        # ── Occupancy maps ─────────────────────────────────────────────
        static_map = obs_dict['static_map'].float()
        if static_map.shape[1] > 1:
            static_map = static_map.max(dim=1, keepdim=True).values
        feats.append(self.static_map_enc(static_map))                        # (B, map_feat_dim)

        movable_map = obs_dict['movable_map'].float()
        if movable_map.shape[1] > 1:
            movable_map = movable_map.max(dim=1, keepdim=True).values
        feats.append(self.movable_map_enc(movable_map))                      # (B, map_feat_dim)

        # ── Movable positions (zero-out padding slots) ─────────────────
        mov = obs_dict['movable_positions']            # (B, K, To, 2)
        mask = obs_dict['box_mask'].float()            # (B, K)
        mov = mov * mask.unsqueeze(-1).unsqueeze(-1)  # broadcast → (B, K, To, 2)
        feats.append(mov.reshape(B, -1))               # (B, K*To*2)
        feats.append(mask)                             # (B, K)

        # ── Skill token ────────────────────────────────────────────────
        feats.append(self.skill_embed(obs_dict['skill_token']))  # (B, skill_embed_dim)

        # ── Project ────────────────────────────────────────────────────
        return self.proj(torch.cat(feats, dim=-1))     # (B, output_dim)
