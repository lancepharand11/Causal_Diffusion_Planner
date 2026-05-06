import torch
import copy
import numpy as np
from einops import rearrange
from pathlib import Path
from typing import Dict
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask
)
from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy.common.normalize_util import get_image_range_normalizer
from skills.vocab import DEFAULT_SKILL_VOCAB

SKILL_TO_TOKEN = {name: i for i, name in enumerate(DEFAULT_SKILL_VOCAB)}
INVALID_TOKEN = -1


class Dataset(torch.utils.data.Dataset):
    """
    Read zarr data and put in form for training.
    Loads RGB + structured obs (occ maps, goal, target, nearby boxes, skill).

    Output per sample:
        image              : (horizon, C, H, W)     — robot-centric RGB crop
        robot_pose         : (horizon, 4)           — [x, y, sin(θ), cos(θ)]
        target_history     : (n_obs, 2)             — target position over obs window
        goal_pose          : (2,)                   — goal position at obs_step
        static_map         : (1, H, W)              — occ map at obs_step
        movable_map        : (1, H, W)              — occ map at obs_step
        movable_positions  : (K, n_obs, 2)          — K nearest non-target boxes over obs window
        skill_token        : scalar int64           — skill index at obs_step
    
    based on: https://github.com/real-stanford/diffusion_policy/tree/main/diffusion_policy/dataset
    """
    def __init__(self,
                 zarr_path,
                 horizon=1,
                 n_obs=1,
                 k_nearest=3,
                 pad_before=0,
                 pad_after=0,
                 seed=42,
                 val_ratio=0.0,
                 max_train_episodes=None):

        super().__init__()
        self.n_obs = n_obs
        self.k_nearest = k_nearest

        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, keys=[
                'rgb', 'all_poses', 'box_placed', 'target_box_idx',
                'goal_box_position', 'skill_label',
                'static_map', 'movable_map',
            ])

        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask,
            max_n=max_train_episodes,
            seed=seed)

        valid_eps_mask = self._get_valid_episode_mask()
        train_mask = train_mask & valid_eps_mask
        val_mask = val_mask & valid_eps_mask
        self.val_mask = val_mask
        self.train_mask = train_mask

        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=train_mask)
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=self.val_mask)
        val_set.train_mask = self.val_mask
        return val_set

    # helpers (ported from trajectory_planner/dataset.py)
    def _get_valid_episode_mask(self, max_xy_delta: float = 1.0):
        """Filter out corrupted (teleporting) episodes."""
        all_poses = self.replay_buffer['all_poses'][:]  # (N, N_objs, 3)
        eps_ends = self.replay_buffer.episode_ends
        n_eps = len(eps_ends)
        valid_eps_mask = np.ones(n_eps, dtype=bool)

        ep_start = 0
        for ep_idx in range(n_eps):
            ep_end = int(eps_ends[ep_idx])
            ep_poses = all_poses[ep_start:ep_end]
            robot_deltas = ep_poses[1:, 0, :2] - ep_poses[:-1, 0, :2]
            if (np.abs(robot_deltas) > max_xy_delta).any():
                valid_eps_mask[ep_idx] = False
            ep_start = ep_end

        n_bad = (~valid_eps_mask).sum()
        print(f"[Episode filter]: Filtered out {n_bad} large robot delta episodes")
        return valid_eps_mask

    @staticmethod
    def _skill_labels_to_tokens(skill_labels):
        tokens = np.full(len(skill_labels), INVALID_TOKEN, dtype=np.int64)
        for i, label in enumerate(skill_labels):
            label_str = str(label)
            if label_str in SKILL_TO_TOKEN:
                tokens[i] = SKILL_TO_TOKEN[label_str]
        return tokens

    def _get_k_nearest_unplaced(self, all_poses, box_placed, target_idx, obs_step):
        """
        Find K nearest unplaced non-target boxes at obs_step.
        Returns (K,) int array of all_poses column indices; -1 for padding.
        """
        K = self.k_nearest
        robot_xy = all_poses[obs_step, 0, :2]
        placed = box_placed[obs_step]
        n_boxes = placed.shape[0]

        candidates = []
        for box_i in range(n_boxes):
            col = box_i + 1
            if box_i == target_idx:
                continue
            if placed[box_i]:
                continue
            pos = all_poses[obs_step, col, :2]
            if np.any(np.isnan(pos)):
                continue
            dist = np.linalg.norm(pos - robot_xy)
            candidates.append((col, dist))

        candidates.sort(key=lambda x: x[1])
        result = np.full(K, -1, dtype=np.int64)
        for i, (col, _) in enumerate(candidates[:K]):
            result[i] = col
        return result

    def get_normalizer(self, mode='limits', **kwargs):
        all_poses = self.replay_buffer['all_poses'][:]   # (N, N_objs, 3)
        goal_pos = self.replay_buffer['goal_box_position'][:]  # (N, 2)

        robot_xy = all_poses[:, 0, :2]
        robot_angle = all_poses[:, 0, 2]
        robot_4d = np.stack([robot_xy[:, 0], robot_xy[:, 1],
                             np.sin(robot_angle), np.cos(robot_angle)], axis=-1)  # (N, 4)

        # use non-NaN goal positions for goal/target normalizers
        valid = ~np.any(np.isnan(goal_pos), axis=-1)
        goal_pos_valid = goal_pos[valid]

        # movable positions: all non-robot, non-NaN box xy across all timesteps
        n_objs = all_poses.shape[1]
        all_box_xy = all_poses[:, 1:, :2].reshape(-1, 2)
        valid_box = ~np.any(np.isnan(all_box_xy), axis=-1)
        movable_pos_arr = all_box_xy[valid_box]

        normalizer = LinearNormalizer()
        normalizer.fit(data={
            'action': robot_4d,
            'robot_pose': robot_4d,
            'goal_pose': goal_pos_valid,
            'target_history': goal_pos_valid,   # same coordinate space as goal
            'movable_positions': movable_pos_arr,
        }, last_n_dims=1, mode=mode, **kwargs)
        normalizer['image'] = get_image_range_normalizer()
        normalizer['static_map'] = get_image_range_normalizer()
        normalizer['movable_map'] = get_image_range_normalizer()
        return normalizer

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample: dict) -> dict:
        obs_step = self.n_obs - 1  # last step of the obs window within the horizon slice

        rgb = sample['rgb'].astype(np.float32)                      # (T, H, W, C)
        all_poses = sample['all_poses'].astype(np.float32)          # (T, N_objs, 3)
        box_placed = sample['box_placed']                           # (T, max_boxes)
        target_idx_arr = sample['target_box_idx']                   # (T,)
        goal_pos = sample['goal_box_position'].astype(np.float32)   # (T, 2)
        skill_labels = sample['skill_label']                        # (T,)
        static_map_raw = sample['static_map'].astype(np.float32)    # (T, H, W)
        movable_map_raw = sample['movable_map'].astype(np.float32)  # (T, H, W)

        # RGB: (T, C, H, W), normalised to [0, 1]
        image = rearrange(rgb / 255.0, "t h w c -> t c h w")

        # Robot trajectory: (T, 4) [x, y, sin(θ), cos(θ)]
        robot_xy = all_poses[:, 0, :2]
        robot_angle = all_poses[:, 0, 2]
        robot_4d = np.stack([robot_xy[:, 0], robot_xy[:, 1],
                             np.sin(robot_angle), np.cos(robot_angle)], axis=-1)

        # Skill token at obs_step
        skill_tokens = self._skill_labels_to_tokens(skill_labels)
        skill_token = np.array(skill_tokens[obs_step], dtype=np.int64)

        # Target position history over obs window: (n_obs, 2)
        # all_poses[:obs_step+1] gives exactly n_obs rows
        target_idx = int(target_idx_arr[obs_step])
        if target_idx >= 0:
            target_col = target_idx + 1
            target_hist = all_poses[:obs_step + 1, target_col, :2].copy()
        else:
            target_hist = np.zeros((self.n_obs, 2), dtype=np.float32)

        # Goal pose at obs_step: (2,)
        goal_xy = goal_pos[obs_step].copy()
        if np.any(np.isnan(goal_xy)):
            goal_xy = np.zeros(2, dtype=np.float32)

        # Occupancy maps at obs_step: (1, H, W)
        static_map = static_map_raw[obs_step][np.newaxis]
        movable_map = movable_map_raw[obs_step][np.newaxis]

        # K nearest unplaced non-target boxes over obs window: (K, n_obs, 2)
        K = self.k_nearest
        k_cols = self._get_k_nearest_unplaced(all_poses, box_placed, target_idx, obs_step)
        mov_xy = np.zeros((K, self.n_obs, 2), dtype=np.float32)
        box_mask = (k_cols >= 0)
        for ki in range(K):
            col = k_cols[ki]
            if col >= 0:
                mov_xy[ki] = all_poses[:obs_step + 1, col, :2]

        return {
            'obs': {
                'image': image,                 # (T, C, H, W)
                'robot_pose': robot_4d,         # (T, 4)
                'target_history': target_hist,  # (n_obs, 2)
                'goal_pose': goal_xy,           # (2,)
                'static_map': static_map,       # (1, H, W)
                'movable_map': movable_map,     # (1, H, W)
                'movable_positions': mov_xy,    # (K, n_obs, 2)
                'box_mask': box_mask,           # (K,)
                'skill_token': skill_token,     # scalar int64
            },
            'action': robot_4d
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        torch_data = dict_apply(data, torch.from_numpy)
        return torch_data


def test():
    import os
    zarr_path = os.path.expanduser('data_combined/merged.zarr')
    dataset = Dataset(zarr_path, horizon=16, n_obs=4, k_nearest=3, val_ratio=0.1)
    first = dataset[0]
    print("image:             ", first['obs']['image'].shape)
    print("robot_pose:        ", first['obs']['robot_pose'].shape)
    print("target_history:    ", first['obs']['target_history'].shape)
    print("goal_pose:         ", first['obs']['goal_pose'].shape)
    print("static_map:        ", first['obs']['static_map'].shape)
    print("movable_map:       ", first['obs']['movable_map'].shape)
    print("movable_positions: ", first['obs']['movable_positions'].shape)
    print("box_mask:          ", first['obs']['box_mask'].shape)
    print("skill_token:       ", first['obs']['skill_token'])
    print("actions:           ", first['action'].shape)

if __name__ == "__main__":
    test()
