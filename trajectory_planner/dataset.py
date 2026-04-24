import torch
import copy
import numpy as np
from typing import Dict
from envs_training.training_offline_methods.utils.pytorch_util import dict_apply
from envs_training.training_offline_methods.utils.replay_buffer import ReplayBuffer
from envs_training.training_offline_methods.utils.sampler import (
    SequenceSampler, get_val_mask, downsample_mask
)
from trajectory_planner.planner_components.normalizer import LinearNormalizer
from skills.vocab import DEFAULT_SKILL_VOCAB
from einops import rearrange

SKILL_TO_TOKEN = {name: i for i, name in enumerate(DEFAULT_SKILL_VOCAB)}
INVALID_TOKEN = -1


class Dataset(torch.utils.data.Dataset):
    """
    Dataset for the causal 2-phase diffusion planner -> both sampling methods
    Reads from the collector's zarr
    All coordinates are in the global (world) frame

    Output:
        - robot_traj: (T, 4) global robot trajectory [x, y, sin(theta), cos(theta)] -> zero-padded after skill boundary
        - target_traj: (T, 2) global target box trajectory [x, y] -> zero-padded after skill boundary
        - goal_pose: (2,) global goal position [x, y] at obs_step
            - for a navigateTo: goal position for box and robot is just the box's current position
            - pushBoxToGoal: goal position for box and robot is the position of the goal slot
        - movable_positions: (K, n_obs, 2)  global [x, y] of K nearest unplaced non-target boxes over obs window
            - K set fixed at obs_step by distance to robot
        - static_map: (1, H, W) static obstacle occupancy map at obs_step
        - movable_map: (1, H, W) movable object occupancy map at obs_step
        - skill_token: skill index at obs_step
        - valid_len: steps until first skill change (for loss masking)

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
                'all_poses', 'box_placed', 'target_box_idx',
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
        return val_set

    # helpers
    @staticmethod
    def _skill_labels_to_tokens(skill_labels):
        """
        Convert array of skill label strings to integer tokens
        """
        tokens = np.full(len(skill_labels), INVALID_TOKEN, dtype=np.int64)

        for i, label in enumerate(skill_labels):
            label_str = str(label)
            if label_str in SKILL_TO_TOKEN:
                tokens[i] = SKILL_TO_TOKEN[label_str]
        return tokens

    def _get_k_nearest_unplaced(self, all_poses, box_placed, target_idx, obs_step):
        """
        Find K nearest unplaced non-target boxes at obs_step

        args:
            - all_poses: (T, N_objs, 3) -> col 0 = robot, col i+1 = box_i
            - box_placed: (T, max_boxes) bool
            - target_idx: int — target box index (0-based among boxes; col in all_poses = target_idx + 1)
            - obs_step: int

        return: (K,) int array of all_poses column indices for the K nearest, -1 for padding
        """
        K = self.k_nearest
        robot_xy = all_poses[obs_step, 0, :2]
        placed = box_placed[obs_step]  # (max_boxes,) bool
        n_boxes = placed.shape[0]

        candidates = []
        for box_i in range(n_boxes):
            col = box_i + 1
            if box_i == target_idx:
                # ! skipping the target since this is intended to include nearby unplaced boxes that we want to avoid 
                continue
            if placed[box_i]:
                continue

            pos = all_poses[obs_step, col, :2]
            if np.any(np.isnan(pos)):
                continue  # check for unused padded slot
            dist = np.linalg.norm(pos - robot_xy)
            candidates.append((col, dist))

        candidates.sort(key=lambda x: x[1])

        result = np.full(K, -1, dtype=np.int64)
        for i, (col, _) in enumerate(candidates[:K]):
            result[i] = col
        return result

    def _get_valid_episode_mask(self, max_xy_delta: float = 1.0):
        """
        Filters out corrupted (teleporting) episodes
        """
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

    def get_normalizer(self, mode='limits', **kwargs):
        """
        Fit normalizers on global positions and conditioning inputs (that need a normalizer)
        Subsamples up to 10,000 windows only so its faster

        Returns a LinearNormalizer with keys:
            - robot_traj  (4,) — [x, y, sin(theta), cos(theta)]
            - target_traj  (2,) — [x, y]
            - goal_pose  (2,) — [x, y]
            - movable_positions  (2,) — [x, y] (fitted over all K boxes and obs steps)
        """
        n_samples = min(len(self.sampler), 10000)
        stride = max(1, len(self.sampler) // n_samples)

        obs_step = self.n_obs - 1
        all_robot = []
        all_target = []
        all_goal_pose = []
        all_movable_pos = []
        all_target_pose = []

        for idx in range(0, len(self.sampler), stride):
            sample = self.sampler.sample_sequence(idx)
            all_poses = sample['all_poses'].astype(np.float32)  # (T, N_objs, 3)
            box_placed = sample['box_placed']  # (T, max_boxes)
            target_idx_arr = sample['target_box_idx']  # (T,)
            goal_pos = sample['goal_box_position'].astype(np.float32)  # (T, 2)
            skill_labels = sample['skill_label']  # (T,)

            skill_tokens = self._skill_labels_to_tokens(skill_labels)
            if skill_tokens[obs_step] == INVALID_TOKEN:
                continue
            future_tokens = skill_tokens[obs_step:]
            skill_change = np.where(future_tokens[0] != future_tokens)[0]
            valid_len = obs_step + int(skill_change[0]) if len(skill_change) > 0 else len(skill_tokens)
            if valid_len <= obs_step:
                continue

            # robot: 4D
            robot_xy = all_poses[:valid_len, 0, :2]
            robot_angle = all_poses[:valid_len, 0, 2]
            robot_4d = np.stack([robot_xy[:, 0], robot_xy[:, 1],
                                 np.sin(robot_angle), np.cos(robot_angle)], axis=-1)
            all_robot.append(robot_4d)

            # target: 2D
            target_idx = int(target_idx_arr[obs_step])
            if target_idx >= 0:
                target_col = target_idx + 1
                all_target.append(all_poses[:valid_len, target_col, :2])
                all_target_pose.append(all_poses[obs_step, target_col, :2])
            else:
                all_target.append(np.zeros((valid_len, 2), dtype=np.float32))
                all_target_pose.append(np.zeros(2, dtype=np.float32))

            # goal -> nan at end of episode when all boxes placed, skip
            gp = goal_pos[obs_step].copy()
            if np.any(np.isnan(gp)):
                continue
            all_goal_pose.append(gp)

            # K nearest unplaced non-target boxes (only non-padded entries for fitting stats)
            k_cols = self._get_k_nearest_unplaced(all_poses, box_placed, target_idx, obs_step)
            for ki in range(self.k_nearest):
                col = k_cols[ki]
                if col >= 0:
                    all_movable_pos.append(all_poses[:obs_step + 1, col, :2].reshape(-1, 2))

        robot_arr = np.concatenate(all_robot, axis=0)
        target_arr = np.concatenate(all_target, axis=0)
        goal_pose_arr = np.stack(all_goal_pose, axis=0)
        movable_pos_arr = np.concatenate(all_movable_pos, axis=0)
        target_pose_arr = np.stack(all_target_pose, axis=0)

        def _debug_print(name, arr):
            n_feat = arr.shape[-1]
            labels = ['x', 'y', 'sin', 'cos'][:n_feat]
            flat = arr.reshape(-1, n_feat)
            for i, ax in enumerate(labels):
                col = flat[:, i]
                print(f"    [dataset stats] {name}.{ax}: min={col.min():.4f}, "
                      f"max={col.max():.4f}, mean={col.mean():.4f}, std={col.std():.4f}")

        _debug_print('robot_traj', robot_arr)
        _debug_print('target_traj', target_arr)
        _debug_print('goal_pose', goal_pose_arr)
        _debug_print('movable_positions', movable_pos_arr)
        _debug_print('target_pose', target_pose_arr)

        normalizer = LinearNormalizer()
        normalizer.fit(data={
            'robot_traj': robot_arr,
            'target_traj': target_arr,
            'goal_pose': goal_pose_arr,
            'movable_positions': movable_pos_arr,
            'target_pose': target_pose_arr,
        }, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def _sample_to_data(self, sample: dict) -> dict:
        obs_step = self.n_obs - 1

        all_poses = sample['all_poses'].astype(np.float32)  # (T, N_objs, 3)
        box_placed = sample['box_placed']  # (T, max_boxes)
        target_idx_arr = sample['target_box_idx']  # (T,)
        goal_pos = sample['goal_box_position'].astype(np.float32)  # (T, 2)
        skill_labels = sample['skill_label']  # (T,)
        static_map_raw = sample['static_map'].astype(np.float32)  # (T, H, W)
        movable_map_raw = sample['movable_map'].astype(np.float32)  # (T, H, W)

        # Convert skill labels to tokens
        skill_tokens = self._skill_labels_to_tokens(skill_labels)

        # Skill boundary: zero-pad beyond first skill change after obs_step
        # Only search from obs_step onward so the observation history is never zeroed out
        if skill_tokens[obs_step] == INVALID_TOKEN:
            valid_len = 0
        else:
            future_tokens = skill_tokens[obs_step:]
            future_invalid = (future_tokens == INVALID_TOKEN)
            skill_change = np.where((future_tokens[0] != future_tokens) | future_invalid)[0]
            valid_len = obs_step + int(skill_change[0]) if len(skill_change) > 0 else len(skill_tokens)

        # Robot trajectory: 4D (x, y, sin(theta), cos(theta)) in global frame
        robot_xy = all_poses[:, 0, :2]
        robot_angle = all_poses[:, 0, 2]
        robot_traj = np.stack([robot_xy[:, 0], robot_xy[:, 1],
                               np.sin(robot_angle), np.cos(robot_angle)], axis=-1)
        robot_traj[valid_len:] = 0.0

        # Target box trajectory: 2D (x, y) in global frame
        target_idx = int(target_idx_arr[obs_step])
        T = all_poses.shape[0]
        if target_idx >= 0:
            target_col = target_idx + 1
            target_traj = all_poses[:, target_col, :2].copy()
            target_xy = all_poses[obs_step, target_col, :2].copy() # (2,)
        else:
            target_traj = np.zeros((T, 2), dtype=np.float32)
            target_xy = np.zeros(2, dtype=np.float32)
        target_traj[valid_len:] = 0.0

        # Goal pose -> nan at end of episode when all boxes placed, clamp valid_len so no future gradients
        goal_xy = goal_pos[obs_step].copy()
        if np.any(np.isnan(goal_xy)):
            goal_xy = np.full(2, 0.0, dtype=np.float32)
            valid_len = obs_step

        # K nearest unplaced non-target boxes (follows same K nearest boxes over window)
        K = self.k_nearest
        n_obs = self.n_obs
        k_cols = self._get_k_nearest_unplaced(all_poses, box_placed, target_idx, obs_step)
        mov_xy = np.zeros((K, n_obs, 2), dtype=np.float32)
        box_mask = (k_cols >= 0)
        for ki in range(K):
            col = k_cols[ki]
            if col >= 0:
                mov_xy[ki] = all_poses[:obs_step + 1, col, :2]

        # Occupancy maps at obs_step
        static_map = static_map_raw[obs_step][np.newaxis]
        movable_map = movable_map_raw[obs_step][np.newaxis]

        return {
            'robot_traj': robot_traj,
            'target_traj': target_traj,
            'goal_pose': goal_xy,
            'movable_positions': mov_xy,
            'box_mask': box_mask,
            'target_pose': target_xy,
            'static_map': static_map,
            'movable_map': movable_map,
            'skill_token': np.array(skill_tokens[obs_step], dtype=np.int64),
            'valid_len': np.array(valid_len, dtype=np.int64),
        }

    def __len__(self) -> int:
        return len(self.sampler)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        return dict_apply(data, torch.from_numpy)
