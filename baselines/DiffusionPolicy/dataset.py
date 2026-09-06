import math
import torch
import copy
import numpy as np
import pygame
from einops import rearrange
from pathlib import Path
from typing import Dict
from scipy.ndimage import distance_transform_edt
from baselines.DiffusionPolicy.diffusion_policy.common.pytorch_util import dict_apply
# from diffusion_policy.common.replay_buffer import ReplayBuffer
# from diffusion_policy.common.sampler import (
#     SequenceSampler, get_val_mask, downsample_mask
# )
from trajectory_planner.dataset import carve_goal_disk
from envs_training.training_offline_methods.utils.replay_buffer import ReplayBuffer
from envs_training.training_offline_methods.utils.sampler import (
    SequenceSampler, get_val_mask, downsample_mask
)
from baselines.DiffusionPolicy.diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from baselines.DiffusionPolicy.diffusion_policy.common.normalize_util import get_image_range_normalizer
from skills.vocab import DEFAULT_SKILL_VOCAB
from trajectory_planner.dataset import (
    _world_polygon_to_robot_pixels,
    _rasterize_world_polygons,
    _body_to_world_polygon,
    _augment_grid,
)

SKILL_TO_TOKEN = {name: i for i, name in enumerate(DEFAULT_SKILL_VOCAB)}
INVALID_TOKEN = -1


class Dataset(torch.utils.data.Dataset):
    """
    Read zarr data and put in form for training.
    Loads RGB + structured obs (occ maps, goal, target, nearby boxes, skill).

    ! IMP: must run preprocess_next_push_goal.py if using a newly collected dataset

    Output per sample:
        image : (horizon, C, H, W) — robot-centric RGB crop
        robot_traj : (horizon, 4) — [x, y, sin(theta), cos(th)] in obs-step robot frame
        target_traj : (n_obs, 2) — target xy over obs window in obs-step robot frame
        goal_pose : (2,) — next_push_goal at obs_step, in obs-step robot frame
        static_map : (2, H, W) — [occ, normalized EDT]
        movable_map : (3, H, W) | (1, H, W)  — segmented [robot, target, goal_slot] when geometry given, legacy 1-ch fallback
        movable_positions : (K, n_obs, 2) — K nearest non-target boxes over obs window, in obs-step robot frame
        box_mask : (K,) — bool, True for valid slots
        skill_token : scalar int64 — skill index at obs_step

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
                 max_train_episodes=None,
                 robot_radius_px=None,
                 robot_body_polys=None,
                 box_half_extent=None,
                 goal_render_half=None,
                 occ_size=None,
                 local_map_width=None,
                 morph_aug_prob=0.4,
                 morph_aug_kernel=3,
                 pose_jitter_xy_std=0.0,
                 pose_jitter_angle_std=0.0,
                 goal_exclusion_radius=0.1,
                 no_image_obs=False):

        super().__init__()
        self.n_obs = n_obs
        self.k_nearest = k_nearest
        self.no_image_obs = bool(no_image_obs)

        zarr_keys = [
            'all_poses', 'box_placed', 'target_box_idx',
            'goal_box_position', 'skill_label',
            'static_map', 'movable_map',
            'next_push_goal',
        ]
        if not self.no_image_obs:
            zarr_keys.insert(0, 'rgb')
        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, keys=zarr_keys)

        # geometry for on-the-fly segmented movable map + EDT
        self.robot_body_polys = (
            [np.asarray(p, dtype=np.float32) for p in robot_body_polys]
            if robot_body_polys is not None else None
        )
        self.box_half_extent = float(box_half_extent) if box_half_extent is not None else None
        self.goal_render_half = (
            float(goal_render_half) if goal_render_half is not None
            else (float(box_half_extent) if box_half_extent is not None else None)
        )
        self.occ_size = int(occ_size) if occ_size is not None else None
        self.occ_ppm = (
            float(occ_size) / float(local_map_width)
            if occ_size is not None and local_map_width is not None else None
        )
        self.robot_radius_px = robot_radius_px
        self._occ_surf = None
        self.morph_aug_prob = float(morph_aug_prob)
        self.morph_aug_kernel = int(morph_aug_kernel)
        self.pose_jitter_xy_std = float(pose_jitter_xy_std)
        self.pose_jitter_angle_std = float(pose_jitter_angle_std)
        # ! must match ObsBuilder.goal_exclusion_radius at eval
        self.goal_exclusion_radius = float(goal_exclusion_radius)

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
    @staticmethod
    def _to_robot_frame_xy(world_xy, robot_xy, robot_heading):
        """
        Transform world-frame coords into the robot frame at obs_step
        rotate (world - robot_xy) by R(pi/2 - heading)
        """
        theta = np.pi / 2.0 - float(robot_heading)
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        rot = np.asarray([[cos_t, -sin_t],
                          [sin_t,  cos_t]], dtype=np.float32)
        delta = (np.asarray(world_xy, dtype=np.float32)
                 - np.asarray(robot_xy, dtype=np.float32))
        return delta @ rot.T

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

    def _has_segmented_map_geom(self):
        return (self.robot_body_polys is not None
                and self.box_half_extent is not None
                and self.goal_render_half is not None
                and self.occ_size is not None
                and self.occ_ppm is not None)

    def _get_occ_surf(self):
        if self._occ_surf is None:
            self._occ_surf = pygame.Surface((self.occ_size, self.occ_size))
        return self._occ_surf

    def _build_segmented_movable_map(self, robot_xy, robot_angle,
                                     target_xy, target_angle, goal_xy,
                                     skill_token=None):
        """
        Robot-centric 3-channel segmented map [robot, target_box, goal_slot].
        Erosion disabled on the box channel when skill is PushBoxToGoal so we
        don't manufacture a robot-box gap on contact frames.
        """
        surf = self._get_occ_surf()

        target_xy_j = np.asarray(target_xy, dtype=np.float32).copy()
        target_angle_j = float(target_angle)
        goal_xy_j = np.asarray(goal_xy, dtype=np.float32).copy()
        if self.pose_jitter_xy_std > 0.0:
            target_xy_j += np.random.randn(2).astype(np.float32) * self.pose_jitter_xy_std
            goal_xy_j += np.random.randn(2).astype(np.float32) * self.pose_jitter_xy_std
        if self.pose_jitter_angle_std > 0.0:
            target_angle_j += float(np.random.randn() * self.pose_jitter_angle_std)

        robot_world = [_body_to_world_polygon(p, robot_xy, robot_angle) for p in self.robot_body_polys]
        ch_robot = _rasterize_world_polygons(robot_world, robot_xy, robot_angle, self.occ_size, self.occ_ppm, surf)

        h = self.box_half_extent
        box_body = np.array([[-h, -h], [h, -h], [h, h], [-h, h]], dtype=np.float32)
        box_world = _body_to_world_polygon(box_body, target_xy_j, target_angle_j)
        ch_target = _rasterize_world_polygons([box_world], robot_xy, robot_angle, self.occ_size, self.occ_ppm, surf)
        if self.morph_aug_prob > 0.0:
            allow_erode_box = (skill_token != SKILL_TO_TOKEN.get("PushBoxToGoal", -1))
            ch_target = _augment_grid(ch_target, prob=self.morph_aug_prob,
                                      kernel_size=self.morph_aug_kernel,
                                      allow_erode=allow_erode_box)

        g = self.goal_render_half
        goal_body = np.array([[-g, -g], [g, -g], [g, g], [-g, g]], dtype=np.float32)
        goal_world = goal_body + goal_xy_j
        ch_goal = _rasterize_world_polygons([goal_world], robot_xy, robot_angle, self.occ_size, self.occ_ppm, surf)
        if self.morph_aug_prob > 0.0:
            ch_goal = _augment_grid(ch_goal, prob=self.morph_aug_prob, kernel_size=self.morph_aug_kernel)

        return np.stack([ch_robot, ch_target, ch_goal], axis=0)

    def get_normalizer(self, mode='gaussian', **kwargs):
        """
        Subsamples up to 10,000 windows for fitting stats (avoids loading full replay buffer into mem)
        """
        n_samples = min(len(self.sampler), 10000)
        stride = max(1, len(self.sampler) // n_samples)

        obs_step = self.n_obs - 1
        all_robot = []
        all_target = []
        all_goal_pose = []
        all_movable_pos = []

        for idx in range(0, len(self.sampler), stride):
            sample = self.sampler.sample_sequence(idx)
            all_poses = sample['all_poses'].astype(np.float32)            # (T, N_objs, 3)
            box_placed = sample['box_placed']
            target_idx_arr = sample['target_box_idx']
            next_push_goal = sample['next_push_goal'].astype(np.float32)  # (T, 2)

            # robot pose at obs_step -> defines the obs-step robot frame
            obs_robot_xy = all_poses[obs_step, 0, :2].copy()
            obs_robot_theta = float(all_poses[obs_step, 0, 2])

            # robot_4d in obs-step robot frame
            robot_xy_rf = self._to_robot_frame_xy(all_poses[:, 0, :2], obs_robot_xy, obs_robot_theta)
            robot_angle_rf = all_poses[:, 0, 2] + (np.pi / 2.0 - obs_robot_theta)
            robot_4d = np.stack([robot_xy_rf[:, 0], robot_xy_rf[:, 1],
                                 np.sin(robot_angle_rf), np.cos(robot_angle_rf)], axis=-1).astype(np.float32)
            all_robot.append(robot_4d)

            target_idx = int(target_idx_arr[obs_step])
            if target_idx >= 0:
                target_col = target_idx + 1
                target_xy_w = all_poses[:obs_step + 1, target_col, :2]
                if not np.any(np.isnan(target_xy_w)):
                    target_xy_rf = self._to_robot_frame_xy(target_xy_w, obs_robot_xy, obs_robot_theta)
                    all_target.append(target_xy_rf.astype(np.float32))

            gp = next_push_goal[obs_step].copy()
            if not np.any(np.isnan(gp)):
                gp_rf = self._to_robot_frame_xy(
                    gp[np.newaxis, :], obs_robot_xy, obs_robot_theta
                )[0].astype(np.float32)
                all_goal_pose.append(gp_rf)

            k_cols = self._get_k_nearest_unplaced(all_poses, box_placed, target_idx, obs_step)
            for ki in range(self.k_nearest):
                col = k_cols[ki]
                if col >= 0:
                    mov_xy = all_poses[:obs_step + 1, col, :2]
                    if not np.any(np.isnan(mov_xy)):
                        # OLD: movable_positions in world frame
                        # all_movable_pos.append(mov_xy.astype(np.float32).reshape(-1, 2))
                        mov_xy_rf = self._to_robot_frame_xy(mov_xy, obs_robot_xy, obs_robot_theta)
                        all_movable_pos.append(mov_xy_rf.astype(np.float32).reshape(-1, 2))

        robot_arr = np.concatenate(all_robot, axis=0)
        target_arr = np.concatenate(all_target, axis=0) if all_target else np.zeros((1, 2), np.float32)
        goal_pose_arr = np.stack(all_goal_pose, axis=0) if all_goal_pose else np.zeros((1, 2), np.float32)
        movable_pos_arr = np.concatenate(all_movable_pos, axis=0) if all_movable_pos else np.zeros((1, 2), np.float32)

        normalizer = LinearNormalizer()
        normalizer.fit(data={
            'robot_traj': robot_arr,
            'target_traj': target_arr,
            'goal_pose': goal_pose_arr,
            'movable_positions': movable_pos_arr,
        }, last_n_dims=1, mode=mode, **kwargs)
        if not self.no_image_obs:
            normalizer['image'] = get_image_range_normalizer()
        # action shares stats with robot_traj -> alias rather than re-fit
        normalizer.params_dict['action'] = normalizer.params_dict['robot_traj']
        return normalizer

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample: dict) -> dict:
        obs_step = self.n_obs - 1

        all_poses = sample['all_poses'].astype(np.float32)  # (T, N_objs, 3)
        box_placed = sample['box_placed']  # (T, max_boxes)
        target_idx_arr = sample['target_box_idx']  # (T,)
        next_push_goal = sample['next_push_goal'].astype(np.float32)  # (T, 2)
        skill_labels = sample['skill_label']  # (T,)
        static_map_raw = sample['static_map'].astype(np.float32)  # (T, H, W)
        movable_map_raw = sample['movable_map'].astype(np.float32)  # (T, H, W)

        if not self.no_image_obs:
            rgb = sample['rgb'].astype(np.float32)  # (T, H, W, C)
            # RGB: (T, C, H, W), normalised to [0, 1]
            image = rearrange(rgb / 255.0, "t h w c -> t c h w")

        # Robot pose at obs_step -> origin/heading of the local frame for trajectories below
        obs_robot_xy = all_poses[obs_step, 0, :2].copy()
        obs_robot_theta = float(all_poses[obs_step, 0, 2])

        # Robot traj: (T, 4) [x, y, sin(theta), cos(theta)] in obs-step robot frame
        robot_xy_world = all_poses[:, 0, :2]
        robot_angle_world = all_poses[:, 0, 2]
        robot_xy_rf = self._to_robot_frame_xy(robot_xy_world, obs_robot_xy, obs_robot_theta)
        robot_angle_rf = robot_angle_world + (np.pi / 2.0 - obs_robot_theta)
        robot_4d = np.stack([robot_xy_rf[:, 0], robot_xy_rf[:, 1],
                             np.sin(robot_angle_rf), np.cos(robot_angle_rf)], axis=-1).astype(np.float32)

        skill_tokens = self._skill_labels_to_tokens(skill_labels)
        skill_token = np.array(skill_tokens[obs_step], dtype=np.int64)

        # Target xy history over obs window: (n_obs, 2), in obs-step robot frame
        target_idx = int(target_idx_arr[obs_step])
        if target_idx >= 0:
            target_col = target_idx + 1
            target_hist = self._to_robot_frame_xy(
                all_poses[:obs_step + 1, target_col, :2], obs_robot_xy, obs_robot_theta
            ).astype(np.float32)
            target_xy_w = all_poses[obs_step, target_col, :2].astype(np.float32)
            target_angle_w = float(all_poses[obs_step, target_col, 2])
        else:
            target_hist = np.zeros((self.n_obs, 2), dtype=np.float32)
            target_xy_w = obs_robot_xy.astype(np.float32)
            target_angle_w = 0.0

        # goal_pose uses next_push_goal so ch1 (target) and ch2 (goal_slot) of the
        # segmented map don't degenerate to the same pixel during NavigateTo
        goal_xy_w = next_push_goal[obs_step].copy()
        if np.any(np.isnan(goal_xy_w)):
            goal_xy = np.zeros(2, dtype=np.float32)
        else:
            goal_xy = self._to_robot_frame_xy(
                goal_xy_w[np.newaxis, :], obs_robot_xy, obs_robot_theta
            )[0].astype(np.float32)

        # static_map: (2, H, W) = [occ, normalized EDT]
        # ! carve before the EDT so both channels agree the goal slot is reachable
        occ = static_map_raw[obs_step].astype(np.float32)
        if self.goal_exclusion_radius > 0 and self.occ_ppm is not None:
            occ = carve_goal_disk(
                occ, goal_xy_w, obs_robot_xy, obs_robot_theta,
                self.occ_size, self.occ_ppm, self.goal_exclusion_radius,
            )
        if self.robot_radius_px is not None:
            free = (occ == 0)
            edt = distance_transform_edt(free).astype(np.float32)
            clip_dist = 3.0 * self.robot_radius_px
            edt = np.clip(edt / clip_dist, 0.0, 1.0)
            static_map = np.stack([occ, edt], axis=0)
        else:
            static_map = occ[np.newaxis]

        # movable_map: (3, H, W) segmented if geometry given; legacy (1, H, W) otherwise
        if self._has_segmented_map_geom():
            obs_robot_xy = all_poses[obs_step, 0, :2]
            obs_robot_theta = float(all_poses[obs_step, 0, 2])
            goal_for_map = next_push_goal[obs_step].copy()
            if np.any(np.isnan(goal_for_map)):
                goal_for_map = (target_xy_w.copy() if target_idx >= 0 else obs_robot_xy.copy())
            movable_map = self._build_segmented_movable_map(
                robot_xy=obs_robot_xy,
                robot_angle=obs_robot_theta,
                target_xy=target_xy_w,
                target_angle=target_angle_w,
                goal_xy=goal_for_map,
                skill_token=int(skill_tokens[obs_step]),
            ).astype(np.float32)
        else:
            movable_map = movable_map_raw[obs_step][np.newaxis]

        # K nearest unplaced non-target boxes over obs window: (K, n_obs, 2)
        # in obs-step robot frame
        K = self.k_nearest
        k_cols = self._get_k_nearest_unplaced(all_poses, box_placed, target_idx, obs_step)
        mov_xy = np.zeros((K, self.n_obs, 2), dtype=np.float32)
        box_mask = (k_cols >= 0)
        for ki in range(K):
            col = k_cols[ki]
            if col >= 0:
                mov_xy[ki] = self._to_robot_frame_xy(
                    all_poses[:obs_step + 1, col, :2], obs_robot_xy, obs_robot_theta
                )

        obs = {
            'robot_traj': robot_4d,  # (T, 4)
            'target_traj': target_hist,  # (n_obs, 2)
            'goal_pose': goal_xy, # (2,)
            'static_map': static_map,  # (2, H, W) or (1, H, W)
            'movable_map': movable_map,  # (3, H, W) or (1, H, W)
            'movable_positions': mov_xy,  # (K, n_obs, 2)
            'box_mask': box_mask,  # (K,)
            'skill_token': skill_token,  # scalar int64
        }
        if not self.no_image_obs:
            obs['image'] = image  # (T, C, H, W)
        return {'obs': obs, 'action': robot_4d}

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        torch_data = dict_apply(data, torch.from_numpy)
        return torch_data
