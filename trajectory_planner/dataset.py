import math
import torch
import copy
import numpy as np
import pygame
from typing import Dict
from scipy.ndimage import distance_transform_edt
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

R = lambda theta: np.asarray([
    [np.cos(theta), -np.sin(theta)],
    [np.sin(theta), np.cos(theta)]
])


def _world_polygon_to_robot_pixels(verts_world, robot_xy, robot_angle, occ_size, occ_ppm):
    """
    World-frame (N_v, 2) polygon -> list of (col, row) pixels in robot-centric grid
    Same rotation (90 - heading)
    """
    half = occ_size / 2.0
    cos_a = math.cos(robot_angle)
    sin_a = math.sin(robot_angle)
    px = []

    for v in verts_world:
        dx = float(v[0]) - float(robot_xy[0])
        dy = float(v[1]) - float(robot_xy[1])
        # rot is 90 - heading so swap sin w/ cos and vice versa 
        img_right = dx * sin_a - dy * cos_a
        img_fwd = dx * cos_a + dy * sin_a
        col = int(round(half + img_right * occ_ppm))
        row = int(round(half - img_fwd * occ_ppm))
        px.append((col, row))
    return px

def _rasterize_world_polygons(polygons_world, robot_xy, robot_angle,
                              occ_size, occ_ppm, surf):
    """
    polygons_world: list of (N_v, 2) world-frame vertex arrays
    rotates into robot frame too 
    """
    surf.fill((0, 0, 0))

    for verts in polygons_world:
        px = _world_polygon_to_robot_pixels(verts, robot_xy, robot_angle, occ_size, occ_ppm)
        if len(px) >= 3:
            pygame.draw.polygon(surf, (255, 255, 255), px)
    arr = pygame.surfarray.array3d(surf)
    return (arr[:, :, 0].T > 0).astype(np.uint8)

def carve_goal_disk(occ, goal_world, robot_xy, robot_angle, occ_size, occ_ppm, radius_m):
    """
    Paint a free disk at the goal in a robot-centric occupancy grid.

    Placed boxes are baked into static_map and their c-space bleeds into the goal slot,
    so without this the model reads its own target as blocked. Same carve that
    build_sdf_robot_frame already does for the guidance SDF, so train and guidance agree

    args:
        - occ: (H, W) binary occupancy, 1 = obstacle
        - goal_world: (2,) goal xy in WORLD frame
        - robot_xy / robot_angle: obs-step robot pose anchoring the crop
        - radius_m: disk radius in meters. 0 or None -> no-op
    returns: (H, W) copy with the disk cleared
    """
    if not radius_m or radius_m <= 0 or np.any(np.isnan(goal_world)):
        return occ

    (col, row), = _world_polygon_to_robot_pixels(
        [goal_world], robot_xy, robot_angle, occ_size, occ_ppm)
    rad_px = max(1, int(round(radius_m * occ_ppm)))

    H, W = occ.shape
    yy, xx = np.ogrid[:H, :W]
    out = occ.copy()
    out[(xx - col) ** 2 + (yy - row) ** 2 <= rad_px ** 2] = 0
    return out


def _body_to_world_polygon(body_vertices, body_xy, body_theta):
    """
    Body-frame vertices (N_v, 2) -> world-frame via translation + rotation
    """
    body_vertices = np.asarray(body_vertices, dtype=np.float32)
    return body_vertices @ R(body_theta).T + np.asarray(body_xy, dtype=np.float32)

def _augment_grid(grid, prob=0.4, kernel_size=3, allow_erode=True):
    """
    Randomly dilate OR erode input with a kernel_size square kernel (w/ prob)

    Applied to box+goal channels independently and robot is skipped because the thin bumper would be erased
    allow_erode=False: only dilate. Used for the box channel on PushBoxToGoal where
    erosion would break the robot-box contact relationship that the model needs to learn
    """
    if np.random.random() >= prob:
        return grid

    from scipy.ndimage import binary_dilation, binary_erosion
    kernel = np.ones((kernel_size, kernel_size), dtype=bool)
    if not allow_erode or np.random.random() < 0.5:
        return binary_dilation(grid, structure=kernel).astype(np.uint8)
    return binary_erosion(grid, structure=kernel).astype(np.uint8)


class Dataset(torch.utils.data.Dataset):
    """
    ! IMP: must run preprocess_next_push_goal.py if using a newly collected dataset 
    
    Dataset for the causal 2-phase diffusion planner -> both sampling methods
    Reads from the collector's zarr
        - Frames: robot_traj, target_traj, and movable_positions are expressed in the 
        robot frame at obs_step (same rotation as the occupancy maps) 
        - target_pose and goal_pose are kept in the world frame

    Output:
        - robot_traj: (T, 4) robot trajectory [x, y, sin(theta), cos(theta)] in obs-step robot frame -> zero-padded after skill boundary
        - target_traj: (T, 2) target box trajectory [x, y] in obs-step robot frame -> zero-padded after skill boundary
        - goal_pose: (2,) WORLD-frame goal position [x, y] at obs_step
            - for a navigateTo: goal position for box and robot is just the box's current position
            - pushBoxToGoal: goal position for box and robot is the position of the goal slot
        - movable_positions: (K, n_obs, 2) [x, y] of K nearest unplaced non-target boxes
                             over obs window, in obs-step robot frame
            - K set fixed over the horizon at obs_step by distance to robot
        - target_pose: (2,) WORLD-frame target box [x, y] at obs_step
        - robot_pose: (3,) WORLD-frame robot pose [x, y, theta] at obs_step
            -> the anchor that defines the obs-step robot frame for the trajectories above;
               also lets the model rotate the world-frame goal_pose/target_pose into that frame.
        - static_map: (1, H, W) static obstacle occupancy map at obs_step
        - movable_map: movable object occupancy map at obs_step. (1, H, W) OR (3, H, W) in the segmented version 
        - skill_token: skill index at obs_step
        - valid_len: steps until first skill change (for loss masking)

    based on: https://github.com/real-stanford/diffusion_policy/tree/main/diffusion_policy/dataset
    """
    def __init__(self,
                 zarr_path,
                 robot_radius_px,
                 horizon=1,
                 n_obs=1,
                 k_nearest=3,
                 pad_before=0,
                 pad_after=0,
                 seed=42,
                 val_ratio=0.0,
                 max_train_episodes=None,
                 robot_body_polys=None,
                 box_half_extent=None,
                 goal_render_half=None,
                 occ_size=None,
                 local_map_width=None,
                 morph_aug_prob=0.4,
                 morph_aug_kernel=3,
                 pose_jitter_xy_std=0.0,
                 pose_jitter_angle_std=0.0,
                 goal_exclusion_radius=0.0):
        """
        These are needed for the new segmented map since built during dataset sampled:
            - robot_body_polys: list of (N_v, 2) body-frame vertex arrays
                                (body + wheels + bumper from the env config)
            - box_half_extent: float, m (e.g. 0.04 for an 8cm cube)
            - goal_render_half: float, m. Defaults to box_half_extent
            - occ_size: pixels per side of the occupancy map
            - local_map_width: meters covered by the map

        Data aug on box + goal channels:
            - morph_aug_prob: probability of applying dilate-or-erode per sample. Applied independently per channel
            - morph_aug_kernel: square kernel size in pixels (default 3 -> matches collector)

        Pose jitter on box + goal poses BEFORE rasterization (sim-to-real proxy
        for AprilTag detection noise). Applied independently per channel; robot
        pose is left untouched.
            - pose_jitter_xy_std: Gaussian std (meters) on (x, y) for box and goal
            - pose_jitter_angle_std: Gaussian std (radians) on box heading. Goal has no orientation so this doesn't apply to it
        """
        super().__init__()
        self.n_obs = n_obs
        self.k_nearest = k_nearest
        # NOTE: 'next_push_goal' is precomputed by preprocess_next_push_goal.py.
        # Run it once per zarr before training, otherwise this load will fail.
        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, keys=[
                'all_poses', 'box_placed', 'target_box_idx',
                'goal_box_position', 'skill_label',
                'static_map', 'movable_map',
                'next_push_goal',
            ])

        # geometry for on-the-fly segmented movable map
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
        self.goal_exclusion_radius = float(goal_exclusion_radius)
        self._occ_surf = None  # pygame surface
        self.morph_aug_prob = float(morph_aug_prob)
        self.morph_aug_kernel = int(morph_aug_kernel)
        self.pose_jitter_xy_std = float(pose_jitter_xy_std)
        self.pose_jitter_angle_std = float(pose_jitter_angle_std)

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

    def _has_segmented_map_geom(self):
        return (self.robot_body_polys is not None
                and self.box_half_extent is not None
                and self.goal_render_half is not None
                and self.occ_size is not None
                and self.occ_ppm is not None)

    def _get_occ_surf(self):
        """pygame surface for rasterization"""
        if self._occ_surf is None:
            self._occ_surf = pygame.Surface((self.occ_size, self.occ_size))
        return self._occ_surf

    def _build_segmented_movable_map(self, robot_xy, robot_angle,
                                     target_xy, target_angle, goal_xy,
                                     skill_token=None):
        """
        Builds a robot centric 3-channel segmented map. Same rotation convention

        channels:
            0: robot footprint
            1: target box footprint
            2: goal slot

        skill_token: when this is the PushBoxToGoal token, erosion is disabled on
        the box channel so we don't manufacture a robot-box gap on contact frames
        """
        surf = self._get_occ_surf()

        # Pose jitter (independent per channel, applied BEFORE rasterization)
        # Robot is intentionally untouched -> wheel encoders should be more accurate than April tags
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
            allow_erode_box = (skill_token != SKILL_TO_TOKEN["PushBoxToGoal"])
            ch_target = _augment_grid(ch_target, prob=self.morph_aug_prob,
                                      kernel_size=self.morph_aug_kernel,
                                      allow_erode=allow_erode_box)

        g = self.goal_render_half
        goal_body = np.array([[-g, -g], [g, -g], [g, g], [-g, g]], dtype=np.float32)
        goal_world = goal_body + goal_xy_j
        ch_goal = _rasterize_world_polygons([goal_world], robot_xy, robot_angle, self.occ_size, self.occ_ppm, surf)
        if self.morph_aug_prob > 0.0:
            ch_goal = _augment_grid(ch_goal, prob=self.morph_aug_prob, kernel_size=self.morph_aug_kernel)

        # # other unplaced boxes 
        # other_world = [_body_to_world_polygon(box_body, xy, th) for xy, th in other_box_poses]
        # ch_other = _rasterize_world_polygons(other_world, robot_xy, robot_angle, self.occ_size, self.occ_ppm, surf)

        return np.stack([ch_robot, ch_target, ch_goal], axis=0)

    def get_normalizer(self, mode='gaussian', **kwargs):
        """
        Fit normalizers on conditioning inputs (that need a normalizer).
        Subsamples up to 10,000 windows only so its faster.

        Frames match _sample_to_data: robot_traj, target_traj, movable_positions
        are in the obs-step robot frame; goal_pose and target_pose are in world frame.

        Returns a LinearNormalizer with keys:
            - robot_traj  (4,) — [x, y, sin(theta), cos(theta)] (robot frame)
            - target_traj  (2,) — [x, y] (robot frame)
            - goal_pose  (2,) — [x, y] (world frame)
            - movable_positions  (2,) — [x, y] (robot frame, fitted over all K boxes and obs steps)
            - target_pose  (2,) — [x, y] (world frame)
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
            next_push_goal = sample['next_push_goal'].astype(np.float32)  # (T, 2)
            skill_labels = sample['skill_label']  # (T,)

            skill_tokens = self._skill_labels_to_tokens(skill_labels)
            if skill_tokens[obs_step] == INVALID_TOKEN:
                continue
            future_tokens = skill_tokens[obs_step:]
            skill_change = np.where(future_tokens[0] != future_tokens)[0]
            valid_len = obs_step + int(skill_change[0]) if len(skill_change) > 0 else len(skill_tokens)
            if valid_len <= obs_step:
                continue

            # robot pose at obs_step -> defines the obs-step robot frame
            obs_robot_xy = all_poses[obs_step, 0, :2].copy()
            obs_robot_theta = float(all_poses[obs_step, 0, 2])

            # robot: 4D in obs-step robot frame
            robot_xy_rf = self._to_robot_frame_xy(all_poses[:valid_len, 0, :2], obs_robot_xy, obs_robot_theta)
            robot_angle_rf = all_poses[:valid_len, 0, 2] + (np.pi / 2.0 - obs_robot_theta)
            robot_4d = np.stack([robot_xy_rf[:, 0], robot_xy_rf[:, 1],
                                 np.sin(robot_angle_rf), np.cos(robot_angle_rf)], axis=-1).astype(np.float32)
            all_robot.append(robot_4d)

            # target_traj: 2D in obs-step robot frame 
            # target_pose stays in WORLD frame
            target_idx = int(target_idx_arr[obs_step])
            if target_idx >= 0:
                target_col = target_idx + 1
                target_traj_rf = self._to_robot_frame_xy(all_poses[:valid_len, target_col, :2], obs_robot_xy, obs_robot_theta)
                all_target.append(target_traj_rf.astype(np.float32))
                all_target_pose.append(all_poses[obs_step, target_col, :2].astype(np.float32))
            else:
                all_target.append(np.zeros((valid_len, 2), dtype=np.float32))
                all_target_pose.append(np.zeros(2, dtype=np.float32))

            # goal -> nan at end of episode when all boxes placed, skip
            # goal kept in WORLD frame. Use next_push_goal so NavigateTo stats reflect
            # the upcoming push goal (matches what _sample_to_data feeds the model).
            gp = next_push_goal[obs_step].copy()
            if np.any(np.isnan(gp)):
                continue
            all_goal_pose.append(gp)

            # K nearest unplaced non-target boxes (only non-padded entries for fitting stats)
            # is in obs-step robot frame
            k_cols = self._get_k_nearest_unplaced(all_poses, box_placed, target_idx, obs_step)
            for ki in range(self.k_nearest):
                col = k_cols[ki]
                if col >= 0:
                    mov_rf = self._to_robot_frame_xy(
                        all_poses[:obs_step + 1, col, :2], obs_robot_xy, obs_robot_theta)
                    all_movable_pos.append(mov_rf.reshape(-1, 2))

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
            # 'goal_pose': goal_pose_arr,
            'movable_positions': movable_pos_arr,
            # 'target_pose': target_pose_arr,
        }, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def _sample_to_data(self, sample: dict) -> dict:
        obs_step = self.n_obs - 1

        all_poses = sample['all_poses'].astype(np.float32)  # (T, N_objs, 3)
        box_placed = sample['box_placed']  # (T, max_boxes)
        target_idx_arr = sample['target_box_idx']  # (T,)
        goal_pos = sample['goal_box_position'].astype(np.float32)  # (T, 2)
        next_push_goal = sample['next_push_goal'].astype(np.float32)  # (T, 2) -> upcoming push goal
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

        # Robot pose at obs_step -> origin/heading of the local frame for trajectories below
        obs_robot_xy = all_poses[obs_step, 0, :2].copy()
        obs_robot_theta = float(all_poses[obs_step, 0, 2])

        # Robot trajectory: 4D (x, y, sin(theta), cos(theta)) in obs-step robot frame
        robot_xy_world = all_poses[:, 0, :2]
        robot_angle_world = all_poses[:, 0, 2]
        robot_xy_rf = self._to_robot_frame_xy(robot_xy_world, obs_robot_xy, obs_robot_theta)
        robot_angle_rf = robot_angle_world + (np.pi / 2.0 - obs_robot_theta)
        robot_traj = np.stack([robot_xy_rf[:, 0], robot_xy_rf[:, 1],
                               np.sin(robot_angle_rf), np.cos(robot_angle_rf)], axis=-1).astype(np.float32)
        robot_traj[valid_len:] = 0.0

        # Target box trajectory: 2D (x, y) in obs-step robot frame.
        # target_xy (target_pose) is kept in WORLD frame for adaLN/guidance use.
        target_idx = int(target_idx_arr[obs_step])
        T = all_poses.shape[0]
        if target_idx >= 0:
            target_col = target_idx + 1
            target_traj = self._to_robot_frame_xy(all_poses[:, target_col, :2], obs_robot_xy, obs_robot_theta).astype(np.float32)
            target_xy = all_poses[obs_step, target_col, :2].astype(np.float32).copy()  # world frame
        else:
            target_traj = np.zeros((T, 2), dtype=np.float32)
            target_xy = np.zeros(2, dtype=np.float32)
        target_traj[valid_len:] = 0.0

        # Goal pose stays in WORLD frame. For NavigateTo, this is the upcoming
        # PushBoxToGoal's goal slot (so geom_mlp's disp_vec encodes the push direction
        # = the side to approach from). For PushBoxToGoal, it's the current goal slot.
        # NaN at episode end (post-final-push frames) -> clamp valid_len.
        goal_xy = next_push_goal[obs_step].copy()
        if np.any(np.isnan(goal_xy)):
            goal_xy = np.full(2, 0.0, dtype=np.float32)
            valid_len = obs_step

        # K nearest unplaced non-target boxes (follows same K nearest boxes over window)
        # Expressed in obs-step robot frame
        K = self.k_nearest
        n_obs = self.n_obs
        k_cols = self._get_k_nearest_unplaced(all_poses, box_placed, target_idx, obs_step)
        mov_xy = np.zeros((K, n_obs, 2), dtype=np.float32)
        box_mask = (k_cols >= 0)
        for ki in range(K):
            col = k_cols[ki]
            if col >= 0:
                mov_xy[ki] = self._to_robot_frame_xy(all_poses[:obs_step + 1, col, :2], obs_robot_xy, obs_robot_theta)

        # Occupancy maps at obs_step
        # ! carve before the EDT so both channels agree the goal slot is reachable
        stat_occ = static_map_raw[obs_step]
        if self.goal_exclusion_radius > 0 and self.occ_ppm is not None:
            stat_occ = carve_goal_disk(
                stat_occ, goal_xy, obs_robot_xy, obs_robot_theta,
                self.occ_size, self.occ_ppm, self.goal_exclusion_radius,
            )
        occp_stat_map = stat_occ[np.newaxis]
        free = (occp_stat_map[0] == 0)
        edt = distance_transform_edt(free).astype(np.float32)  # (H, W) in pixel units
        clip_dist = 3.0 * self.robot_radius_px  # this is for saturation -> any opening greater than this doesn't affect planning 
        edt = np.clip(edt / clip_dist, 0.0, 1.0)
        static_map = np.concatenate([occp_stat_map.astype(np.float32), edt[np.newaxis]], axis=0)  # (2, H, W)

        if self._has_segmented_map_geom():
            # 3-channel robot centric segmented map rebuilt from raw poses.
            # Use next_push_goal so ch2 (goal_slot) consistently means "where the box
            # should end up", matching geom_mlp. Otherwise during NavigateTo the box
            # and goal channels would render at the same pixel and the box-to-goal
            # spatial relationship (the approach-side signal) would be degenerate.
            goal_for_map = next_push_goal[obs_step].copy()
            if np.any(np.isnan(goal_for_map)):
                # means at end of episode so just fill in the goal w/ either the target or the robot
                # doesn't get used for training anyway
                goal_for_map = (target_xy.copy() if target_idx >= 0 else obs_robot_xy.copy())

            if target_idx >= 0:
                target_col = target_idx + 1
                target_xy_w = all_poses[obs_step, target_col, :2]
                target_angle_w = float(all_poses[obs_step, target_col, 2])
            else:
                target_xy_w = obs_robot_xy
                target_angle_w = 0.0

            movable_map = self._build_segmented_movable_map(
                robot_xy=obs_robot_xy,
                robot_angle=obs_robot_theta,
                target_xy=target_xy_w,
                target_angle=target_angle_w,
                goal_xy=goal_for_map,
                skill_token=int(skill_tokens[obs_step]),
            ).astype(np.float32)
        else:
            # legacy fallback -> single-channel binary map from zarr
            movable_map = movable_map_raw[obs_step][np.newaxis]

        # WORLD-frame robot pose at obs_step -> anchor for the obs-step robot frame 
        # saved so can rotate world-frame goal_pose/target_pose into the same frame later on if needed
        robot_pose_obs = np.array([obs_robot_xy[0], obs_robot_xy[1], obs_robot_theta], dtype=np.float32)

        return {
            'robot_traj': robot_traj,
            'target_traj': target_traj,
            'goal_pose': goal_xy,
            'movable_positions': mov_xy,
            'box_mask': box_mask,
            'target_pose': target_xy,
            'robot_pose': robot_pose_obs,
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


def _compare_movable_maps(dataset, n_samples=5, sample_indices=None,
                          save_path="movable_map_comparison", seed=0,
                          sequential=False, start_idx=None):
    """
    Render n_samples rows of [old binary | robot | target | goal | RGB composite]
    from `dataset` and save as one figure. Sanity-checks that the new segmented
    map rasterizes the right things in the right pixels.

    Index selection:
        - sample_indices given       -> use those verbatim
        - sequential=True, start set -> [start, start+1, ..., start+n-1]
        - sequential=True, no start  -> random start (via seed), then n consecutive
        - default                    -> n random unique indices (via seed)
    """
    import matplotlib.pyplot as plt

    if not dataset._has_segmented_map_geom():
        raise RuntimeError(
            "_compare_movable_maps requires geometry args on the Dataset. "
            "Pass robot_body_polys, box_half_extent, occ_size, and local_map_width."
        )

    n_total = len(dataset.sampler)
    if sample_indices is None:
        if sequential:
            if n_samples > n_total:
                raise ValueError(f"n_samples ({n_samples}) > sampler size ({n_total})")
            if start_idx is None:
                rng = np.random.default_rng(seed)
                start_idx = int(rng.integers(0, n_total - n_samples + 1))
            start_idx = int(start_idx)
            if start_idx < 0 or start_idx + n_samples > n_total:
                raise ValueError(
                    f"start_idx={start_idx} with n_samples={n_samples} "
                    f"runs past sampler size={n_total}")
            sample_indices = list(range(start_idx, start_idx + n_samples))
            print(f"[compare_movable_maps] sequential start_idx={start_idx}")
        else:
            rng = np.random.default_rng(seed)
            sample_indices = rng.choice(n_total, size=n_samples, replace=False)
    sample_indices = list(sample_indices)
    n = len(sample_indices)

    obs_step = dataset.n_obs - 1
    fig, axes = plt.subplots(n, 5, figsize=(15, 3 * n))
    if n == 1:
        axes = axes[None, :]

    col_titles = ["old (binary)", "new ch0: robot", "new ch1: target",
                  "new ch2: goal", "RGB composite"]

    for row, idx in enumerate(sample_indices):
        sample = dataset.sampler.sample_sequence(int(idx))
        all_poses = sample['all_poses'].astype(np.float32)
        target_idx_arr = sample['target_box_idx']
        goal_pos = sample['goal_box_position'].astype(np.float32)
        next_push_goal = sample['next_push_goal'].astype(np.float32)
        movable_map_raw = sample['movable_map'].astype(np.float32)
        skill_name = str(sample['skill_label'][obs_step])

        obs_robot_xy = all_poses[obs_step, 0, :2].copy()
        obs_robot_theta = float(all_poses[obs_step, 0, 2])

        target_idx = int(target_idx_arr[obs_step])
        if target_idx >= 0:
            target_col = target_idx + 1
            target_xy_w = all_poses[obs_step, target_col, :2]
            target_angle_w = float(all_poses[obs_step, target_col, 2])
        else:
            target_xy_w = obs_robot_xy
            target_angle_w = 0.0

        goal_for_map = next_push_goal[obs_step].copy()
        if np.any(np.isnan(goal_for_map)):
            goal_for_map = (np.asarray(target_xy_w, dtype=np.float32).copy()
                            if target_idx >= 0 else obs_robot_xy.copy())

        old_map = movable_map_raw[obs_step]
        skill_token_obs = SKILL_TO_TOKEN.get(skill_name, INVALID_TOKEN)
        new_map = dataset._build_segmented_movable_map(
            robot_xy=obs_robot_xy,
            robot_angle=obs_robot_theta,
            target_xy=target_xy_w,
            target_angle=target_angle_w,
            goal_xy=goal_for_map,
            skill_token=skill_token_obs,
        )

        rgb = np.stack([new_map[0], new_map[1], new_map[2]], axis=-1).astype(np.float32)

        panels = [old_map, new_map[0], new_map[1], new_map[2], rgb]
        for col, panel in enumerate(panels):
            ax = axes[row, col]
            if panel.ndim == 2:
                ax.imshow(panel, cmap='gray', vmin=0, vmax=1, origin='upper')
            else:
                ax.imshow(panel, origin='upper')
            if row == 0:
                ax.set_title(col_titles[col], fontsize=9)
            if col == 0:
                ax.set_ylabel(f"idx={int(idx)}\n{skill_name}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("movable_map: old binary vs new 3-channel segmented", fontsize=11)
    fig.tight_layout()
    save_path = save_path + f"_{sample_seed}" + ".png"
    fig.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"[compare_movable_maps] saved {save_path} ({n} samples)")


if __name__ == "__main__":
    """
    Standalone runner for the movable-map comparison test.

    Loads geometry from the env yaml (robot vertices, box size, occ map dims),
    builds a Dataset against the given zarr, and saves a side-by-side figure.

    Example:
        python -m trajectory_planner.dataset \
            --zarr data/training_episodes/combined_mark_390_418_427.zarr \
            --config envs_training/training_offline_methods/config.yaml \
            --n-samples 5 \
            --sequential \
            --save-path movable_map_comparison.png
    """
    import argparse
    import os
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--zarr", type=str, required=True,
                        help="Path to the collector's zarr")
    parser.add_argument("--config", type=str,
                        default="envs_training/training_offline_methods/config.yaml",
                        help="Env config yaml (for robot/box/occ geometry)")
    parser.add_argument("--n-samples", type=int, default=5)
    parser.add_argument("--save-path", type=str, default="movable_map_comparison.png")
    parser.add_argument("--seed", type=int, default=0,
                        help="Dataset train/val split seed (kept stable for reproducibility)")
    parser.add_argument("--sample-seed", type=int, default=None,
                        help="Seed for picking which sampler indices to plot. "
                             "Default: fresh OS entropy each run -> different samples every time.")
    parser.add_argument("--sequential", action="store_true",
                        help="Plot n consecutive sampler indices instead of random ones.")
    parser.add_argument("--start-idx", type=int, default=None,
                        help="Starting sampler index when --sequential is set. "
                             "Default: random start (via --sample-seed).")
    parser.add_argument("--morph-aug-prob", type=float, default=0.4,
                        help="Per-channel probability of dilate/erode aug on box "
                             "and goal channels (matches collector default 0.4). "
                             "Set 0.0 to disable.")
    parser.add_argument("--morph-aug-kernel", type=int, default=3,
                        help="Square kernel size in pixels for morph aug (default 3).")
    parser.add_argument("--pose-jitter-xy-std", type=float, default=0.005,
                        help="Gaussian std (m) on box+goal xy before rasterization. "
                             "AprilTag-noise proxy; typical 0.005-0.02. Default 0 = off.")
    parser.add_argument("--pose-jitter-angle-std", type=float, default=0.05,
                        help="Gaussian std (rad) on box heading before rasterization. "
                             "Goal has no orientation. Typical 0.02-0.05. Default 0 = off.")
    parser.add_argument("--n-obs", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--k-nearest", type=int, default=5)
    parser.add_argument("--val-ratio", type=float, default=0.0)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    robot_body_polys = [cfg["robot"]["vertices"]]
    robot_body_polys.extend(cfg["robot"]["wheel_vertices"])
    robot_body_polys.append(cfg["robot"]["front_bumper_vertices"])

    box_half_extent = float(cfg["box"]["length"]) / 2.0
    occ_size = int(cfg["occ"]["local_map_pixel_width"])
    local_map_width = float(cfg["occ"]["local_map_width"])
    occ_ppm = occ_size / local_map_width
    robot_radius_px = max(1, int(round(float(cfg["robot"]["bumper_width"]) / 2.0 * occ_ppm)))

    print(f"[loaded config] box_half_extent={box_half_extent}, "
          f"occ_size={occ_size}, local_map_width={local_map_width}, "
          f"robot_radius_px={robot_radius_px}, "
          f"n_robot_polys={len(robot_body_polys)}")

    ds = Dataset(
        zarr_path=args.zarr,
        robot_radius_px=robot_radius_px,
        horizon=args.horizon,
        n_obs=args.n_obs,
        k_nearest=args.k_nearest,
        val_ratio=args.val_ratio,
        seed=args.seed,
        robot_body_polys=robot_body_polys,
        box_half_extent=box_half_extent,
        goal_render_half=box_half_extent,
        occ_size=occ_size,
        local_map_width=local_map_width,
        morph_aug_prob=args.morph_aug_prob,
        morph_aug_kernel=args.morph_aug_kernel,
        pose_jitter_xy_std=args.pose_jitter_xy_std,
        pose_jitter_angle_std=args.pose_jitter_angle_std,
    )

    sample_seed = (args.sample_seed if args.sample_seed is not None
                   else int.from_bytes(os.urandom(4), "big"))
    print(f"[sample_seed] {sample_seed}")

    nav_samples = []
    for i in range(500):
        d = ds[i]
        if d['skill_token'].item() == 0:  # NavigateTo
            goal = d['goal_pose'].numpy()
            target = d['target_pose'].numpy()
            dist = np.linalg.norm(goal - target)
            nav_samples.append(dist)
            if len(nav_samples) >= 30:
                break
    print(f"NavigateTo dist: mean={np.mean(nav_samples):.3f} min={np.min(nav_samples):.3f} max={np.max(nav_samples):.3f}")

    _compare_movable_maps(
        ds,
        n_samples=args.n_samples,
        save_path=args.save_path,
        seed=sample_seed,
        sequential=args.sequential,
        start_idx=args.start_idx,
    )
