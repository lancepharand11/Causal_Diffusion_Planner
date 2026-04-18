import numpy as np 
import json 

from pathlib import Path 
from typing import Tuple

import numpy as np
import zarr
from numcodecs import Blosc, VLenUTF8
import spfa

from skills.vocab import DEFAULT_SKILL_VOCAB

NAVIGATE_TO = DEFAULT_SKILL_VOCAB.index("NavigateTo")
PUSH_BOX_TO_GOAL = DEFAULT_SKILL_VOCAB.index("PushBoxToGoal")

CONTACT_CONSEC_THRESHOLD = 3



# ! OLD needs to be updated
"""
- need contact_consec_threshold for filtering 

"""




class DatasetPostProcess:
    """
    # ! update
    Segments and labels trajectories using skill specs. 
    NOTE: the actually labeling is deterministic and should be done AFTER collecting the dataset (in case something changes in skill defs)

    Post processing does:
    - skill_label: (N_total,) int
        - 0 = NavigateTo, 1 = PushBoxToGoal (index of the skill in DEFAULT_SKILL_VOCAB (see skills.vocab))
        - PushBoxToGoal label used if robot in contact with an object for 3 consecutive env steps

    - target_id: (N_total,) int
        - index into object_poses for the target object at this step

    - target_mask: (N_total, H, W)
        - binary, built from target_id + object_poses. Small circle on the target object

    - goal_mask: (N_total, H, W)
        - binary, built from skill_label + env_metadata goal regions
        - NOTE: this is the goal_mask that the diffusion model receives, it's not the full goal region but rather it highlights 
            the goal for the current skill 

    - k_relevant_ids: (N_total, K-1) list of str 
        - column 0 = robot, column 1 = target, rest are K-2 nearest objects
        - which objects are in the K set, for reconstructing the pose tensor
        - NOTE: if the target object is outside K-1 nearest objects, force it to be in the set. So K-2 slots are the nearest objects
            - The target object should always be column 1. Column 0 is the robot. And the rest are the K-2 nearest objects

    - pose: (N_total, 2, 2)
        - absolute world-frame xy positions: [robot_xy, target_xy]
        - column 0 = robot, column 1 = target (K fixed at 2; K-2 nearest movables are in movable_positions)
        - NOTE: anchor-relative transform (relative to robot at obs_step[0]) is applied
            at sequence sample time in AreaClearingDataset, NOT here
    """
    def __init__(self, zarr_path : str):
        self.zarr_path = Path(zarr_path)

        self._root = zarr.open_group(zarr_path, mode="r")
        data = self._root["data"]
        extra = self._root["extra"]

        # small arrays loaded into memory
        self.all_poses = data["all_poses"][:]  # (N, N_objs, 3)
        self.in_contact = data["in_contact_with"][:]  # (N,) str
        self.episode_ends = extra["episode_ends"][:]  # (E,)
        self.env_metadata = [json.loads(s) for s in extra["env_metadata"][:]]

        # large maps kept as lazy zarr arrays (read per-step on demand)
        self.static_map = data["static_map"]   # (N, H, W) — lazy
        self.movable_map = data["movable_map"]  # (N, H, W) — lazy

        self.N = self.all_poses.shape[0]
        self.N_objs = self.all_poses.shape[1]  # robot + boxes
        self.H = self.static_map.shape[1]
        self.W = self.static_map.shape[2]

        # pull resolution from first episode metadata
        # ! assuming same across all envs 
        self.resolution = self.env_metadata[0]["resolution"]  # ppm
        self.world_origin_x = self.env_metadata[0]["world_origin_x"]
        self.world_origin_y = self.env_metadata[0]["world_origin_y"]


    def _world_to_pixel(self, x : float, y : float) -> tuple[int, int]:
        """
        converts (x, y) in meters to (col, row) in pixel array
        """
        col = int(round((x - self.world_origin_x) * self.resolution))
        row = self.H - 1 - int(round((y - self.world_origin_y) * self.resolution))  # flip y since pymunk has y as up
        return (col, row)
    

    def _get_episode_bounds(self, step_i):
        """
        returns (ep_idx, ep_start, ep_end) for a given step index
        """
        ep_idx = np.searchsorted(self.episode_ends, step_i, side='left')
        ep_start = 0 if ep_idx == 0 else int(self.episode_ends[ep_idx - 1]) + 1  # +1 since inclusive for eps ends 
        ep_end = int(self.episode_ends[ep_idx])  # REM: inclusive 
        return ep_idx, ep_start, ep_end


    def _find_next_contact(self, step_i, ep_end):
        """
        Scan forward from step_i within episode to find next contact (return None, None if no contact for rest of ep)

        returns: (box name, step_idx) where step_idx is global in the dataset
        """
        for j in range(step_i, ep_end + 1):
            if self.in_contact[j] != "":
                return (self.in_contact[j], j)
        
        return (None, None)
    

    def _box_id_to_col(self, box_id : str):
        """
        ! IMP: this is for converting in the UNSORTED pose tensor
        col 0 is robot, and box_i is at i + 1 col (ex: "box_0" is at col 1)
        """
        idx = int(box_id.split("_")[1])
        return idx + 1


    def _snap_to_free(self, row, col, free_space):
        """
        Snap (row, col) to the nearest free-space cell if it lands on an obstacle 
            -> used for building heatmap in case row col land on obstacle
        """
        if free_space[row, col]:
            return row, col
        
        free_ys, free_xs = np.where(free_space)
        if len(free_ys) == 0:
            return row, col
        dists = (free_xs - col)**2 + (free_ys - row)**2
        nearest = np.argmin(dists)
        return int(free_ys[nearest]), int(free_xs[nearest])


    def _build_distance_heatmap(self, world_xy, robot_pos, static_map_crop, crop_size):
        """
        Obstacle-aware distance heatmap using SPFA shortest-path distances.
        Normalized to peak (1.0) at the target location and linearly decay to 0.0 at the farthest reachable cell.
        """
        half = crop_size // 2
        dx = world_xy[0] - robot_pos[0]
        dy = world_xy[1] - robot_pos[1]

        col = half + int(round(dx * self.resolution))
        row = half - int(round(dy * self.resolution))
        col = int(np.clip(col, 0, crop_size - 1))
        row = int(np.clip(row, 0, crop_size - 1))

        free_space = (static_map_crop == 0)
        row, col = self._snap_to_free(row, col, free_space)

        # NOTE: dists are from the target location, see normalize belwo
        dists, _ = spfa.spfa(free_space, (row, col))
        dists = dists.astype(np.float32)

        # clamp 
        max_dist = crop_size * np.sqrt(2)
        dists = np.clip(dists, 0, max_dist)

        # invert map and normalize -> linear decay from 1.0 (target) to 0.0 (farthest reachable)
        d_max = dists.max()
        if d_max > 0:
            heatmap = 1.0 - (dists / d_max)
        else:
            heatmap = np.ones(dists.shape, dtype=np.float32)

        return heatmap


    def _crop_around_robot(self, occ_map, robot_pos, crop_size, resolution):
        """
        ! IMP: need to use global robot_pos, NOT a frame relative one
        Used to crop the global occup maps into maps centered around the robot.
        Uses _world_to_pixel for the robot center to stay consistent with world_origin convention.
        """
        cx, cy = self._world_to_pixel(robot_pos[0], robot_pos[1])  # (col, row)
        H, W = occ_map.shape
        cx = max(0, min(cx, W - 1))
        cy = max(0, min(cy, H - 1))
        half = crop_size // 2

        # pad so the crop never goes out of bounds
        padded = np.pad(occ_map, half, mode='constant', constant_values=0)
        cx += half
        cy += half

        cropped = padded[cy - half:cy + half, cx - half:cx + half]
        return cropped
    

    def _raycast_obstacles(self, robot_pos, static_map_global, N_rays: int, max_range_m: float):
        """
        Cast N_rays evenly-spaced rays from robot center on the global static map.
        Returns (N_rays, 2) in robot-relative meters: (dx, dy) to first obstacle hit.
        Falls back to max_range_m in that direction if no hit within range.
        """
        robot_col, robot_row = self._world_to_pixel(robot_pos[0], robot_pos[1])
        max_range_px = int(max_range_m * self.resolution)
        H, W = static_map_global.shape

        rays = np.zeros((N_rays, 2), dtype=np.float32)
        angles = np.linspace(0, 2 * np.pi, N_rays, endpoint=False)

        for i, angle in enumerate(angles):
            cos_a = np.cos(angle)
            sin_a = np.sin(angle)
            hit = False

            for r in range(1, max_range_px + 1):
                col = int(round(robot_col + cos_a * r))
                row = int(round(robot_row - sin_a * r))  # image row decreases as world y increases

                if 0 <= row < H and 0 <= col < W:
                    if static_map_global[row, col]:
                        # pixel -> world -> robot-relative
                        hit_x = col / self.resolution + self.world_origin_x
                        hit_y = (self.H - 1 - row) / self.resolution + self.world_origin_y
                        rays[i, 0] = hit_x - robot_pos[0]
                        rays[i, 1] = hit_y - robot_pos[1]
                        hit = True
                        break
                else:
                    # out of map bounds -> treat boundary as a hit 
                    # -> I dont think this happens 
                    c_prev = int(round(robot_col + cos_a * (r - 1)))
                    row_prev = int(round(robot_row - sin_a * (r - 1)))
                    hit_x = c_prev / self.resolution + self.world_origin_x
                    hit_y = (self.H - 1 - row_prev) / self.resolution + self.world_origin_y
                    rays[i, 0] = hit_x - robot_pos[0]
                    rays[i, 1] = hit_y - robot_pos[1]
                    hit = True
                    break

            if not hit:
                rays[i, 0] = cos_a * max_range_m
                rays[i, 1] = sin_a * max_range_m

        return rays


    def _get_nearest_movable_positions(self, step_i: int, target_col: int, k_extra: int) -> np.ndarray:
        """
        Returns (k_extra, 4) world poses [x, y, sin(θ), cos(θ)] of the K-2 nearest movable objects
        (excludes the robot and the target). Pads with zeros if fewer than k_extra exist.
        """
        robot_pos = self.all_poses[step_i, 0, 0:2]
        other_cols = [col for col in range(1, self.N_objs) if col != target_col]

        result = np.zeros((k_extra, 4), dtype=np.float32)
        if len(other_cols) == 0 or k_extra == 0:
            return result

        other_poses = self.all_poses[step_i, other_cols, 0:2]  # (M, 2)
        dists = np.linalg.norm(other_poses - robot_pos, axis=1)
        sorted_idx = np.argsort(dists)

        for j, idx in enumerate(sorted_idx[:k_extra]):
            col = other_cols[idx]
            pos = self.all_poses[step_i, col, 0:2]
            theta = float(self.all_poses[step_i, col, 2])
            result[j] = [pos[0], pos[1], np.sin(theta), np.cos(theta)]

        return result


    def _find_push_end_position(self, step_i, ep_end, target_ids, target_col,
                                skill_labels, _offset=0):
        """
        Find the box's final pose [x, y, sin(θ), cos(θ)] at the end of the current
        PushBoxToGoal segment.
        _offset: if target_ids/skill_labels are episode-local arrays, pass ep_start
                 so that indexing into them uses (step_i - _offset).
        """
        j = step_i
        while (j + 1 <= ep_end
               and skill_labels[j + 1 - _offset] == PUSH_BOX_TO_GOAL
               and int(target_ids[j + 1 - _offset]) == target_col):
            j += 1
        pos = self.all_poses[j, target_col, 0:2].astype(np.float32)
        theta = float(self.all_poses[j, target_col, 2])
        return np.array([pos[0], pos[1], np.sin(theta), np.cos(theta)],
                        dtype=np.float32)

    # def _find_next_push_goal(self, step_i, ep_end, target_ids, target_col,
    #                          skill_labels, _offset=0):
    #     """
    #     For NavigateTo steps: scan forward to find the next PushBoxToGoal segment
    #     for the same target box. Returns its end pose (4,) or None if no push follows.
    #     """
    #     for j in range(step_i + 1 - _offset, ep_end - _offset + 1):
    #         if (skill_labels[j] == PUSH_BOX_TO_GOAL
    #                 and int(target_ids[j]) == target_col):
    #             return self._find_push_end_position(
    #                 j + _offset, ep_end, target_ids, target_col,
    #                 skill_labels, _offset=_offset)
    #     return None


    def post_process_and_save(self, out_path: str, crop_size: int,
                              N_rays: int = 32, k_items: int = 5,
                              ray_max_range_m: float = 5.0):
        """
        Episode-by-episode post-processing that writes directly to zarr on disk.
        Avoids allocating (N, H, W) arrays in memory — only one episode's data lives in RAM at a time.

        Two passes per episode:
            Pass 1: skill labels + target IDs (small arrays, need full episode before pass 2)
            Pass 2: geometry (maps, heatmaps, rays, poses) written to zarr immediately
        """
        k_extra = max(0, k_items - 2)
        compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)

        # create output zarr with empty pre-sized datasets
        store = zarr.DirectoryStore(out_path)
        root = zarr.open_group(store=store, mode="w")
        data_grp = root.require_group("data")
        meta_grp = root.require_group("meta")

        data_grp.create_dataset("pose", shape=(self.N, 2, 4), dtype="float32",
                                compressor=compressor, chunks=(64, 2, 4), fill_value=0)
        data_grp.create_dataset("goal_pose", shape=(self.N, 4), dtype="float32",
                                compressor=compressor, chunks=(64, 4), fill_value=0)
        data_grp.create_dataset("movable_positions", shape=(self.N, k_extra, 4), dtype="float32",
                                compressor=compressor, chunks=(64, k_extra, 4), fill_value=0)
        data_grp.create_dataset("ray_obs", shape=(self.N, N_rays, 2), dtype="float32",
                                compressor=compressor, chunks=(64, N_rays, 2), fill_value=0)
        data_grp.create_dataset("robot_theta", shape=(self.N,), dtype="float32",
                                compressor=compressor, chunks=(64,), fill_value=0)
        data_grp.create_dataset("occupancy_maps", shape=(self.N, 4, crop_size, crop_size),
                                dtype="float32", compressor=compressor,
                                chunks=(64, 4, crop_size, crop_size), fill_value=0)
        data_grp.create_dataset("skill_token", shape=(self.N,), dtype="int8",
                                compressor=compressor, chunks=(64,), fill_value=-1)
        data_grp.create_dataset("target_id", shape=(self.N,), dtype="int16",
                                compressor=compressor, chunks=(64,), fill_value=-1)

        num_episodes = len(self.episode_ends)

        for ep_idx in range(num_episodes):
            ep_start = 0 if ep_idx == 0 else int(self.episode_ends[ep_idx - 1]) + 1
            ep_end = int(self.episode_ends[ep_idx])  # inclusive
            ep_len = ep_end - ep_start + 1
            meta = self.env_metadata[ep_idx]

            self.resolution = meta["resolution"]
            self.world_origin_x = meta.get("world_origin_x", self.world_origin_x)
            self.world_origin_y = meta.get("world_origin_y", self.world_origin_y)

            # load this episode's maps into memory (only ~ep_len frames)
            ep_static = self.static_map[ep_start:ep_end + 1]   # (ep_len, H, W)
            ep_movable = self.movable_map[ep_start:ep_end + 1]  # (ep_len, H, W)

            # --- Pass 1: skill labels + target IDs (small arrays) ---
            skill_labels = np.full(ep_len, -1, dtype=np.int8)
            target_ids = np.full(ep_len, -1, dtype=np.int16)

            for local_i in range(ep_len):
                step_i = ep_start + local_i
                window_start = max(step_i - CONTACT_CONSEC_THRESHOLD + 1, ep_start)
                window = self.in_contact[window_start : step_i + 1]

                if (len(window) == CONTACT_CONSEC_THRESHOLD
                        and np.all(window == window[-1])
                        and window[-1] != "" and step_i <= ep_end):
                    contact_box_id = str(self.in_contact[step_i])
                    target_col = self._box_id_to_col(contact_box_id)
                    for j in range(CONTACT_CONSEC_THRESHOLD):
                        li = local_i - j
                        if li < 0:
                            break
                        skill_labels[li] = PUSH_BOX_TO_GOAL
                        target_ids[li] = target_col
                else:
                    if skill_labels[local_i] == -1:
                        skill_labels[local_i] = NAVIGATE_TO
                        next_box_id, _ = self._find_next_contact(step_i, ep_end)
                        if next_box_id is not None:
                            target_ids[local_i] = self._box_id_to_col(next_box_id)

            # --- Precompute per-interaction-group goal poses ---
            # Group = consecutive steps with same target_col.
            # Goal = push end pose within that group (same for NavigateTo + PushBoxToGoal).
            # If group has no push (NavigateTo-only), fall back to target box position.
            ep_goal_pose = np.zeros((ep_len, 4), dtype=np.float32)
            li = 0
            while li < ep_len:
                tc = int(target_ids[li])
                if tc == -1:
                    li += 1
                    continue

                # find extent of this interaction group (same target).
                # Split when skill goes PushBoxToGoal -> NavigateTo (re-approach = new interaction).
                grp_start = li
                while (li + 1 < ep_len
                       and int(target_ids[li + 1]) == tc
                       and not (skill_labels[li] == PUSH_BOX_TO_GOAL
                                and skill_labels[li + 1] == NAVIGATE_TO)):
                    li += 1
                grp_end = li  # inclusive

                # find push end within the group
                goal = None
                for j in range(grp_start, grp_end + 1):
                    if skill_labels[j] == PUSH_BOX_TO_GOAL:
                        goal = self._find_push_end_position(
                            ep_start + j, ep_end, target_ids, tc,
                            skill_labels, _offset=ep_start)
                        break

                if goal is None:
                    # no push in this group — use target box position at group start
                    pos = self.all_poses[ep_start + grp_start, tc, 0:2]
                    theta = float(self.all_poses[ep_start + grp_start, tc, 2])
                    goal = np.array([pos[0], pos[1], np.sin(theta), np.cos(theta)],
                                    dtype=np.float32)

                ep_goal_pose[grp_start:grp_end + 1] = goal
                li += 1

            # --- Pass 2: geometry, write to zarr per-step ---
            ep_pose = np.zeros((ep_len, 2, 4), dtype=np.float32)
            ep_movable_pos = np.zeros((ep_len, k_extra, 4), dtype=np.float32)
            ep_ray_obs = np.zeros((ep_len, N_rays, 2), dtype=np.float32)
            ep_robot_theta = np.zeros(ep_len, dtype=np.float32)
            ep_occ_maps = np.zeros((ep_len, 4, crop_size, crop_size), dtype=np.float32)

            for local_i in range(ep_len):
                step_i = ep_start + local_i
                robot_pos = self.all_poses[step_i, 0, 0:2]
                target_col = int(target_ids[local_i])

                ep_ray_obs[local_i] = self._raycast_obstacles(
                    robot_pos, ep_static[local_i], N_rays, ray_max_range_m
                )
                robot_theta = float(self.all_poses[step_i, 0, 2])
                ep_robot_theta[local_i] = robot_theta

                ep_pose[local_i, 0] = [robot_pos[0], robot_pos[1],
                                       np.sin(robot_theta), np.cos(robot_theta)]
                if target_col != -1:
                    tgt_pos = self.all_poses[step_i, target_col, 0:2]
                    tgt_theta = float(self.all_poses[step_i, target_col, 2])
                    ep_pose[local_i, 1] = [tgt_pos[0], tgt_pos[1],
                                           np.sin(tgt_theta), np.cos(tgt_theta)]

                if k_extra > 0 and target_col != -1:
                    ep_movable_pos[local_i] = self._get_nearest_movable_positions(
                        step_i, target_col, k_extra
                    )

                static_crop = self._crop_around_robot(
                    ep_static[local_i], robot_pos, crop_size, self.resolution
                )
                movable_crop = self._crop_around_robot(
                    ep_movable[local_i], robot_pos, crop_size, self.resolution
                )
                ep_occ_maps[local_i, 0] = static_crop.astype(np.float32)
                ep_occ_maps[local_i, 1] = movable_crop.astype(np.float32)

                # target heatmap (skill-independent)
                if target_col != -1:
                    ep_occ_maps[local_i, 2] = self._build_distance_heatmap(
                        self.all_poses[step_i, target_col, 0:2],
                        robot_pos, static_crop, crop_size,
                    )

                # goal heatmap — from precomputed goal pose
                if target_col != -1:
                    ep_occ_maps[local_i, 3] = self._build_distance_heatmap(
                        ep_goal_pose[local_i, :2], robot_pos, static_crop, crop_size,
                    )

            # write episode slice to zarr
            s = slice(ep_start, ep_end + 1)
            data_grp["pose"][s] = ep_pose
            data_grp["goal_pose"][s] = ep_goal_pose
            data_grp["movable_positions"][s] = ep_movable_pos
            data_grp["ray_obs"][s] = ep_ray_obs
            data_grp["robot_theta"][s] = ep_robot_theta
            data_grp["occupancy_maps"][s] = ep_occ_maps
            data_grp["skill_token"][s] = skill_labels
            data_grp["target_id"][s] = target_ids

            if (ep_idx + 1) % 100 == 0 or ep_idx == num_episodes - 1:
                print(f"  processed episode {ep_idx + 1}/{num_episodes}")

        # --- metadata ---
        exclusive_ends = (self.episode_ends + 1).astype(np.int64)
        meta_grp.create_dataset("episode_ends", data=exclusive_ends, compressor=compressor)

        env_cfgs = np.array(
            [m.get("env_cfg", "unknown") for m in self.env_metadata], dtype=object
        )
        meta_grp.create_dataset("env_cfg", data=env_cfgs,
                                dtype=object, object_codec=VLenUTF8(),
                                compressor=compressor)

        print(f"Saved post-processed dataset to {out_path}")


def main(zarr_in: str, zarr_out: str, crop_size: int,
         N_rays: int = 32, k_items: int = 5, ray_max_range_m: float = 5.0):
    processor = DatasetPostProcess(zarr_path=zarr_in)
    processor.post_process_and_save(
        out_path=zarr_out, crop_size=crop_size,
        N_rays=N_rays, k_items=k_items, ray_max_range_m=ray_max_range_m,
    )


if __name__ == "__main__":
    main(
        zarr_in="data_diffusion_sam/area_clearing/replay.zarr",
        zarr_out="data_diffusion_sam/area_clearing/processed.zarr",
        crop_size=128,
    )
