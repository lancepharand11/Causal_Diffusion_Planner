"""
Teleop data collector for training offline methods (Causal Diffusion Planner, CompDiffuser, DiffusionPolicy).
Stores robot-centric local occupancy maps (centered on robot, rotated to robot heading).

Controls:
    Arrow keys  : forward / backward / turn left / turn right
    Q / E       : fine turn left / right
    N           : discard current episode, start new one
    ESC / close : save zarr and quit
    Ctrl + C in terminal doesn't save anything

zarr structure:
    data/
        all_poses          : (N, N_objs, 3) float32 — col 0 = robot, col i+1 = box_i. [x, y, angle]
        box_placed         : (N, max_boxes) bool — True if box_i is placed at this timestep
        in_contact_with    : (N,) VLenUTF8 — box ID the robot is touching, or ""
        skill_label        : (N,) VLenUTF8 — "NavigateTo", "PushBoxToGoal", or "Done"
        target_box_idx     : (N,) int8 — index of current target box (-1 if all placed)
        goal_box_position  : (N, 2) float32 — goal position for current target box
        goal_robot_position: (N, 2) float32 — goal position for robot
        static_map         : (N, occ_px, occ_px) uint8 — robot-centric: walls + placed boxes (dialated by some amount)
        movable_map        : (N, occ_px, occ_px) uint8 — robot-centric: unplaced boxes + robot
        rgb                : (N, crop_px, crop_px, 3) uint8 — robot-centric crop, rotated to robot heading (same as occ maps)
        rgb_unrotated      : (N, crop_px, crop_px, 3) uint8 — robot-centric crop, axis-aligned (no rotation)
    meta/
        episode_ends   : (E,) int64 — exclusive end index per saved episode
        env_metadata   : (E,) VLenUTF8 — JSON string per episode

! IMP: RGB includes green goal slots (since present at test time) but NO target highlight (no red box), NO goal labels, and NO HUD
"""

import argparse
import json
import math
import os
from datetime import datetime

import numpy as np
import pygame
import pymunk
import yaml
import zarr
from numcodecs import Blosc, VLenUTF8

from envs_training.training_offline_methods.env import BoxPushTrainingEnv, COL_WALL

R = lambda theta: np.array(
    [[np.cos(theta), -np.sin(theta)], 
     [np.sin(theta), np.cos(theta)]]
)


class TeleopCollector:
    """
    Pygame teleop loop that records training episodes to zarr.
    """

    def __init__(self, cfg_path=None, save_path=None, assignment_strategy="greedy"):
        self.env = BoxPushTrainingEnv(cfg_path, assignment_strategy=assignment_strategy)
        cfg = self.env.cfg

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.save_path = save_path or os.path.join(cfg["data"]["save_dir"], f"replay_{timestamp}.zarr")

        # local occ map geometry (robot-centric)
        occ_cfg = cfg["occ"]
        self.local_map_width = occ_cfg["local_map_width"]  # m
        self.occ_size = occ_cfg["local_map_pixel_width"]  # pixels (square)
        self.occ_ppm = self.occ_size / self.local_map_width  # pixels per meter (ppm)
        self.dilate_static = occ_cfg.get("dilate_static", False)

        # robot-centric RGB crop (same rotation as occ maps)
        self.rgb_local_width = occ_cfg["local_image_width"]  # meters
        self.rgb_crop_size = int(round(self.rgb_local_width * self.env.render_scale))

        # dilation kernel for c-space inflation of static obstacles
        if self.dilate_static:
            from scipy.ndimage import binary_dilation

            self._binary_dilation = binary_dilation
            # use bumper width since if two goals are less than bumper width next to each other, can't naviagte through
            robot_radius = cfg["robot"]["bumper_width"] / 2  
            kernel_px = max(1, int(round(robot_radius * self.occ_ppm)))
            y, x = np.ogrid[-kernel_px:kernel_px + 1, -kernel_px:kernel_px + 1]
            self._dilate_kernel = (x**2 + y**2 <= kernel_px**2)

        self._zarr_root = None
        self._write_cursor = 0
        self._ep_count = 0
        self._episode_ends = []
        self._env_metadata = []

        # episode buffer (one episode at a time in RAM)
        self._ep_buf = None

    # robot-centric occ map helpers
    def _world_to_local_px(self, wx, wy):
        """
        World coords (m) -> robot-centric pixel coords in the local occ grid.
        Robot is at center of grid, facing upward

        Uses rotation angle (pi/2 - heading) 
        """
        rx, ry = self.env._robot.position
        ra = self.env._robot.angle
        dx = wx - rx
        dy = wy - ry

        # rotate (pi/2 - heading) 
        img_right = dx * math.sin(ra) - dy * math.cos(ra)
        img_fwd = dx * math.cos(ra) + dy * math.sin(ra)
        half = self.occ_size / 2
        col = int(round(half + img_right * self.occ_ppm))
        row = int(round(half - img_fwd * self.occ_ppm))
        return (col, row)

    def _rasterize_local(self, shapes):
        """
        Rasterize pymunk Poly shapes into a robot-centric binary
        (occ_size, occ_size) uint8 grid.
        """
        sz = self.occ_size
        surf = pygame.Surface((sz, sz))
        surf.fill((0, 0, 0))

        for shape in shapes:
            if not isinstance(shape, pymunk.Poly):
                continue

            world_verts = [shape.body.local_to_world(v) for v in shape.get_vertices()]
            px = [self._world_to_local_px(v[0], v[1]) for v in world_verts]
            if len(px) >= 3:
                pygame.draw.polygon(surf, (255, 255, 255), px)

        arr = pygame.surfarray.array3d(surf)
        return (arr[:, :, 0].T > 0).astype(np.uint8)

    def _build_static_map(self):
        """
        Robot-centric binary occ: walls + static obstacle + placed boxes.
        Optionally dilated by robot radius for c-space.
        """
        shapes = []
        for s in self.env.space.shapes:
            if not isinstance(s, pymunk.Poly):
                continue
            if getattr(s, "collision_type", -1) == COL_WALL:
                shapes.append(s)

        for idx in self.env.placed_boxes:
            shapes.append(self.env.box_shapes[idx])

        grid = self._rasterize_local(shapes)

        if self.dilate_static:
            grid = self._binary_dilation(grid, structure=self._dilate_kernel).astype(np.uint8)

        return grid

    def _build_movable_map(self):
        """
        Robot-centric binary occ: unplaced boxes + robot.
        40% of maps get random morphological noise (dilate or erode with a 3x3 kernel)
        Applied only to box pixels (so the thin robot bumper isn't erased)
        """
        robot_shapes = [
            s for s in self.env.space.shapes
            if isinstance(s, pymunk.Poly) and s.body == self.env._robot
        ]
        box_shapes = [
            s for i, s in enumerate(self.env.box_shapes)
            if i not in self.env.placed_boxes
        ]

        box_grid = self._rasterize_local(box_shapes)

        if np.random.random() < 0.4:
            from scipy.ndimage import binary_dilation, binary_erosion

            kernel = np.ones((3, 3), dtype=bool)
            if np.random.random() < 0.5:
                box_grid = binary_dilation(box_grid, structure=kernel).astype(np.uint8)
            else:
                box_grid = binary_erosion(box_grid, structure=kernel).astype(np.uint8)

        robot_grid = self._rasterize_local(robot_shapes)
        return np.maximum(robot_grid, box_grid)

    def _render_clean_global(self):
        """Render a clean frame with green goal slots but no target highlight, goal labels, or HUD."""
        self.env.render(highlight_goal=False, show_goals=True, show_goal_labels=False,
                        show_hud=False, update_display=False)
        return self.env.get_rgb_array()  # (H_g, W_g, 3) uint8

    def _build_local_rgb(self, rgb_global):
        """
        Robot-centric RGB crop with same rotation as occupancy maps (robot facing up).
        Extracts a rotated crop centered on the robot at the global render resolution.
        """
        from scipy.ndimage import map_coordinates

        rx, ry = self.env._robot.position
        ra = self.env._robot.angle

        crop_px = self.rgb_crop_size
        half = crop_px / 2.0
        ppm = self.env.render_scale

        # output pixel grids
        out_r, out_c = np.mgrid[:crop_px, :crop_px].astype(np.float64)

        # output pixel -> local meters (robot centered, facing up)
        local_right = (out_c - half) / ppm
        local_fwd = (half - out_r) / ppm

        # local -> world offset (inverse of _world_to_local_px rotation)
        sin_a = math.sin(ra)
        cos_a = math.cos(ra)
        dx = local_right * sin_a + local_fwd * cos_a
        dy = -local_right * cos_a + local_fwd * sin_a

        # world -> global render pixel (centered renderer)
        pygame_w = self.env.renderer.pygame_w
        pygame_h = self.env.renderer.pygame_h
        g_col = (rx + dx) * ppm + pygame_w / 2.0
        g_row = pygame_h / 2.0 - (ry + dy) * ppm

        # bilinear sample per channel (cval=245 matches renderer background)
        coords = [g_row, g_col]
        rgb_local = np.zeros((crop_px, crop_px, 3), dtype=np.uint8)
        for ch in range(3):
            rgb_local[:, :, ch] = map_coordinates(
                rgb_global[:, :, ch], coords,
                order=1, mode='constant', cval=245,
            ).astype(np.uint8)

        return rgb_local

    def _build_local_rgb_unrotated(self, rgb_global):
        """
        Axis-aligned RGB crop centered on robot, no rotation.
        Same spatial extent as the rotated version.
        """
        rx, ry = self.env._robot.position
        ppm = self.env.render_scale
        pygame_w = self.env.renderer.pygame_w
        pygame_h = self.env.renderer.pygame_h

        # robot pixel in global render (centered renderer)
        cx = int(round(rx * ppm + pygame_w / 2.0))
        cy = int(round(pygame_h / 2.0 - ry * ppm))

        crop_px = self.rgb_crop_size
        half = crop_px // 2

        # pad so crop never goes out of bounds (245 is renderer background)
        padded = np.pad(rgb_global,
                        ((half, half), (half, half), (0, 0)),
                        mode='constant', constant_values=245)
        cx += half
        cy += half

        return padded[cy - half:cy - half + crop_px,
                      cx - half:cx - half + crop_px].copy()

    # data
    def _get_all_poses(self):
        """
        (max_objs, 3) float32: [x, y, angle]. Col 0 = robot, col i+1 = box_i.
        ! IMP: padded to fixed size (1 + max_goals) so zarr shape is consistent across episodes.
        Unused rows are NaN
        Use n_boxes from env_metadata to know which cols are valid
        """
        max_objs = 1 + self.env.max_goals  # robot + up to max_goals boxes
        poses = np.full((max_objs, 3), np.nan, dtype=np.float32)
        poses[0] = [self.env._robot.position.x, self.env._robot.position.y, self.env._robot.angle]

        for i, body in enumerate(self.env.box_bodies):
            poses[i + 1] = [body.position.x, body.position.y, body.angle]
        return poses

    def _get_robot_contact(self):
        """Return ID string of the box the robot is touching, or '' if none."""
        for i, body in enumerate(self.env.box_bodies):
            if self.env._in_contact_w_robot(body):
                return f"box_{i}"
        return ""

    def _get_box_placed(self):
        """(max_boxes,) bool -> True if box_i has been placed"""
        max_boxes = self.env.max_goals
        placed = np.zeros(max_boxes, dtype=bool)

        for idx in self.env.placed_boxes:
            if idx < max_boxes:
                placed[idx] = True
        return placed

    def _get_skill_and_goals(self):
        """
        Read current skill, target box, and goal positions from env state.
        Returns (skill_label, target_box_idx, goal_box_pos, goal_robot_pos).
        """
        box_idx = self.env.current_box_idx
        goal_idx = self.env.current_goal_idx
        skill = self.env.current_skill

        if box_idx is None:
            # all boxes placed or between assignments
            nan2 = np.full(2, np.nan, dtype=np.float32)
            return "Done", -1, nan2, nan2

        goal_slot_pos = np.array(
            self.env.goal_slots[goal_idx]["position"][:2], dtype=np.float32
        )
        box_pos = np.array([
            self.env.box_bodies[box_idx].position.x,
            self.env.box_bodies[box_idx].position.y,
        ], dtype=np.float32)

        if skill == "PushBoxToGoal":
            return skill, box_idx, goal_slot_pos, goal_slot_pos
        else:
            return "NavigateTo", box_idx, box_pos, box_pos

    def _init_episode_buffer(self):
        self._ep_buf = {
            "poses": [],
            "box_placed": [],
            "contacts": [],
            "skill_labels": [],
            "target_box_idx": [],
            "goal_box_positions": [],
            "goal_robot_positions": [],
            "static_maps": [],
            "movable_maps": [],
            "rgb": [],
            "rgb_unrotated": [],
        }

    def _record_step(self):
        """Capture all per-step data at the current sim state."""
        self._ep_buf["poses"].append(self._get_all_poses())
        self._ep_buf["box_placed"].append(self._get_box_placed())
        self._ep_buf["contacts"].append(self._get_robot_contact())

        skill, target_idx, goal_box, goal_robot = self._get_skill_and_goals()
        self._ep_buf["skill_labels"].append(skill)
        self._ep_buf["target_box_idx"].append(target_idx)
        self._ep_buf["goal_box_positions"].append(goal_box)
        self._ep_buf["goal_robot_positions"].append(goal_robot)

        self._ep_buf["static_maps"].append(self._build_static_map())
        self._ep_buf["movable_maps"].append(self._build_movable_map())

        # robot-centric RGB crops (no goal overlays, no HUD)
        rgb_global = self._render_clean_global()
        self._ep_buf["rgb"].append(self._build_local_rgb(rgb_global))
        self._ep_buf["rgb_unrotated"].append(self._build_local_rgb_unrotated(rgb_global))

    def _build_env_metadata(self):
        """JSON-serializable metadata for the current episode."""
        return {
            "env_cfg": "training_offline_methods",
            "occ_size": self.occ_size,
            "occ_ppm": self.occ_ppm,
            "local_map_width": self.local_map_width,
            "dilate_static": self.dilate_static,
            "arena_width": self.env.env_width,
            "arena_height": self.env.env_height,
            "wall_thickness": self.env.wall_thickness,
            "goal_tolerance": self.env.goal_tolerance,
            "has_static_obstacle": self.env.has_static_obstacle,
            "n_goals": len(self.env.goal_slots),
            "n_boxes": len(self.env.box_bodies),  # valid cols in all_poses are 0..n_boxes
            "max_objs": 1 + self.env.max_goals,   # total cols in padded all_poses array
            "goal_slots": [
                {"position": list(g["position"])}
                for g in self.env.goal_slots
            ],
        }

    # zarr
    def _init_zarr(self, first_ep):
        """Create zarr store from the first saved episode."""
        os.makedirs(os.path.dirname(os.path.abspath(self.save_path)), exist_ok=True)
        self._zarr_root = zarr.open_group(self.save_path, mode="w")
        data = self._zarr_root.require_group("data")
        comp = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)

        n_objs = first_ep["poses"][0].shape[0]
        rgb_h, rgb_w = first_ep["rgb"][0].shape[:2]

        max_boxes = self.env.max_goals

        data.create_dataset("all_poses", data=np.stack(first_ep["poses"]),
                            chunks=(64, n_objs, 3), compressor=comp)

        data.create_dataset("box_placed", data=np.stack(first_ep["box_placed"]),
                            chunks=(64, max_boxes), compressor=comp)

        data.create_dataset("in_contact_with",
                            data=np.array(first_ep["contacts"], dtype=object),
                            dtype=object, object_codec=VLenUTF8(), compressor=comp)

        data.create_dataset("skill_label",
                            data=np.array(first_ep["skill_labels"], dtype=object),
                            dtype=object, object_codec=VLenUTF8(), compressor=comp)

        data.create_dataset("target_box_idx",
                            data=np.array(first_ep["target_box_idx"], dtype=np.int8),
                            chunks=(64,), compressor=comp)

        data.create_dataset("goal_box_position",
                            data=np.stack(first_ep["goal_box_positions"]),
                            chunks=(64, 2), compressor=comp)

        data.create_dataset("goal_robot_position",
                            data=np.stack(first_ep["goal_robot_positions"]),
                            chunks=(64, 2), compressor=comp)

        data.create_dataset("static_map", data=np.stack(first_ep["static_maps"]),
                            chunks=(16, self.occ_size, self.occ_size), compressor=comp)

        data.create_dataset("movable_map", data=np.stack(first_ep["movable_maps"]),
                            chunks=(16, self.occ_size, self.occ_size), compressor=comp)

        data.create_dataset("rgb", data=np.stack(first_ep["rgb"]),
                            chunks=(4, rgb_h, rgb_w, 3), compressor=comp)

        data.create_dataset("rgb_unrotated", data=np.stack(first_ep["rgb_unrotated"]),
                            chunks=(4, rgb_h, rgb_w, 3), compressor=comp)

        self._write_cursor = len(first_ep["poses"])

    def _append_to_zarr(self, ep_data):
        """Resize datasets and write one episode's worth of data."""
        data = self._zarr_root["data"]
        ep_len = len(ep_data["poses"])
        old = self._write_cursor
        new_len = old + ep_len

        # resize numeric datasets
        for name in ["all_poses", "box_placed", "static_map", "movable_map",
                     "rgb", "rgb_unrotated", "target_box_idx",
                     "goal_box_position", "goal_robot_position"]:
            shape = list(data[name].shape)
            shape[0] = new_len
            data[name].resize(shape)

        data["in_contact_with"].resize(new_len)
        data["skill_label"].resize(new_len)

        # write slice
        s = slice(old, new_len)
        data["all_poses"][s] = np.stack(ep_data["poses"])
        data["box_placed"][s] = np.stack(ep_data["box_placed"])
        data["in_contact_with"][s] = np.array(ep_data["contacts"], dtype=object)
        data["skill_label"][s] = np.array(ep_data["skill_labels"], dtype=object)
        data["target_box_idx"][s] = np.array(ep_data["target_box_idx"], dtype=np.int8)
        data["goal_box_position"][s] = np.stack(ep_data["goal_box_positions"])
        data["goal_robot_position"][s] = np.stack(ep_data["goal_robot_positions"])
        data["static_map"][s] = np.stack(ep_data["static_maps"])
        data["movable_map"][s] = np.stack(ep_data["movable_maps"])
        data["rgb"][s] = np.stack(ep_data["rgb"])
        data["rgb_unrotated"][s] = np.stack(ep_data["rgb_unrotated"])

        self._write_cursor = new_len

    def _save_episode(self):
        """Flush current episode buffer to zarr."""
        if not self._ep_buf or len(self._ep_buf["poses"]) == 0:
            return

        if self._zarr_root is None:
            self._init_zarr(self._ep_buf)
        else:
            self._append_to_zarr(self._ep_buf)

        # exclusive end index (matches ReplayBuffer / SequenceSampler)
        self._episode_ends.append(self._write_cursor)
        self._env_metadata.append(json.dumps(self._build_env_metadata()))
        self._ep_count += 1

        print(f"\n  >>> Episode saved. Total: {self._ep_count} eps, {self._write_cursor} steps <<<")

    def _finalize_zarr(self):
        """Write episode_ends + env_metadata to extra/ group and close."""
        if self._zarr_root is None or self._ep_count == 0:
            print("\nNo episodes saved.")
            return

        extra = self._zarr_root.require_group("meta")
        comp = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)

        extra.create_dataset("episode_ends",
                             data=np.array(self._episode_ends, dtype=np.int64),
                             compressor=comp)

        extra.create_dataset("env_metadata",
                             data=np.array(self._env_metadata, dtype=object),
                             dtype=object, object_codec=VLenUTF8(),
                             compressor=comp)

        print(f"\n{'='*50}")
        print(f"  SAVED {self._ep_count} episodes ({self._write_cursor} total steps)")
        print(f"  Path: {self.save_path}")
        print(f"{'='*50}")

    # teleop loop 
    def run(self):
        """
        Blocking pygame loop. Captures keyboard -> steps env -> records data.

        Observations (poses, occ maps, RGB) are recorded every obs_dt seconds
        """
        pygame.init()
        clock = pygame.time.Clock()
        render_fps = self.env.render_fps
        obs_interval = int(round(self.env.obs_dt / self.env.render_dt))
        
        print(f"******* Using {self.env.assignment_strategy} for subtask decomp *******")

        # first episode
        self.env.reset()
        self._init_episode_buffer()
        self._record_step()
        self.env.render(highlight_goal=True)
        frames_since_record = 0

        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_n:
                        print("\n  --- Episode discarded (user pressed N) ---")
                        self.env.reset()
                        self._init_episode_buffer()
                        self._record_step()
                        self.env.render(highlight_goal=True)
                        frames_since_record = 0

            if not running:
                break

            # read held keys -> velocity commands
            keys = pygame.key.get_pressed()

            if keys[pygame.K_UP]:
                self.env._linear_cmd = self.env.teleop_linear_speed
            elif keys[pygame.K_DOWN]:
                self.env._linear_cmd = -self.env.teleop_linear_speed
            else:
                self.env._linear_cmd = 0.0

            if keys[pygame.K_LEFT]:
                self.env._angular_cmd = self.env.teleop_angular_speed
            elif keys[pygame.K_RIGHT]:
                self.env._angular_cmd = -self.env.teleop_angular_speed
            elif keys[pygame.K_q]:
                self.env._angular_cmd = self.env.teleop_angular_speed * 0.5
            elif keys[pygame.K_e]:
                self.env._angular_cmd = -self.env.teleop_angular_speed * 0.5
            else:
                self.env._angular_cmd = 0.0

            # step physics (advances render_dt seconds)
            state, terminated, info = self.env.step()
            frames_since_record += 1

            # record observation every obs_dt seconds
            if frames_since_record >= obs_interval:
                self._record_step()
                frames_since_record = 0

            self.env.render(highlight_goal=True)

            if terminated:
                # capture final state if we haven't just recorded
                if frames_since_record > 0:
                    self._record_step()

                if info["episode_discard"]:
                    print("\n  --- Episode discarded (placed box was disturbed) ---")
                else:
                    self._save_episode()

                self.env.reset()
                self._init_episode_buffer()
                self._record_step()
                self.env.render(highlight_goal=True)
                frames_since_record = 0

            clock.tick(render_fps)

        self._finalize_zarr()
        self.env.close()
        pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Teleop data collector")
    parser.add_argument("--cfg_path", type=str, default=None,
                        help="Path to env config YAML (default: training_offline_methods/config.yaml)")
    parser.add_argument("--save_path", type=str, default=None,
                        help="Output zarr path (default: timestamped under cfg.data.save_dir)")
    parser.add_argument("--assignment", type=str, choices=["greedy", "tsp"], default="tsp",
                        help="Box-to-goal assignment strategy")
    args = parser.parse_args()

    collector = TeleopCollector(
        cfg_path=args.cfg_path,
        save_path=args.save_path,
        assignment_strategy=args.assignment,
    )
    collector.run()
