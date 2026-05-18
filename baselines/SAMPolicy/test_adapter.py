import math

import numpy as np
import pymunk
from pymunk import Vec2d
from cv2 import fillPoly
from scipy.ndimage import distance_transform_edt, rotate as rotate_image
from skimage.morphology import disk as sk_disk, binary_dilation as sk_binary_dilation
import spfa

from envs_common.common.controller.SAM_position_controller import SAMPositionController


# semantic-seg channel constants -> match BoxPushSAMEnv
FLOOR_SEG_INDEX = 1
GOAL_AREA_SEG_INDEX = 3
CUBE_SEG_INDEX = 4
ROBOT_SEG_INDEX = 5
TARGET_CUBE_SEG_INDEX = 6
COMPLETED_CUBE_SEG_INDEX = 7
MAX_SEG_INDEX = 8


class SAMTestAdapter:
    """
    Bridges a MultiBoxTestEnv into the SAM policy interface at test-time

    Mirrors BoxPushSAMEnv (envs_training/training_SAM_policy/env.py) so the policy
    sees the exact same (H, W, 4) uint8 obs + pixel-action decoding it was trained on.
    Used by _evaluate_sam in envs_test/multi_box_test_env.py.

    ! IMP: env must have had reset() called at least once before adapter init so
    its geometry and box state exist when we build the c-space.
    """
    def __init__(self, env, sam_cfg):
        """
        args:
            - env: MultiBoxTestEnv instance (already reset() at least once)
            - sam_cfg: dict loaded from envs_training/training_SAM_policy/config.yaml.
                       needs occ, sam, robot.bumper_width, teleop blocks
        """
        self.env = env
        self.cfg = sam_cfg

        occ = sam_cfg["occ"]
        self.local_map_width = occ["local_map_width"]
        self.local_map_pixel_width = occ["local_map_pixel_width"]
        self.local_map_pixels_per_meter = self.local_map_pixel_width / self.local_map_width
        # OLD: 4-channel obs (seg, robot-disk, SPFA-from-robot, SPFA-to-goal).
        # ch4 (SPFA from current target box) added to give the policy an
        # explicit robot<->target-box distance signal. MUST match BoxPushSAMEnv.
        self.num_channels = 5

        sam = sam_cfg.get("sam", {})
        self.t_max_per_action = sam.get("t_max_per_action", 50)
        self.waypoint_reached_tol = sam.get("waypoint_reached_tol", 0.05)
        self.heading_align_tol_deg = sam.get("heading_align_tol_deg", 10.0)
        self.angular_p_gain = sam.get("angular_p_gain", 4.0)
        self.linear_p_gain = sam.get("linear_p_gain", 2.0)

        teleop = sam_cfg["teleop"]
        self.teleop_linear_speed = teleop["linear_speed"]
        self.teleop_angular_speed = teleop["angular_speed"]

        # global overhead-map dims -> benchnpin formula:
        #   2 * ceil((arena_m * ppm + N*sqrt(2)) / 2)
        N = self.local_map_pixel_width
        ppm = self.local_map_pixels_per_meter
        self._global_h = int(2 * math.ceil((env.env_height * ppm + N * math.sqrt(2)) / 2))
        self._global_w = int(2 * math.ceil((env.env_width * ppm + N * math.sqrt(2)) / 2))

        # static robot-footprint disk (ch1)
        self._robot_disk_channel = self._build_robot_disk_channel()

        # c-space dilation kernel: walls + placed boxes inflated by robot radius
        robot_radius_m = sam_cfg["robot"]["bumper_width"] / 2
        dilate_radius_px = max(1, int(round(robot_radius_m * ppm)))
        self._cspace_selem = sk_disk(dilate_radius_px)

        # cached spatial structures (rebuilt when placed_boxes / goal changes)
        self._cached_cspace = None
        self._cached_placed_signature = None
        self._cached_closest_free_idx = None
        self._cached_spfa_goal = None
        self._cached_spfa_goal_key = None  # (goal_idx, placed_signature)

        # waypoint-following thresholds for the path driver
        self.waypoint_moving_threshold = sam.get(
            "waypoint_moving_threshold", self.waypoint_reached_tol
        )
        self.waypoint_turning_threshold = math.radians(
            sam.get("waypoint_turning_threshold_deg", self.heading_align_tol_deg)
        )

        # SAMPositionController is built lazily in _rebuild_cspace so it sees
        # the dilated c-space + closest-free index that match the current
        # placed-box signature. configuration_space_thin uses the same dilated
        # mask -> straight-line checks stay at least as conservative as SPFA.
        self._pos_controller = None

    def reset(self):
        """Call after env.reset() each episode to invalidate caches."""
        self._cached_cspace = None
        self._cached_placed_signature = None
        self._cached_closest_free_idx = None
        self._cached_spfa_goal = None
        self._cached_spfa_goal_key = None

    @property
    def n_actions(self):
        """Action space size = local map pixel area (idx 0 reserved for stay)"""
        N = self.local_map_pixel_width
        return N * N

    def _world_to_global_pixel(self, wx, wy):
        """World coords (m) -> (i, j) pixel in the global overhead map"""
        ppm = self.local_map_pixels_per_meter
        i = int(round(-wy * ppm + self._global_h / 2))  # flip sign cuz world y up and image i down
        j = int(round(wx * ppm + self._global_w / 2))
        return i, j

    def _fill_poly_global(self, global_map, world_verts, color):
        """Fill a polygon (world-frame [(x,y), ...]) into global_map (modifies in place)"""
        ij = np.array([self._world_to_global_pixel(x, y) for x, y in world_verts], dtype=np.int32)
        # cv2.fillPoly expects (col, row) = (j, i)
        poly_xy = ij[:, [1, 0]]
        fillPoly(global_map, [poly_xy], color=float(color))

    def _build_robot_disk_channel(self):
        """Static (N, N) float32 in {0, 1} -> circular mask of the robot footprint, centered"""
        N = self.local_map_pixel_width
        robot_radius_m = self.cfg["robot"]["bumper_width"] / 2
        robot_pixel_radius = robot_radius_m * self.local_map_pixels_per_meter
        cy, cx = N / 2.0, N / 2.0
        y, x = np.ogrid[:N, :N]
        # array of hypoths
        return ((y + 0.5 - cy) ** 2 + (x + 0.5 - cx) ** 2 <= robot_pixel_radius ** 2).astype(np.float32)

    def _build_global_seg_map(self):
        """
        Global semantic-seg map, packs all entities at distinct gray levels.
        Floor -> goals -> boxes (placed / target / other) -> robot, drawn in that
        order so later entities overlay earlier ones.

        returns: (global_h, global_w) float32 in [0, 1]
        """
        env = self.env
        seg = np.zeros((self._global_h, self._global_w), dtype=np.float32)

        # arena floor
        hw = env.env_width / 2
        hh = env.env_height / 2
        floor_verts = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        self._fill_poly_global(seg, floor_verts, FLOOR_SEG_INDEX / MAX_SEG_INDEX)

        # static obstacles -> treated as off-arena (intensity 0)
        for spec in env.static_obstacle_specs:
            cx, cy = spec["position"]
            sw, sh = spec["dims"]
            verts = [(cx - sw / 2, cy - sh / 2), (cx + sw / 2, cy - sh / 2),
                     (cx + sw / 2, cy + sh / 2), (cx - sw / 2, cy + sh / 2)]
            self._fill_poly_global(seg, verts, 0.0)

        # unfilled goal slots (filled goals get the placed-box overlay anyway)
        half_side = max(env.box_length, env.box_width) / 2 + env.goal_tolerance
        for j, gpos in enumerate(env.goal_positions):
            if j in env.filled_goals:
                continue
            gx, gy = gpos
            verts = [(gx - half_side, gy - half_side), (gx + half_side, gy - half_side),
                     (gx + half_side, gy + half_side), (gx - half_side, gy + half_side)]
            self._fill_poly_global(seg, verts, GOAL_AREA_SEG_INDEX / MAX_SEG_INDEX)

        # boxes -> placed / target / unplaced at distinct intensities
        for i, shape in enumerate(env.box_shapes):
            verts = [shape.body.local_to_world(v) for v in shape.get_vertices()]
            verts = [(v[0], v[1]) for v in verts]
            if i in env.placed_boxes:
                color = COMPLETED_CUBE_SEG_INDEX / MAX_SEG_INDEX
            elif i == env.current_box_idx:
                color = TARGET_CUBE_SEG_INDEX / MAX_SEG_INDEX
            else:
                color = CUBE_SEG_INDEX / MAX_SEG_INDEX
            self._fill_poly_global(seg, verts, color)

        # robot last (sits on top)
        for s in env.space.shapes:
            if isinstance(s, pymunk.Poly) and s.body == env._robot:
                verts = [s.body.local_to_world(v) for v in s.get_vertices()]
                verts = [(v[0], v[1]) for v in verts]
                self._fill_poly_global(seg, verts, ROBOT_SEG_INDEX / MAX_SEG_INDEX)

        return seg

    def _build_global_cspace(self):
        """
        Global free-space mask (bool) for SPFA. True = free, False = blocked.
        Walls + static obs + placed boxes, dilated by robot radius.
        """
        env = self.env
        obstacle = np.ones((self._global_h, self._global_w), dtype=np.float32)
        hw = env.env_width / 2
        hh = env.env_height / 2
        # arena interior is free
        self._fill_poly_global(obstacle, [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)], 0.0)

        # static obstacles block
        for spec in env.static_obstacle_specs:
            cx, cy = spec["position"]
            sw, sh = spec["dims"]
            verts = [(cx - sw / 2, cy - sh / 2), (cx + sw / 2, cy - sh / 2),
                     (cx + sw / 2, cy + sh / 2), (cx - sw / 2, cy + sh / 2)]
            self._fill_poly_global(obstacle, verts, 1.0)

        # placed boxes become obstacles
        for idx in env.placed_boxes:
            shape = env.box_shapes[idx]
            verts = [shape.body.local_to_world(v) for v in shape.get_vertices()]
            verts = [(v[0], v[1]) for v in verts]
            self._fill_poly_global(obstacle, verts, 1.0)

        dilated = sk_binary_dilation(obstacle.astype(bool), self._cspace_selem)
        return ~dilated

    def _rebuild_cspace(self):
        """Rebuild c-space + closest-free index when placed_boxes changes"""
        sig = frozenset(self.env.placed_boxes)
        if self._cached_cspace is None or sig != self._cached_placed_signature:
            self._cached_cspace = self._build_global_cspace()
            self._cached_placed_signature = sig
            _, idx = distance_transform_edt(
                ~self._cached_cspace, return_distances=True, return_indices=True
            )
            self._cached_closest_free_idx = idx
            self._cached_spfa_goal = None
            self._cached_spfa_goal_key = None

            # refresh SAMPositionController's c-space references so SPFA-based
            # path planning sees the up-to-date occupancy (placed boxes added /
            # cleared between episodes). configuration_space_thin reuses the
            # dilated mask so check_straight stays conservative.
            cspace_int = self._cached_cspace.astype(np.int32)
            if self._pos_controller is None:
                env = self.env
                robot_radius = self.cfg["robot"]["bumper_width"] / 2
                self._pos_controller = SAMPositionController(
                    cfg=self.cfg,
                    robot_radius=robot_radius,
                    map_width=env.env_width,
                    map_height=env.env_height,
                    configuration_space=cspace_int,
                    configuration_space_thin=cspace_int,
                    closest_cspace_indices=self._cached_closest_free_idx,
                    local_map_pixel_width=self.local_map_pixel_width,
                    local_map_width=self.local_map_width,
                    local_map_pixels_per_meter=self.local_map_pixels_per_meter,
                    turn_step_size=0.0,
                    move_step_size=0.0,
                    waypoint_moving_threshold=self.waypoint_moving_threshold,
                    waypoint_turning_threshold=self.waypoint_turning_threshold,
                )
            else:
                self._pos_controller.configuration_space = cspace_int
                self._pos_controller.configuration_space_thin = cspace_int
                self._pos_controller.closest_cspace_indices = self._cached_closest_free_idx

    def _snap_to_free(self, i, j):
        """If (i, j) is in obstacle, return nearest free pixel, else return as-is"""
        if 0 <= i < self._global_h and 0 <= j < self._global_w and self._cached_cspace[i, j]:
            return i, j
        i = int(np.clip(i, 0, self._global_h - 1))
        j = int(np.clip(j, 0, self._global_w - 1))
        return int(self._cached_closest_free_idx[0, i, j]), int(self._cached_closest_free_idx[1, i, j])

    def _spfa_distance(self, src_i, src_j):
        """
        SPFA from (src_i, src_j) on the cached c-space

        returns: (global_h, global_w) in [0, 1] with unreachable cells set to 1
        """
        cspace = self._cached_cspace
        dists, _ = spfa.spfa(cspace, (src_i, src_j))
        dists = np.asarray(dists, dtype=np.float32)
        # convert pixel distance -> meters -> normalize by max in-window distance (sqrt(2)*L meters)
        ppm = self.local_map_pixels_per_meter
        norm_factor = math.sqrt(2) * self.local_map_width * ppm
        norm = dists / norm_factor
        norm[dists < 0] = 1.0  # unreachable -> max
        np.clip(norm, 0.0, 1.0, out=norm)
        return norm

    def _rebuild_spfa_to_goal(self):
        """Rebuild when goal idx or c-space changes"""
        env = self.env
        key = (env.current_goal_idx, self._cached_placed_signature)
        if self._cached_spfa_goal_key == key:
            return
        if env.current_goal_idx is None:
            self._cached_spfa_goal = np.ones((self._global_h, self._global_w), dtype=np.float32)
        else:
            gx, gy = env.goal_positions[env.current_goal_idx]
            gi, gj = self._world_to_global_pixel(gx, gy)
            gi, gj = self._snap_to_free(gi, gj)
            self._cached_spfa_goal = self._spfa_distance(gi, gj)
        self._cached_spfa_goal_key = key

    def _get_local_map_global(self, global_map, robot_pos, robot_heading, order=0):
        """
        Robot-centric crop, rotated so heading points up (same as BoxPushSAMEnv)

        # NOTE: order=0 (nearest) for seg / binary, order=1 (bilinear) for distance fields
        """
        N = self.local_map_pixel_width
        ppm = self.local_map_pixels_per_meter

        pi = int(np.floor(-robot_pos[1] * ppm + global_map.shape[0] / 2))
        pj = int(np.floor(robot_pos[0] * ppm + global_map.shape[1] / 2))

        crop_w = 2 * int(math.ceil(N * math.sqrt(2) / 2))
        half = crop_w // 2
        crop = global_map[pi - half:pi + half, pj - half:pj + half]

        rot = rotate_image(crop, 90 - math.degrees(robot_heading), order=order, reshape=True)
        cy, cx = rot.shape[0] // 2, rot.shape[1] // 2
        return rot[cy - N // 2:cy + N // 2, cx - N // 2:cx + N // 2]

    def build_obs(self):
        """
        Stack (H, W, 5) uint8 -> SAM's CNN input. Must match BoxPushSAMEnv._build_obs.
        # ch0: seg-map  # ch1: robot-disk  # ch2: SPFA from robot
        # ch3: SPFA to current goal  # ch4: SPFA from current target box
        """
        env = self.env
        sz = self.local_map_pixel_width
        rx, ry = env._robot.position
        ra = env._robot.angle

        obs = np.zeros((sz, sz, self.num_channels), dtype=np.uint8)

        # ch0: semantic seg map (rotated, robot up)
        seg_global = self._build_global_seg_map()
        seg_local = self._get_local_map_global(seg_global, (rx, ry), ra, order=0)
        obs[..., 0] = np.clip(seg_local * 255, 0, 255).astype(np.uint8)

        # ch1: static robot footprint disk
        obs[..., 1] = (self._robot_disk_channel * 255).astype(np.uint8)

        # ch2 / ch3: SPFA distance fields
        self._rebuild_cspace()
        # ch2: SPFA from robot position to every cell
        rsi, rsj = self._world_to_global_pixel(rx, ry)
        rsi, rsj = self._snap_to_free(rsi, rsj)  # in case robot pix lands in obstacle
        spfa_robot = self._spfa_distance(rsi, rsj)
        spfa_robot_local = self._get_local_map_global(spfa_robot, (rx, ry), ra, order=1)
        spfa_robot_local -= spfa_robot_local.min()  # match benchnpin's get_local_distance_map
        obs[..., 2] = np.clip(spfa_robot_local * 255, 0, 255).astype(np.uint8)

        # ch3: SPFA from current goal to every cell (= distance from cell to goal)
        self._rebuild_spfa_to_goal()
        spfa_goal_local = self._get_local_map_global(self._cached_spfa_goal, (rx, ry), ra, order=1)
        spfa_goal_local -= spfa_goal_local.min()
        obs[..., 3] = np.clip(spfa_goal_local * 255, 0, 255).astype(np.uint8)

        # ch4: SPFA from current target box to every cell
        if env.current_box_idx is None:
            spfa_target = np.ones((self._global_h, self._global_w), dtype=np.float32)
        else:
            bx, by = env.box_bodies[env.current_box_idx].position
            tsi, tsj = self._world_to_global_pixel(bx, by)
            tsi, tsj = self._snap_to_free(tsi, tsj)  # box pixel usually sits in obstacle
            spfa_target = self._spfa_distance(tsi, tsj)
        spfa_target_local = self._get_local_map_global(spfa_target, (rx, ry), ra, order=1)
        spfa_target_local -= spfa_target_local.min()
        obs[..., 4] = np.clip(spfa_target_local * 255, 0, 255).astype(np.uint8)

        return obs

    @staticmethod
    def _wrap_angle(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def decode_action(self, action_idx):
        """
        Pixel idx -> (path, move_sign) via SAMPositionController

        returns:
            - path: (N, 3) [x, y, heading] SPFA-routed waypoints through c-space.
                    first entry == robot pose, last entry == target
            - move_sign: +1 forward, -1 reverse for the final approach leg. earlier
                         legs are forward (heading at each waypoint points along its segment)
        """
        self._rebuild_cspace()  # make sure controller sees current placed boxes
        env = self.env
        rx, ry = env._robot.position
        ra = env._robot.angle
        path, move_sign = self._pos_controller.get_waypoints_to_spatial_action(
            robot_initial_position=[float(rx), float(ry)],
            robot_initial_heading=float(ra),
            spatial_action=int(action_idx),
        )
        return path, float(move_sign)

    def drive_path(self, path, move_sign, render_fn=None, clock=None, render_fps=None,
                   step_callback=None):
        """
        Turn-then-drive follower mirroring BoxPushSAMEnv._execute_robot_path
        (benchnpin-style). Total frame budget across the whole path is
        t_max_per_action * max(1, len(path) - 1) -> safety net since benchnpin
        has no per-action cap.

        Always ticks at least one env.step + render call (even on degenerate
        same-position paths) so the pygame window doesn't freeze and the outer
        plan_step counter doesn't run out without any motion.

        step_callback: Used by the eval recorder to log per-frame robot xy +
        skill + placement snapshots

        returns: (frames_used, distance_traveled, terminated)
            - terminated == True if env.episode_discard fired, all boxes placed,
              or env.replan_now was set during the drive
        """
        env = self.env
        path_len = 0.0
        prev_pos = (env._robot.position.x, env._robot.position.y)
        frames = 0
        terminated = False

        # degenerate path (source == target, or path has only the start point):
        # still tick one frame so physics + render advance and the outer plan
        # step actually progresses time.
        if len(path) < 2:
            env.step((0.0, 0.0))
            if step_callback is not None:
                step_callback()
            frames = 1
            if render_fn is not None:
                render_fn()
                if clock is not None and render_fps is not None:
                    clock.tick(render_fps)
            env._robot.velocity = Vec2d(0, 0)
            env._robot.angular_velocity = 0.0
            terminated = env.episode_discard or len(env.placed_boxes) == env.n_goals
            return frames, 0.0, terminated

        max_frames = self.t_max_per_action * (len(path) - 1)

        # no-progress watchdog
        NO_PROGRESS_FRAMES = 100
        NO_PROGRESS_MIN_DELTA = 0.05  # m
        leg_stalled = False

        for wp_idx in range(1, len(path)):
            wp_x, wp_y, _ = path[wp_idx]
            is_last = (wp_idx == len(path) - 1)
            leg_sign = move_sign if is_last else 1.0

            last_progress_dist = float("inf")
            frames_since_progress = 0

            while frames < max_frames:
                rx, ry = env._robot.position
                ra = env._robot.angle
                dx = wp_x - rx
                dy = wp_y - ry
                dist = math.hypot(dx, dy)
                if dist < self.waypoint_moving_threshold:
                    break

                # no-progress check: must close gap by >= NO_PROGRESS_MIN_DELTA
                # to count as progress; otherwise increment stall counter
                if dist < last_progress_dist - NO_PROGRESS_MIN_DELTA:
                    last_progress_dist = dist
                    frames_since_progress = 0
                else:
                    frames_since_progress += 1
                if frames_since_progress >= NO_PROGRESS_FRAMES:
                    print(f"  [no-progress watchdog] leg {wp_idx}/{len(path)-1} "
                          f"bailed after {frames_since_progress} frames at dist={dist:.3f}m")
                    leg_stalled = True
                    break

                # for reverse legs, aim the *back* of the robot at the waypoint
                if leg_sign < 0:
                    target_heading = math.atan2(-dy, -dx)
                else:
                    target_heading = math.atan2(dy, dx)
                heading_err = self._wrap_angle(target_heading - ra)

                if abs(heading_err) < self.waypoint_turning_threshold:
                    speed = min(self.teleop_linear_speed, self.linear_p_gain * dist)
                    linear_cmd = leg_sign * speed
                else:
                    linear_cmd = 0.0

                angular_cmd = max(
                    -self.teleop_angular_speed,
                    min(self.teleop_angular_speed, self.angular_p_gain * heading_err),
                )

                env.step((linear_cmd, angular_cmd))
                if step_callback is not None:
                    step_callback()
                frames += 1

                cur = (env._robot.position.x, env._robot.position.y)
                path_len += math.hypot(cur[0] - prev_pos[0], cur[1] - prev_pos[1])
                prev_pos = cur

                if render_fn is not None:
                    render_fn()
                    if clock is not None and render_fps is not None:
                        clock.tick(render_fps)

                if env.episode_discard or len(env.placed_boxes) == env.n_goals:
                    terminated = True
                    break

                # placement happened mid-drive -> bail so the outer loop can
                # replan with the updated c-space (placed box now an obstacle).
                if env.replan_now:
                    terminated = True
                    break

            if terminated or frames >= max_frames or leg_stalled:
                break

        # ! defensive: SAMPositionController can return paths where every
        # waypoint is already within waypoint_moving_threshold (e.g. the policy
        # picked the robot's own cell, or the target snapped back via
        # closest_valid_cspace_indices). In that case the inner while breaks
        # immediately for every wp -> zero env.step calls -> pygame freezes and
        # plan_step burns through episode_t_max with no motion -> force one tick
        if frames == 0:
            env.step((0.0, 0.0))
            if step_callback is not None:
                step_callback()
            frames = 1
            if render_fn is not None:
                render_fn()
                if clock is not None and render_fps is not None:
                    clock.tick(render_fps)
            terminated = env.episode_discard or len(env.placed_boxes) == env.n_goals

        # ! IMP: zero commands at end of action so robot doesn't drift between actions
        env._robot.velocity = Vec2d(0, 0)
        env._robot.angular_velocity = 0.0
        return frames, path_len, terminated
