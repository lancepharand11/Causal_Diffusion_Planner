import math
import os
import random

import gymnasium as gym
import numpy as np
import pygame
import pymunk
from pymunk import Vec2d
from cv2 import fillPoly
from scipy.ndimage import distance_transform_edt, rotate as rotate_image
from skimage.morphology import disk as sk_disk, binary_dilation as sk_binary_dilation
from scipy.optimize import linear_sum_assignment
import spfa
import skills.types

from envs_training.training_offline_methods.env import BoxPushTrainingEnv, COL_BOX, COL_WALL
from envs_common.common.controller.SAM_position_controller import SAMPositionController

R = lambda theta: np.array(
    [[np.cos(theta), -np.sin(theta)],
     [np.sin(theta), np.cos(theta)]]
)


# semantic-seg channel constants -> roughly matches benchpush
FLOOR_SEG_INDEX = 1
GOAL_AREA_SEG_INDEX = 3
CUBE_SEG_INDEX = 4
ROBOT_SEG_INDEX = 5
TARGET_CUBE_SEG_INDEX = 6  # ! multi-box-pushing addition: target box gets its own intensity
COMPLETED_CUBE_SEG_INDEX = 7
MAX_SEG_INDEX = 8


class BoxPushSAMEnv(BoxPushTrainingEnv, gym.Env):
    """
    Env for training the SAM policy 

    ! IMP: SAM trains at the tightest tolerance to be tested

    Observations are robot centric and rotated to robot heading
    Same as benchpush obs used:
    (H, W, 4) uint8
        ch0: semantic seg map -> floor / goal-area / box / target-box / robot / completed-box
                                  encoded at distinct gray levels
        ch1: robot footprint disk -> static circular mask centered on local map (self-pose anchor)
        ch2: SPFA distance from robot -> shortest-path distance from robot to every cell
                                          in the c-space (walls + placed boxes dilated by robot radius)
        ch3: SPFA distance to current goal -> shortest-path distance to the current goal slot

    Roughly based on: 
    https://github.com/IvanIZ/BenchPush/blob/main/benchpush/environments/area_clearing/area_clearing.py
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, cfg_path=None):
        if cfg_path is None:
            cfg_path = os.path.join(os.path.dirname(__file__), "config.yaml")
        # ! TSP for assignment: gives a stable, optimal box ordering shared by
        # the guide-policy (JSRL roll-in) and the DQN. Same distribution of
        # (current_target, scene) pairs across both regimes.
        super().__init__(cfg_path, assignment_strategy="tsp")

        # local occ map (robot-centric)
        occ_cfg = self.cfg["occ"]
        self.local_map_width = occ_cfg["local_map_width"]  # m
        self.local_map_pixel_width = occ_cfg["local_map_pixel_width"]  # pixels
        self.local_map_pixels_per_meter = self.local_map_pixel_width / self.local_map_width  # ppm

        # SAM params
        # ! may need to tune these
        sam_cfg = self.cfg.get("sam", {})
        self.t_max_per_action = sam_cfg.get("t_max_per_action", 50)  # max render frames per dense action
        self.episode_t_max = sam_cfg.get("episode_t_max", 800)  # max dense actions per episode
        self.waypoint_reached_tol = sam_cfg.get("waypoint_reached_tol", 0.05)  # m
        self.heading_align_tol_deg = sam_cfg.get("heading_align_tol_deg", 10.0)  # deg
        self.angular_p_gain = sam_cfg.get("angular_p_gain", 4.0)
        self.linear_p_gain = sam_cfg.get("linear_p_gain", 2.0)
        # benchnpin-style multi-waypoint follower thresholds (advance to next
        # waypoint when robot is within both)
        self.waypoint_moving_threshold = sam_cfg.get(
            "waypoint_moving_threshold", self.waypoint_reached_tol
        )
        self.waypoint_turning_threshold = math.radians(
            sam_cfg.get("waypoint_turning_threshold_deg", self.heading_align_tol_deg)
        )

        # sparse task reward
        self.placement_reward = sam_cfg.get("placement_reward", 10.0)
        self.completion_bonus = sam_cfg.get("completion_bonus", 50.0)
        self.placed_disturbed_penalty = sam_cfg.get("placed_disturbed_penalty", 10.0)
        # truncate episode after this many placed-box knockouts -> caps blowups where a placed box gets knocked out a lot 
        self.max_knockouts_per_episode = sam_cfg.get("max_knockouts_per_episode", 5)

        # Potential-based reward shaping
        # ! IMP: pbrs_gamma should equal the DQN gamma in the SAM training cfg, else PBRS doesn't hold
        self.pushing_reward_multiplier = sam_cfg.get("pushing_reward_multiplier", 5.0)
        self.pbrs_gamma = sam_cfg.get("pbrs_gamma", 0.99)
        self._prev_potential = 0.0
        # agent got roughly +20 to +30 per episode -> agent could do nothing for positive reward
        # Constant shift is added to discourage this hopefully 
        self._phi_offset = 5.0

        # # how many frames the box needs to be in the goal zone before 
        # self._zone_dwell = {}
        # self.zone_dwell_required = sam_cfg.get("zone_dwell_required", 5)

        # benchpush and SAM have a small constant penalty per wall collision
        # keeping it even tho not PBRS 
        self.boundary_penalty = sam_cfg.get("boundary_penalty", 0.25)

        # DQN n-step target and the PBRS shaping. Smaller value -> finer discounting per meter of robot travel
        self.ministep_size = sam_cfg.get("ministep_size", 0.1)  # m per ministep

        # gym setup
        # Added ch4 = SPFA from the current target box to give the policy
        # an explicit robot<->target-box distance signal.
        # Obs is (H, W, 5)
        N = self.local_map_pixel_width
        self.num_channels = 5
        self.action_space = gym.spaces.Box(low=0, high=N * N, shape=(1,), dtype=np.int32)
        self.observation_space = gym.spaces.Box(
            low=0, high=255,
            shape=(N, N, self.num_channels),
            dtype=np.uint8,
        )

        # global overhead-map dims
        # ! follows benchnpin: H,W = 2 * ceil((arena_m * ppm + N*sqrt(2)) / 2)
        ppm = self.local_map_pixels_per_meter
        self._global_h = int(2 * math.ceil((self.env_height * ppm + N * math.sqrt(2)) / 2))
        self._global_w = int(2 * math.ceil((self.env_width * ppm + N * math.sqrt(2)) / 2))

        # robot footprint disk -> fixed mask centered on local map
        self._robot_disk_channel = self._build_robot_disk_channel()

        # c-space dilation kernel for SPFA cspace (walls + placed boxes inflated by robot radius)
        robot_radius_m = self.cfg["robot"]["bumper_width"] / 2
        dilate_radius_px = max(1, int(round(robot_radius_m * ppm)))
        self._cspace_selem = sk_disk(dilate_radius_px)

        self._cached_cspace = None
        self._cached_placed_signature = None
        self._cached_closest_free_idx = None
        self._cached_spfa_goal = None
        self._cached_spfa_goal_key = None  # (goal_idx, placed_signature)

        # SAMPositionController is built lazily inside _rebuild_cspace so it
        # always sees the current dilated c-space + closest-free index. Used
        # by step() to decode pixel actions into SPFA-routed multi-waypoint
        # paths (benchnpin-style; same as area_clearing's SAM env).
        self._pos_controller = None

        self._sam_step_count = 0  # number of dense actions taken this episode

        self._hit_placed_in_action = False  # Episode does NOT terminate on bumping placed box (box snaps back instead) BUT theres a penalty

        # render_each_frame -> visual debugging only. When True, _advance_one_frame()
        # calls self.render() per physics render-frame so motion looks smooth in the
        # pygame window. Default False so training-time stepping isn't slowed by pygame.
        self.render_each_frame = False

    def _prevent_boundary_intersection(self, arbiter, space, data):
        """
        Wall-hit detection -> used to apply boundary penalty too
        NOTE: this is technically not PBRS
        """
        if arbiter.shapes[0].body == self._robot:
            self._robot_hit_wall = True
            # print("wall hit")
        return super()._prevent_boundary_intersection(arbiter, space, data)

    def _spawn_boxes(self):
        """
        Override parent spawn to also reject any candidate that lands inside
        (or partially inside) a goal square. Parent uses radial separation against
        goal centers but goals are AABB squares whose half-side scales with
        self.goal_tolerance -> early in the curriculum (large tol) a box could
        spawn inside a goal and trigger an unearned placement reward.
        """
        n = len(self.goal_slots)
        self.box_shapes = []
        self.box_bodies = []

        hw = self.env_width / 2 - self.box_margin
        hh = self.env_height / 2 - self.box_margin

        # radial sep occupants (robot + already-placed boxes accumulated in loop)
        occupied = []
        if self._robot is not None:
            occupied.append(tuple(self._robot.position))

        half_l = self.box_length / 2
        half_w = self.box_width / 2
        box_verts = [(-half_l, -half_w), (half_l, -half_w),
                     (half_l, half_w), (-half_l, half_w)]

        min_sep = max(self.box_length, self.box_width) * 1.8

        # AABB clearance vs goal squares: chebyshev dist between centers must
        # exceed box_half + goal_half_side so the box stays fully outside the goal
        box_half = max(self.box_length, self.box_width) / 2
        goal_half_side = box_half + self.goal_tolerance
        goal_clearance = box_half + goal_half_side + 0.01

        placed = 0
        attempts = 0
        while placed < n and attempts < 5000:
            attempts += 1
            bx = random.uniform(-hw, hw)
            by = random.uniform(-hh, hh)

            if self._static_obs_bounds is not None:
                sx0, sy0, sx1, sy1 = self._static_obs_bounds
                m = max(self.box_length, self.box_width) / 2 + 0.5
                if sx0 - m < bx < sx1 + m and sy0 - m < by < sy1 + m:
                    continue

            if any(math.hypot(bx - ox, by - oy) < min_sep for ox, oy in occupied):
                continue

            if any(abs(bx - g["position"][0]) < goal_clearance
                   and abs(by - g["position"][1]) < goal_clearance
                   for g in self.goal_slots):
                continue

            body = pymunk.Body(body_type=pymunk.Body.DYNAMIC)
            body.position = (bx, by)
            body.angle = 0.0
            shape = pymunk.Poly(body, box_verts)
            shape.density = self.box_density
            shape.elasticity = 0.01
            shape.friction = 1.0
            shape.collision_type = COL_BOX
            shape.color = self.box_color
            shape.label = "box"
            shape.idx = placed
            self.space.add(body, shape)

            self.box_shapes.append(shape)
            self.box_bodies.append(body)
            self.register_object(
                f"box_{placed}", skills.types.BoxType, body, True,
                self.box_color, (self.box_length, self.box_width),
            )
            occupied.append((bx, by))
            placed += 1

        if placed < n:
            # surface the failure so the downstream TSP-fallback warning has context
            print(f"  [WARN] _spawn_boxes only placed {placed}/{n} boxes after "
                  f"{attempts} attempts. Likely too-tight layout (large tol / many goals).")

    def _check_placed_box_integrity(self):
        """
        Overrides super class behavior instead does:
            - snap the disturbed box back to its placement pose (zero velocity)
            - flag _hit_placed_in_action for one-shot penalty ONLY IF the box
              was knocked OUT of its goal zone (matches multi_box_test_env)
            - DO NOT set self.episode_discard, so the episode keeps running
        """
        # drift threshold scales with tolerance: at tight tol the box must be
        # snapped back BEFORE it leaves the (small) goal zone, else every brush
        # registers as a knockout. 0.5*tol keeps snap-back inside the zone with
        # margin. Lower-clamped so noise jitter doesn't fire the check
        # constantly when tolerance is very small.
        drift_thresh = max(0.005, 0.5 * self.goal_tolerance)
        for idx, (px, py, pa) in self.placed_box_poses.items():
            b = self.box_bodies[idx]
            drifted = math.hypot(b.position.x - px, b.position.y - py) > drift_thresh
            if not drifted:
                continue

            # determine whether the contact took it OUT of its goal zone
            goal_idx = self.assignments.get(idx)
            out_of_zone = False
            if goal_idx is not None:
                gx, gy = self.goal_slots[goal_idx]["position"]
                out_of_zone = (abs(b.position.x - gx) >= self.goal_tolerance
                               or abs(b.position.y - gy) >= self.goal_tolerance)

            # snap box back to position regardless
            b.position = Vec2d(px, py)
            b.angle = pa
            b.velocity = Vec2d(0, 0)
            b.angular_velocity = 0.0

            # penalty only when box was actually knocked out of the goal zone
            if out_of_zone:
                self._hit_placed_in_action = True

        return False  # never flags discard
    
    def _potential(self):
        """
        potential function for PBRS
        distance between target box and goal, anchored to be non-negative
        """
        if self.current_box_idx is None or self.current_goal_idx is None:
            return self._phi_offset

        body = self.box_bodies[self.current_box_idx]
        gx, gy = self.goal_slots[self.current_goal_idx]["position"]
        bx, by = body.position.x, body.position.y
        rx, ry = self._robot.position.x, self._robot.position.y

        phi = -math.hypot(bx - gx, by - gy)
        
        # teach robot to stay away from placed boxes
        avoid_thres = 0.20  # m -> robot_bumper_half + box_half + some margin
        avoid_weight = 2.0  # ! may tune this 
        for placed_idx in self.placed_boxes:
            pb = self.box_bodies[placed_idx]
            d = math.hypot(rx - pb.position.x, ry - pb.position.y)
            phi -= avoid_weight * max(0.0, avoid_thres - d)

        # when box is in goal AND robot in contact -> penalize to teach disengage
        in_zone = abs(bx - gx) < self.goal_tolerance and abs(by - gy) < self.goal_tolerance
        robot_dist = math.hypot(rx - bx, ry - by)
        if in_zone:
            if robot_dist < self.disengage_radius:
                phi -= 0.2
        else:
            # box not in zone, robot may need to get closer to the box
            phi -= 0.5 * robot_dist
        
        return phi + self._phi_offset
    
    def _set_goal_tol(self, tol: float):
        """
        Runtime override for tolerance -> starts larger then decays linearly over the episodes 
        """
        self.goal_tolerance = tol 

    # def _potential(self):
    #     """
    #     potential function for PBRS 
    #     sums all min dist between boxes and unfilled goals using hungarian algo for assignment 

    #     NOTE: should be rouhgly continuous when a box gets placed since its d is small 
    #     """
    #     unfilled = [g["position"] for g in self.goal_slots if not g["is_filled"]]
    #     unplaced = [(i, b.position) for i, b in enumerate(self.box_bodies) if i not in self.placed_boxes]

    #     if not unfilled or not unplaced:
    #         # done
    #         return 0.0
        
    #     # cost matrix -> using hungarian algo 
    #     # U: unplaced boxes and V: unfilled goals, these are disjoint sets with no internal edges so this should work 
    #     cost = np.array([[math.hypot(p.x - gx, p.y - gy) for gx, gy in unfilled] for _, p in unplaced])  # dist between an unplaced box and every goal 
    #     row_ind, col_ind = linear_sum_assignment(cost)
    #     return -float(cost[row_ind, col_ind].sum())

    # global overhead-map helpers
    def _world_to_global_pixel(self, wx, wy):
        """
        World coords (m) -> (i, j) pixel in the global overhead map
        """

        ppm = self.local_map_pixels_per_meter
        i = int(round(-wy * ppm + self._global_h / 2))  # flip sign since world y up and image i down 
        j = int(round(wx * ppm + self._global_w / 2))
        return i, j

    def _fill_poly_global(self, global_map, world_verts, color):
        """
        Fill a polygon (world-frame [(x,y), ...]) into global_map (modifies in place)
        """
        ij = np.array([self._world_to_global_pixel(x, y) for x, y in world_verts], dtype=np.int32)
        # cv2.fillPoly expects (col, row) = (j, i)
        poly_xy = ij[:, [1, 0]]
        fillPoly(global_map, [poly_xy], color=float(color))

    def _build_robot_disk_channel(self):
        """
        Static (N, N) float32 in {0,1} —> circular mask of the robot's footprint and is centered
        """
        N = self.local_map_pixel_width
        robot_radius_m = self.cfg["robot"]["bumper_width"] / 2
        robot_pixel_radius = robot_radius_m * self.local_map_pixels_per_meter
        cy, cx = N / 2.0, N / 2.0
        y, x = np.ogrid[:N, :N]
        # array of hypoths 
        return ((y + 0.5 - cy)**2 + (x + 0.5 - cx)**2 <= robot_pixel_radius**2).astype(np.float32)

    def _build_global_seg_map(self):
        """
        Global semantic-seg map, packs all entities at distinct gray levels
        Background = 0 (off-arena / walls), then floor, goals, boxes, robot drawn in order
        Returns (global_h, global_w) float32 in [0, 1]
        """
        seg = np.zeros((self._global_h, self._global_w), dtype=np.float32)

        # arena floor
        hw = self.env_width / 2
        hh = self.env_height / 2
        floor_verts = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        self._fill_poly_global(seg, floor_verts, FLOOR_SEG_INDEX / MAX_SEG_INDEX)

        # static obstacle (treated as off-arena)
        if self._static_obs_bounds is not None:
            sx0, sy0, sx1, sy1 = self._static_obs_bounds
            self._fill_poly_global(seg, [(sx0, sy0), (sx1, sy0), (sx1, sy1), (sx0, sy1)], 0.0)

        # unfilled goal slots 
        # ! IMP: drawn before boxes so completed boxes can overlay
        half_side = max(self.box_length, self.box_width) / 2 + self.goal_tolerance
        for g in self.goal_slots:
            if g["is_filled"]:
                continue

            gx, gy = g["position"]
            verts = [(gx - half_side, gy - half_side), (gx + half_side, gy - half_side),
                     (gx + half_side, gy + half_side), (gx - half_side, gy + half_side)]
            self._fill_poly_global(seg, verts, GOAL_AREA_SEG_INDEX / MAX_SEG_INDEX)

        # boxes -> placed / target / unplaced get different intensities
        for i, shape in enumerate(self.box_shapes):
            verts = [shape.body.local_to_world(v) for v in shape.get_vertices()]
            verts = [(v[0], v[1]) for v in verts]

            if i in self.placed_boxes:
                color = COMPLETED_CUBE_SEG_INDEX / MAX_SEG_INDEX
            elif i == self.current_box_idx:
                color = TARGET_CUBE_SEG_INDEX / MAX_SEG_INDEX
            else:
                color = CUBE_SEG_INDEX / MAX_SEG_INDEX
            self._fill_poly_global(seg, verts, color)

        # robot last (sits on top)
        for s in self.space.shapes:
            if isinstance(s, pymunk.Poly) and s.body == self._robot:
                verts = [s.body.local_to_world(v) for v in s.get_vertices()]
                verts = [(v[0], v[1]) for v in verts]
                self._fill_poly_global(seg, verts, ROBOT_SEG_INDEX / MAX_SEG_INDEX)

        return seg

    def _build_global_cspace(self):
        """
        Global free-space mask (bool) for SPFA. True = free, False = blocked.
        Walls + static obstacle + placed boxes, dilated by robot radius.
        """
        # init: outside arena = blocked
        obstacle = np.ones((self._global_h, self._global_w), dtype=np.float32)
        hw = self.env_width / 2
        hh = self.env_height / 2
        self._fill_poly_global(obstacle, [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)], 0.0)

        # static obstacle blocks
        if self._static_obs_bounds is not None:
            sx0, sy0, sx1, sy1 = self._static_obs_bounds
            self._fill_poly_global(obstacle, [(sx0, sy0), (sx1, sy0), (sx1, sy1), (sx0, sy1)], 1.0)

        # placed boxes become obstacles
        for idx in self.placed_boxes:
            shape = self.box_shapes[idx]
            verts = [shape.body.local_to_world(v) for v in shape.get_vertices()]
            verts = [(v[0], v[1]) for v in verts]
            self._fill_poly_global(obstacle, verts, 1.0)

        # dilate by robot radius -> c-space
        dilated = sk_binary_dilation(obstacle.astype(bool), self._cspace_selem)
        return ~dilated

    def _rebuild_cspace(self):
        """
        Rebuild c-space + closest-free index when placed_boxes changes
        """
        sig = frozenset(self.placed_boxes)

        if self._cached_cspace is None or sig != self._cached_placed_signature:
            self._cached_cspace = self._build_global_cspace()
            self._cached_placed_signature = sig

            # closest-free pixel for any (i, j) -> used to snap robot/goal pixels into c-space
            _, idx = distance_transform_edt(
                ~self._cached_cspace, return_distances=True, return_indices=True
            )

            self._cached_closest_free_idx = idx
            self._cached_spfa_goal = None  # invalidate dependent SPFA-to-goal cache
            self._cached_spfa_goal_key = None

            # refresh / build SAMPositionController so SPFA path planning sees
            # the up-to-date occupancy. configuration_space_thin reuses the
            # dilated mask so straight-line shortcuts stay conservative.
            cspace_int = self._cached_cspace.astype(np.int32)
            if self._pos_controller is None:
                robot_radius = self.cfg["robot"]["bumper_width"] / 2
                self._pos_controller = SAMPositionController(
                    cfg=self.cfg,
                    robot_radius=robot_radius,
                    map_width=self.env_width,
                    map_height=self.env_height,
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
        """
        If (i,j) is in obstacle, return nearest free pixel; else return as-is.
        """
        if 0 <= i < self._global_h and 0 <= j < self._global_w and self._cached_cspace[i, j]:
            return i, j
        
        i = int(np.clip(i, 0, self._global_h - 1))
        j = int(np.clip(j, 0, self._global_w - 1))
        return int(self._cached_closest_free_idx[0, i, j]), int(self._cached_closest_free_idx[1, i, j])

    def _spfa_distance(self, src_i, src_j):
        """
        spfr from (src_i, src_j) on the cached c-space 
        Returns dist shape (global_h, global_w) in [0, 1] with unreachable cells set to 1.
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
        """
        Rebuild when goal idx or c-space changes
        """
        key = (self.current_goal_idx, self._cached_placed_signature)
        if self._cached_spfa_goal_key == key:
            return
        
        if self.current_goal_idx is None:
            self._cached_spfa_goal = np.ones((self._global_h, self._global_w), dtype=np.float32)
        else:
            gx, gy = self.goal_slots[self.current_goal_idx]["position"]
            gi, gj = self._world_to_global_pixel(gx, gy)
            gi, gj = self._snap_to_free(gi, gj)
            self._cached_spfa_goal = self._spfa_distance(gi, gj)
        self._cached_spfa_goal_key = key

    def _get_local_map_global(self, global_map, robot_pos, robot_heading, order=0):
        """
        Robot-centric local crop and rotated so robot heading points up (same as benchpush)

        # NOTE: order=0 (nearest) for seg/binary, order=1 (bilinear) for distance fields.
        """
        N = self.local_map_pixel_width
        ppm = self.local_map_pixels_per_meter

        # robot pixel in global
        pi = int(np.floor(-robot_pos[1] * ppm + global_map.shape[0] / 2))
        pj = int(np.floor(robot_pos[0] * ppm + global_map.shape[1] / 2))

        # crop a sqrt(2)*N square around robot
        crop_w = 2 * int(math.ceil(N * math.sqrt(2) / 2))
        half = crop_w // 2
        crop = global_map[pi - half:pi + half, pj - half:pj + half]

        # rotate so heading=0 (+x world) -> up in image (same as all other methods rotations)
        rot = rotate_image(crop, 90 - math.degrees(robot_heading), order=order, reshape=True)

        # center-crop to N x N
        cy, cx = rot.shape[0] // 2, rot.shape[1] // 2
        return rot[cy - N // 2:cy + N // 2, cx - N // 2:cx + N // 2]

    def _build_obs(self):
        """
        Stack (H, W, 5) uint8 -> SAM's CNN input.
        # ch0: seg-map  # ch1: robot-disk  # ch2: SPFA from robot
        # ch3: SPFA to current goal  # ch4: SPFA from current target box
        """
        sz = self.local_map_pixel_width
        rx, ry = self._robot.position
        ra = self._robot.angle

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
        rsi, rsj = self._snap_to_free(rsi, rsj)  # in case robot pix land in obstacle 
        spfa_robot = self._spfa_distance(rsi, rsj)
        spfa_robot_local = self._get_local_map_global(spfa_robot, (rx, ry), ra, order=1)
        spfa_robot_local -= spfa_robot_local.min()  # match benchnpin's get_local_distance_map
        obs[..., 2] = np.clip(spfa_robot_local * 255, 0, 255).astype(np.uint8)

        # ch3: SPFA from current goal to every cell (= distance from cell to goal)
        self._rebuild_spfa_to_goal()
        spfa_goal_local = self._get_local_map_global(self._cached_spfa_goal, (rx, ry), ra, order=1)
        spfa_goal_local -= spfa_goal_local.min()
        obs[..., 3] = np.clip(spfa_goal_local * 255, 0, 255).astype(np.uint8)

        # ch4: SPFA from current target box to every cell (= distance from cell to target box)
        if self.current_box_idx is None:
            spfa_target = np.ones((self._global_h, self._global_w), dtype=np.float32)
        else:
            bx, by = self.box_bodies[self.current_box_idx].position
            tsi, tsj = self._world_to_global_pixel(bx, by)
            tsi, tsj = self._snap_to_free(tsi, tsj)  # box pixel usually sits in obstacle
            spfa_target = self._spfa_distance(tsi, tsj)
        spfa_target_local = self._get_local_map_global(spfa_target, (rx, ry), ra, order=1)
        spfa_target_local -= spfa_target_local.min()
        obs[..., 4] = np.clip(spfa_target_local * 255, 0, 255).astype(np.uint8)

        return obs

    # action decoding & execution
    def _action_idx_to_world(self, action_idx):
        """
        Pixel idx in the local map -> world (x, y) waypoint.
        # NOTE: matches benchnpin
        """
        rx, ry = self._robot.position
        ra = self._robot.angle

        N = self.local_map_pixel_width
        L = self.local_map_width
        ppm = self.local_map_pixels_per_meter

        j = int(action_idx % N)
        i = int(action_idx // N)

        # local meters (robot at origin, facing up)
        x_local = (j / ppm) - (L / 2.0)
        y_local = (L / 2.0) - (i / ppm)

        # local -> world (inverse rotation of the obs rotation)
        c, s = math.cos(ra), math.sin(ra)
        dx_w = c * y_local + s * x_local
        dy_w = s * y_local - c * x_local
        return (rx + dx_w, ry + dy_w)

    def _world_to_action_idx(self, target_x, target_y):
        """
        World (x, y) -> nearest pixel idx in [1, N*N - 1]. Inverse of _action_idx_to_world.
        Targets outside the local map window are clipped to the window edge. Returns
        >= 1 so a moving target never collapses to the 'stay' action (idx 0).
        """
        rx, ry = self._robot.position
        ra = self._robot.angle
        N = self.local_map_pixel_width
        L = self.local_map_width
        ppm = self.local_map_pixels_per_meter

        # invert the local -> world rotation in _action_idx_to_world
        dx_w = target_x - rx
        dy_w = target_y - ry
        s, c = math.sin(ra), math.cos(ra)
        x_local = s * dx_w - c * dy_w
        y_local = c * dx_w + s * dy_w

        j = int(round((x_local + L / 2.0) * ppm))
        i = int(round((L / 2.0 - y_local) * ppm))
        j = max(0, min(N - 1, j))
        i = max(0, min(N - 1, i))
        return max(1, i * N + j)

    @staticmethod
    def _wrap_angle(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def _advance_one_frame(self):
        """
        One render frame of physics + bookkeeping.
        from BoxPushTrainingEnv.step()
        """
        if self.render_each_frame:
            self.render()  # smooth visual playback (visual debugging only)

        gv = R(self._robot.angle) @ [self._linear_cmd, 0]
        self._robot.velocity = Vec2d(float(gv[0]), float(gv[1]))
        self._robot.angular_velocity = self._angular_cmd

        for _ in range(self.steps_per_frame):
            self.space.step(self.physics_dt)

        self._freeze_placed_boxes()

        if not self.episode_discard and self.placed_boxes:
            self._check_placed_box_integrity()

        if not self.episode_discard and not self.episode_done:
            placed_box = self._check_box_placed()
            if placed_box and len(self.placed_boxes) == len(self.goal_slots):
                self.buffer_countdown = 0  # SAM has no reverse-buffer
                self.episode_done = True
                
            if not self.episode_done:
                self._update_task()
            
            if placed_box:
                # ! reset prev potential so no negative shaping at beginning of next subtask 
                self._prev_potential = self._potential()
            
    # OLD: direct turn-then-drive to a single XY target decoded from the pixel
    # action. Replaced by SAMPositionController + _execute_robot_path follower
    # (benchnpin-style; see area_clearing's SAM env). The old impl assumed the
    # policy learned "pixel = direct XY target", which is incompatible with the
    # SPFA-routed multi-waypoint paths benchnpin trains against.
    #
    # def _drive_to_waypoint(self, target_xy):
    #     """
    #     P-controller toward target_xy until reached, t_max_per_action frames elapse, or episode terminates
    #
    #     NOTE: turn then drive controller
    #     Returns: (ministeps, distance_traveled_m, terminated_during_action) -> (int, float, bool)
    #     # ministeps reported here is in render-frames; step() converts to distance-based units.
    #     """
    #     ministeps = 0
    #     terminated = False
    #
    #     align_tol = math.radians(self.heading_align_tol_deg)
    #     start_pos = (self._robot.position.x, self._robot.position.y)
    #     path_len = 0.0
    #     prev_pos = start_pos
    #
    #     for _ in range(self.t_max_per_action):
    #         rx, ry = self._robot.position
    #         ra = self._robot.angle
    #         dx = target_xy[0] - rx
    #         dy = target_xy[1] - ry
    #         dist = math.hypot(dx, dy)
    #         if dist < self.waypoint_reached_tol:
    #             break
    #
    #         target_heading = math.atan2(dy, dx)
    #         heading_err = self._wrap_angle(target_heading - ra)
    #
    #         if abs(heading_err) < align_tol:
    #             self._linear_cmd = min(self.teleop_linear_speed, self.linear_p_gain * dist)
    #         else:
    #             self._linear_cmd = 0.0
    #
    #         self._angular_cmd = max(
    #             -self.teleop_angular_speed,
    #             min(self.teleop_angular_speed, self.angular_p_gain * heading_err),
    #         )
    #
    #         self._advance_one_frame()
    #         ministeps += 1
    #
    #         cur = (self._robot.position.x, self._robot.position.y)
    #         path_len += math.hypot(cur[0] - prev_pos[0], cur[1] - prev_pos[1])
    #         prev_pos = cur
    #
    #         if self.episode_done or self.episode_discard:
    #             terminated = True
    #             break
    #
    #     self._linear_cmd = 0.0
    #     self._angular_cmd = 0.0
    #     return ministeps, path_len, terminated

    def _execute_robot_path(self, path, move_sign):
        """
        Turn-then-drive follower through an SPFA-routed multi-waypoint path
        (path output from SAMPositionController.get_waypoints_to_spatial_action).

        For each waypoint past path[0]:
          - turn in place until |heading_err| < waypoint_turning_threshold
          - drive forward (or reverse on last leg if move_sign < 0) until
            distance < waypoint_moving_threshold
          - advance to next waypoint

        Always ticks at least one frame so physics + rendering progress even if
        the decoded path is degenerate (source ~= target). Total frame budget
        across all waypoints = t_max_per_action * max(1, len(path) - 1) -- a
        safety net only; benchnpin has no per-action cap.

        Returns: (frames_used, distance_traveled, terminated).
        """
        terminated = False
        path_len = 0.0
        prev_pos = (self._robot.position.x, self._robot.position.y)
        frames_used = 0

        # always tick once for degenerate paths -> keeps physics + render alive
        if len(path) < 2:
            self._linear_cmd = 0.0
            self._angular_cmd = 0.0
            self._advance_one_frame()
            frames_used = 1
            return frames_used, 0.0, (self.episode_done or self.episode_discard)

        max_frames = self.t_max_per_action * (len(path) - 1)

        for wp_idx in range(1, len(path)):
            wp_x, wp_y, _ = path[wp_idx]
            is_last = (wp_idx == len(path) - 1)
            leg_sign = move_sign if is_last else 1.0

            while frames_used < max_frames:
                rx, ry = self._robot.position
                ra = self._robot.angle
                dx = wp_x - rx
                dy = wp_y - ry
                dist = math.hypot(dx, dy)

                # for reverse legs, aim the *back* of the robot at the waypoint
                if leg_sign < 0:
                    target_heading = math.atan2(-dy, -dx)
                else:
                    target_heading = math.atan2(dy, dx)
                heading_err = self._wrap_angle(target_heading - ra)

                # waypoint reached -> advance
                if dist < self.waypoint_moving_threshold:
                    break

                # turn-then-drive
                if abs(heading_err) > self.waypoint_turning_threshold:
                    self._linear_cmd = 0.0
                else:
                    speed = min(self.teleop_linear_speed, self.linear_p_gain * dist)
                    self._linear_cmd = leg_sign * speed

                self._angular_cmd = max(
                    -self.teleop_angular_speed,
                    min(self.teleop_angular_speed, self.angular_p_gain * heading_err),
                )

                self._advance_one_frame()
                frames_used += 1

                cur = (self._robot.position.x, self._robot.position.y)
                path_len += math.hypot(cur[0] - prev_pos[0], cur[1] - prev_pos[1])
                prev_pos = cur

                if self.episode_done or self.episode_discard:
                    terminated = True
                    break

            if terminated or frames_used >= max_frames:
                break

        # ! defensive: when the policy picks the robot's own cell, every
        # waypoint can already be within waypoint_moving_threshold and the
        # inner while exits immediately for every wp -> zero physics ticks.
        # Force one frame so reward / done flags are still computed against a
        # real env step (otherwise the env clock just stalls).
        if frames_used == 0:
            self._linear_cmd = 0.0
            self._angular_cmd = 0.0
            self._advance_one_frame()
            frames_used = 1
            terminated = self.episode_done or self.episode_discard

        # ! IMP: zero commands at end so robot doesn't drift between actions
        self._linear_cmd = 0.0
        self._angular_cmd = 0.0
        return frames_used, path_len, terminated

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self._sam_step_count = 0

        self._cached_cspace = None
        self._cached_placed_signature = None
        self._cached_closest_free_idx = None
        self._cached_spfa_goal = None
        self._cached_spfa_goal_key = None

        self._prev_potential = self._potential()
        self._robot_hit_wall = False
        self._hit_placed_in_action = False
        self._episode_knockout_count = 0

        obs = self._build_obs()
        info = {
            "step": self._sam_step_count,
            "skill": self.current_skill,
            "current_box": self.current_box_idx,
            "current_goal": self.current_goal_idx,
            "placed_boxes": list(self.placed_boxes),
            "cumulative_boxes_placed": len(self.placed_boxes),
            "ministeps": 0,
        }
        return obs, info

    def step(self, action):
        """
        action: pixel idx in [0, N*N]

        idx 0 -> stay otherwise pixel -> world waypoint
        """
        if np.isscalar(action):
            action_idx = int(action)
        else:
            action_idx = int(np.asarray(action).reshape(-1)[0])

        prev_placed = len(self.placed_boxes)

        if action_idx == 0:
            self._linear_cmd = 0.0
            self._angular_cmd = 0.0
            self._advance_one_frame()
            distance_traveled = 0.0
        else:
            # OLD: direct turn-then-drive to a single XY target.
            # target_xy = self._action_idx_to_world(action_idx)
            # _, distance_traveled, _ = self._drive_to_waypoint(target_xy)

            # benchnpin-style: pixel idx -> SPFA-routed multi-waypoint path
            # via SAMPositionController, then follow each waypoint.
            self._rebuild_cspace()
            path, move_sign = self._pos_controller.get_waypoints_to_spatial_action(
                robot_initial_position=[float(self._robot.position.x),
                                        float(self._robot.position.y)],
                robot_initial_heading=float(self._robot.angle),
                spatial_action=action_idx,
            )
            _, distance_traveled, _ = self._execute_robot_path(path, move_sign)

        # ! ministeps reported in distance units (matches benchnpin SAM convention)
        # 1 here means a no-op still counts as a ministep for the n-step discount
        ministeps = max(distance_traveled / self.ministep_size, 1.0)

        self._sam_step_count += 1

        # rewards
        placed_delta = len(self.placed_boxes) - prev_placed  # boxes newly placed in this action
        hit_placed = self._hit_placed_in_action
        self._hit_placed_in_action = False  # reset for next action
        if hit_placed:
            self._episode_knockout_count += 1
        reward_task = self.placement_reward * placed_delta
        if self.episode_done:
            reward_task += self.completion_bonus
        if hit_placed:
            reward_task -= self.placed_disturbed_penalty

        # Policy-invariant and pot func uses nearest unfilled goal
        # so the function depends only on s (well-defined across box assignments).
        phi_new = self._potential()
        shaping_pbrs = self.pushing_reward_multiplier * (
            (self.pbrs_gamma ** ministeps) * phi_new - self._prev_potential
        )
        self._prev_potential = phi_new

        # Constant penalty if the robot hit a wall
        # same as benchpush's penalty 
        wall_penalty = self.boundary_penalty if self._robot_hit_wall else 0.0
        self._robot_hit_wall = False  # reset for next action

        reward = reward_task + shaping_pbrs - wall_penalty

        terminated = self.episode_done
        knockout_truncate = self._episode_knockout_count >= self.max_knockouts_per_episode
        truncated = (not terminated) and (
            self._sam_step_count >= self.episode_t_max or knockout_truncate
        )

        obs = self._build_obs()
        info = {
            "step": self._sam_step_count,
            "skill": self.current_skill,
            "current_box": self.current_box_idx,
            "current_goal": self.current_goal_idx,
            "placed_boxes": list(self.placed_boxes),
            "cumulative_boxes_placed": len(self.placed_boxes),
            "ministeps": ministeps,
            "distance_traveled": distance_traveled,
            "placement_delta": placed_delta,
            "hit_placed_box": hit_placed,
            "episode_knockout_count": self._episode_knockout_count,
            "knockout_truncate": knockout_truncate,
            "episode_discard": self.episode_discard,
            "all_placed": self.episode_done,
            # reward decomp for logging
            "reward_task": reward_task,
            "reward_pbrs": shaping_pbrs,
            "reward_wall_penalty": -wall_penalty,
            "phi": phi_new,
        }
        return obs, reward, terminated, truncated, info

    def render(self, mode="human"):
        if mode == "rgb_array":
            super().render(highlight_goal=True, show_goals=True,
                           show_goal_labels=False, show_hud=False, update_display=False)
            return self.get_rgb_array()
        super().render(highlight_goal=True)
        return None
