import math
import numpy as np
import pygame
import pymunk
import torch
from collections import deque
from einops import rearrange
from scipy.ndimage import distance_transform_edt


class ObsBuilder:
    """
    Used for inference time to build the observation dict

    ! Frame convention:
      robot_history / target_history / movable_positions are expressed in the obs-step robot frame (rotated by R(pi/2 - heading) 
      goal_pose / target_pose / robot_pose stay in the WORLD frame 

    Movable map: 3-channel segmented map [robot, target_box, goal_slot] 
        - Can also fall back to the 1-channel binary map (robot + unplaced boxes union)

    ! all unnormalized
    Output dict: (batch dim is 1)
        robot_history: (1, To, 4) [x, y, sin(theta), cos(theta)] in obs-step robot frame
        target_history: (1, To, 2) [x, y] in obs-step robot frame
        goal_pose: (1, 2) [x, y] in WORLD frame
        movable_positions: (1, K, To, 2) [x, y] in obs-step robot frame, K nearest non-target boxes
        static_map: (1, 2, H, W) [binary occ, normalized EDT]; falls back to (1, 1, H, W) if robot_radius is not provided
        movable_map: (1, C, H, W) -> C=3 segmented if goal_half_extent set, else C=1 binary
        box_mask: (1, K) bool. tells which boxes in movable positions is real
        skill_token: (1,) long
        target_pose: (1, 2) WORLD-frame target box xy at obs_step
        robot_pose: (1, 3) WORLD-frame robot pose [x, y, theta] at obs_step
    """
    def __init__(self, occ_size, local_map_width, k_nearest, n_obs_steps,
                 dilate_static=False, robot_radius=None, goal_half_extent=None,
                 to_robot_frame=True, goal_exclusion_radius=0.0):
        """
        args:
            - local_map_width: meters covered by the occ map
            - k_nearest: number of nearest non-target boxes to track
            - n_obs_steps: number of observation steps in history
            - dilate_static: dilate static obstacles by robot radius for c-space
            - robot_radius: robot radius in meters (for dilation kernel)
            - goal_half_extent: meters. half-side of the goal slot rendered into ch2
              of the segmented movable map. Required for the 3-channel map the new
              model expects
            - goal_exclusion_radius: meters. clears a free disk at the goal in the static
              map so placed-box c-space doesn't read the target slot as blocked.
              ! must match the dataset's value or train/eval see different maps
        """
        self.occ_size = occ_size
        self.local_map_width = local_map_width
        self.occ_ppm = occ_size / local_map_width
        self.k_nearest = k_nearest
        self.n_obs_steps = n_obs_steps
        self.dilate_static = dilate_static
        self.goal_half_extent = float(goal_half_extent) if goal_half_extent is not None else None
        self.to_robot_frame = to_robot_frame
        self.goal_exclusion_radius = float(goal_exclusion_radius)

        # robot radius in pixels — needed for EDT normalization on the static map
        # (must match the dataset's clip_dist so train/test stats are aligned).
        self.robot_radius_px = (
            max(1, int(round(robot_radius * self.occ_ppm)))
            if robot_radius is not None else None
        )

        # dilation kernel for c-space inflation of static obstacles
        if dilate_static and robot_radius is not None:
            from scipy.ndimage import binary_dilation
            self._binary_dilation = binary_dilation
            kernel_px = self.robot_radius_px
            y, x = np.ogrid[-kernel_px:kernel_px + 1, -kernel_px:kernel_px + 1]
            self._dilate_kernel = (x**2 + y**2 <= kernel_px**2)
        else:
            self.dilate_static = False

        # history buffers
        self._robot_hist = deque(maxlen=n_obs_steps)  # (4,) per step
        self._target_hist = deque(maxlen=n_obs_steps)  # (2,) per step
        self._img_hist = deque(maxlen=n_obs_steps)  # (H, W, 3) per step, if using RGB history
        self._movable_hist = deque(maxlen=n_obs_steps)  # (K, 2) per step

        # reusable pygame surface for rasterization
        self._occ_surf = None

    def reset(self):
        self._robot_hist.clear()
        self._target_hist.clear()
        self._movable_hist.clear()
        self._img_hist.clear()

    def append_to_buffer(self, robot_pose_4d, target_pos_2d, movable_positions=None, rgb_image=None):
        """
        Adds an observation step into buffers

        args:
            - robot_pose_4d: (4,)
            - target_pos_2d: (2,)
            - movable_positions: (K, 2) [x, y] of K nearest non-target boxes, or None
            - rgb_image: (H, W, 3) RGB image for the current step, or None
        """
        self._robot_hist.append(np.array(robot_pose_4d, dtype=np.float32))
        self._target_hist.append(np.array(target_pos_2d, dtype=np.float32))

        K = self.k_nearest
        if movable_positions is not None:
            self._movable_hist.append(np.array(movable_positions, dtype=np.float32))
        else:
            self._movable_hist.append(np.zeros((K, 2), dtype=np.float32))
        if rgb_image is not None:
            self._img_hist.append(np.array(rgb_image, dtype=np.float32))

    @staticmethod
    def _rotate_xy_to_robot_frame(xy_world, robot_xy, robot_heading):
        """
        (..., 2) world xy -> obs-step robot frame.
        Same rotation as the occ maps and Dataset._to_robot_frame_xy:
        rotate (xy - robot_xy) by R(pi/2 - heading).
        """
        sin_h = math.sin(robot_heading)
        cos_h = math.cos(robot_heading)
        xy_world = np.asarray(xy_world, dtype=np.float32)
        robot_xy = np.asarray(robot_xy, dtype=np.float32)
        dx = xy_world[..., 0] - robot_xy[0]
        dy = xy_world[..., 1] - robot_xy[1]
        # phi = pi/2 - heading -> cos(phi) = sin_h, sin(phi) = cos_h
        x_rf = sin_h * dx - cos_h * dy
        y_rf = cos_h * dx + sin_h * dy
        return np.stack([x_rf, y_rf], axis=-1).astype(np.float32)

    @staticmethod
    def _rotate_robot_4d_to_robot_frame(robot_4d, robot_xy_obs, robot_heading_obs):
        """
        world [x, y, sin(theta), cos(theta)] -> obs-step robot frame.

        Deriv of math below: 
            theta_rf = theta_world + (pi/2 - theta_obs) = (theta_world - theta_obs) + pi/2
            using sin(x + pi/2) = cos(x), cos(x + pi/2) = -sin(x), and the trig difference identities:
                sin(theta_rf) = cos(theta_world - theta_obs) = sin_old*sin_obs + cos_old*cos_obs
                cos(theta_rf) = -sin(theta_world - theta_obs) = cos_old*sin_obs - sin_old*cos_obs
        """
        sin_obs = math.sin(robot_heading_obs)
        cos_obs = math.cos(robot_heading_obs)
        robot_4d = np.asarray(robot_4d, dtype=np.float32)
        xy_rf = ObsBuilder._rotate_xy_to_robot_frame(robot_4d[..., :2], robot_xy_obs, robot_heading_obs)
        sin_old = robot_4d[..., 2]
        cos_old = robot_4d[..., 3]
        sin_new = sin_old * sin_obs + cos_old * cos_obs
        cos_new = cos_old * sin_obs - sin_old * cos_obs
        return np.stack([xy_rf[..., 0], xy_rf[..., 1], sin_new, cos_new], axis=-1).astype(np.float32)

    def _get_occ_surf(self):
        """Lazy-init a reusable pygame surface for occ rasterization"""
        if self._occ_surf is None:
            self._occ_surf = pygame.Surface((self.occ_size, self.occ_size))
        return self._occ_surf

    def _world_to_local_px(self, wx, wy, robot_x, robot_y, robot_angle):
        """
        World coords (m) -> robot-centric pixel coords in the local occ grid.
        Robot is at center of grid, facing upward.
        ! IMP: same rotation convention as training collector
        """
        dx = wx - robot_x
        dy = wy - robot_y
        ra = robot_angle

        # rotate by (pi/2 - heading) so robot faces up in the image
        img_right = dx * math.sin(ra) - dy * math.cos(ra)
        img_fwd = dx * math.cos(ra) + dy * math.sin(ra)
        half = self.occ_size / 2
        col = int(round(half + img_right * self.occ_ppm))
        row = int(round(half - img_fwd * self.occ_ppm))
        return (col, row)

    def _rasterize_shapes(self, shapes, robot_x, robot_y, robot_angle):
        """
        Rasterize pymunk Poly shapes into a robot-centric binary (occ_size, occ_size) uint8 grid.
        """
        surf = self._get_occ_surf()
        surf.fill((0, 0, 0))

        for shape in shapes:
            if not isinstance(shape, pymunk.Poly):
                continue

            world_verts = [shape.body.local_to_world(v) for v in shape.get_vertices()]
            px = [self._world_to_local_px(v[0], v[1], robot_x, robot_y, robot_angle) for v in world_verts]
            if len(px) >= 3:
                pygame.draw.polygon(surf, (255, 255, 255), px)

        arr = pygame.surfarray.array3d(surf)
        return (arr[:, :, 0].T > 0).astype(np.uint8)
    
    def build_static_map(self, space, robot_body, placed_box_shapes, wall_collision_type,
                         goal_pos=None):
        """
        Robot-centric binary occ: walls + static obstacles + placed boxes.
        Optionally dilated by robot radius for c-space.

        goal_pos: (2,) world xy. clears goal_exclusion_radius around it AFTER dilation,
                  matching Dataset._sample_to_data
        """
        rx, ry = robot_body.position
        ra = robot_body.angle

        shapes = []
        for s in space.shapes:
            if not isinstance(s, pymunk.Poly):
                continue

            if getattr(s, "collision_type", -1) == wall_collision_type:
                shapes.append(s)
        shapes.extend(placed_box_shapes)

        grid = self._rasterize_shapes(shapes, rx, ry, ra)

        if self.dilate_static:
            grid = self._binary_dilation(grid, structure=self._dilate_kernel).astype(np.uint8)

        if goal_pos is not None and self.goal_exclusion_radius > 0:
            from trajectory_planner.dataset import carve_goal_disk
            grid = carve_goal_disk(grid, np.asarray(goal_pos, dtype=np.float32),
                                   np.array([rx, ry], dtype=np.float32), ra,
                                   self.occ_size, self.occ_ppm, self.goal_exclusion_radius)

        return grid

    def world_to_global_px(self, wx, wy, env_width, env_height):
        """
        World coords -> global-map pixel (col, row).
        Mirrors the convention used in build_global_static_map: origin at the
        world bottom-left corner (-env_width/2, -env_height/2), col increases
        with x, row increases as y decreases (image-top = world-top).
        """
        ppm = self.occ_ppm
        col = int(round((wx + env_width / 2) * ppm))
        row = int(round((env_height / 2 - wy) * ppm))
        return (col, row)

    def _rasterize_world_shapes_to_grid(self, shapes, env_width, env_height):
        """
        Rasterize world-frame pymunk Poly shapes into a (H, W) uint8 world-frame grid.
        Helper for build_global_static_map; allows separate rasterization passes
        (e.g. walls + static obstacles vs. placed boxes) so dilation can be
        applied selectively.
        """
        ppm = self.occ_ppm
        W_px = int(math.ceil(env_width * ppm))
        H_px = int(math.ceil(env_height * ppm))

        surf = pygame.Surface((W_px, H_px))
        surf.fill((0, 0, 0))
        for shape in shapes:
            if not isinstance(shape, pymunk.Poly):
                continue
            world_verts = [shape.body.local_to_world(v) for v in shape.get_vertices()]
            px = [self.world_to_global_px(v[0], v[1], env_width, env_height)
                  for v in world_verts]
            if len(px) >= 3:
                pygame.draw.polygon(surf, (255, 255, 255), px)
        arr = pygame.surfarray.array3d(surf)
        return (arr[:, :, 0].T > 0).astype(np.uint8)

    def build_global_static_map(self, space, env_width, env_height,
                                placed_box_shapes=None,
                                wall_collision_type=None,
                                dilate=None):
        """
        World-frame binary occupancy of the whole arena.

        Unlike build_static_map (robot-centric local crop), this covers the
        full arena -> SPFA on this grid gives geodesic distances between
        arbitrary world points (needed for SPL).

        Dilation policy: walls + static obstacles are dilated by robot radius
        (c-space inflation for safety). Placed boxes are NOT dilated -> their
        c-space would otherwise invade adjacent unplaced goal slots and make
        SPFA paths to those goals undefined

        Returns: (H, W) uint8, 1 = obstacle, 0 = free.
        Pixel/world conversion: see world_to_global_px.
        """
        # walls + static obstacles -> dilated layer
        wall_shapes = []
        if wall_collision_type is not None:
            for s in space.shapes:
                if not isinstance(s, pymunk.Poly):
                    continue
                if getattr(s, "collision_type", -1) == wall_collision_type:
                    wall_shapes.append(s)
        wall_grid = self._rasterize_world_shapes_to_grid(
            wall_shapes, env_width, env_height
        )
        do_dilate = self.dilate_static if dilate is None else dilate
        if do_dilate and getattr(self, "_dilate_kernel", None) is not None:
            wall_grid = self._binary_dilation(
                wall_grid, structure=self._dilate_kernel
            ).astype(np.uint8)

        # placed boxes -> raw (no dilation, see docstring)
        if placed_box_shapes:
            box_grid = self._rasterize_world_shapes_to_grid(
                list(placed_box_shapes), env_width, env_height
            )
            return np.maximum(wall_grid, box_grid)
        return wall_grid

    def build_movable_map(self, space, robot_body, unplaced_box_shapes):
        """
        Robot-centric binary occ: unplaced boxes + robot. Legacy 1-channel path.
        """
        rx, ry = robot_body.position
        ra = robot_body.angle

        robot_shapes = [s for s in space.shapes if isinstance(s, pymunk.Poly) and s.body == robot_body]

        robot_grid = self._rasterize_shapes(robot_shapes, rx, ry, ra)
        box_grid = self._rasterize_shapes(unplaced_box_shapes, rx, ry, ra)

        return np.maximum(robot_grid, box_grid)

    def _rasterize_world_polygon(self, world_verts, robot_x, robot_y, robot_angle):
        """
        Rasterize a single world-frame polygon (iterable of (x, y)) into a
        robot-centric binary (occ_size, occ_size) uint8 grid.
        """
        surf = self._get_occ_surf()
        surf.fill((0, 0, 0))
        px = [self._world_to_local_px(v[0], v[1], robot_x, robot_y, robot_angle)
              for v in world_verts]
        if len(px) >= 3:
            pygame.draw.polygon(surf, (255, 255, 255), px)
        arr = pygame.surfarray.array3d(surf)
        return (arr[:, :, 0].T > 0).astype(np.uint8)

    def build_segmented_movable_map(self, space, robot_body, target_box_shape, goal_pos):
        """
        3-channel robot-centric segmented map
            ch0: robot footprint
            ch1: target box footprint (only the active target, not other unplaced boxes)
            ch2: goal slot

        returns: (3, H, W) uint8
        """
        if self.goal_half_extent is None:
            raise RuntimeError(
                "ObsBuilder.goal_half_extent must be set in __init__ to build the "
                "3-channel segmented map. Pass goal_half_extent=box_length/2.")
        if target_box_shape is None:
            raise RuntimeError(
                "build_segmented_movable_map requires target_box_shape (the pymunk "
                "Poly of the box currently being navigated/pushed).")

        rx, ry = robot_body.position
        ra = robot_body.angle

        # ch0: robot -> same convention as build_movable_map's robot grid
        robot_shapes = [s for s in space.shapes
                        if isinstance(s, pymunk.Poly) and s.body == robot_body]
        ch_robot = self._rasterize_shapes(robot_shapes, rx, ry, ra)

        # ch1: target box only
        ch_target = self._rasterize_shapes([target_box_shape], rx, ry, ra)

        # ch2: goal slot
        g = self.goal_half_extent
        gx, gy = float(goal_pos[0]), float(goal_pos[1])
        goal_verts_world = [
            (gx - g, gy - g),
            (gx + g, gy - g),
            (gx + g, gy + g),
            (gx - g, gy + g),
        ]
        ch_goal = self._rasterize_world_polygon(goal_verts_world, rx, ry, ra)

        return np.stack([ch_robot, ch_target, ch_goal], axis=0)

    def build(self, space, robot_body,
              placed_box_shapes, unplaced_box_shapes,
              goal_pos, skill_token_int,
              wall_collision_type,
              target_box_shape=None,
              box_mask=None,
              device=None):
        """
        Build full observation dict for the diffusion planner.

        args:
            space: pymunk.Space
            robot_body: pymunk.Body of the robot
            placed_box_shapes: list of pymunk.Poly for placed boxes
            unplaced_box_shapes: list of pymunk.Poly for unplaced non-target boxes
            goal_pos: (2,)
            skill_token_int: int (0=NavigateTo, 1=PushBoxToGoal)
            wall_collision_type: int collision type for walls/static obstacles
            target_box_shape: pymunk.Poly of the active target box. Required for the
                              3-channel segmented movable map (ch1 = target only).
            box_mask: (K,) bool, True if slot is valid. If None, all False

        returns: dict of tensors, all with batch dim 1, unnormalized
        """
        To = self.n_obs_steps
        K = self.k_nearest
        dev = device if device is not None else torch.device("cpu")

        # pad if not enough steps (just repeat first obs)
        while len(self._robot_hist) < To:
            self._robot_hist.appendleft(self._robot_hist[0].copy())
            self._target_hist.appendleft(self._target_hist[0].copy())
            self._movable_hist.appendleft(self._movable_hist[0].copy())

        robot_hist_world = np.stack(list(self._robot_hist), axis=0)
        target_hist_world = np.stack(list(self._target_hist), axis=0)

        movable_stacked = np.stack(list(self._movable_hist), axis=0)
        movable_pos_world = rearrange(movable_stacked, "To K P -> K To P")

        # image history (only present when explicitly captured, e.g. Diffusion Policy)
        img_tensor = None
        if len(self._img_hist) > 0:
            while len(self._img_hist) < To:
                self._img_hist.appendleft(self._img_hist[0].copy())
            img_stack = np.stack(list(self._img_hist), axis=0)  # (To, H, W, C)
            img_tensor = torch.from_numpy(
                rearrange(img_stack.astype(np.float32) / 255.0, "t h w c -> t c h w")
            ).unsqueeze(0).to(dev)  # (1, To, C, H, W)

        static_map = self.build_static_map(space, robot_body, placed_box_shapes,
                                           wall_collision_type, goal_pos=goal_pos)

        # 3-channel segmented map [robot, target_box, goal_slot] 
        if target_box_shape is not None and self.goal_half_extent is not None:
            movable_map = self.build_segmented_movable_map(space, robot_body, target_box_shape, goal_pos)  # (3, H, W)
        else:
            movable_map = self.build_movable_map(space, robot_body, unplaced_box_shapes)  # (H, W)

        if box_mask is None:
            box_mask_arr = np.zeros(K, dtype=bool)  # assumes all boxes not real 
        else:
            box_mask_arr = np.array(box_mask, dtype=bool)

        goal_pos_arr = np.array(goal_pos, dtype=np.float32)

        # obs-step robot pose -> anchors local frame
        obs_robot_4d = robot_hist_world[-1]
        obs_robot_xy = obs_robot_4d[:2].astype(np.float32)
        obs_robot_theta = float(math.atan2(obs_robot_4d[2], obs_robot_4d[3]))
        robot_pose_world = np.array([obs_robot_xy[0], obs_robot_xy[1], obs_robot_theta], dtype=np.float32)

        if self.to_robot_frame:
            robot_hist = self._rotate_robot_4d_to_robot_frame(
                robot_hist_world, obs_robot_xy, obs_robot_theta)  # (To, 4)
            target_hist = self._rotate_xy_to_robot_frame(
                target_hist_world, obs_robot_xy, obs_robot_theta)  # (To, 2)
            movable_pos = self._rotate_xy_to_robot_frame(
                movable_pos_world, obs_robot_xy, obs_robot_theta)  # (K, To, 2)
        else:
            robot_hist = robot_hist_world                          # (To, 4) world frame
            target_hist = target_hist_world                        # (To, 2) world frame
            movable_pos = movable_pos_world                        # (K, To, 2) world frame

        target_current_world = target_hist_world[-1].astype(np.float32)

        # movable_map is (3, H, W) in segmented mode or (H, W) in legacy mode.
        # Add batch dim; only add channel dim for the legacy 2D path.
        movable_map_t = torch.from_numpy(movable_map).float().to(dev)
        if movable_map_t.ndim == 2:
            movable_map_t = movable_map_t.unsqueeze(0)  # (1, H, W)
        movable_map_t = movable_map_t.unsqueeze(0)  # (1, C, H, W)

        # static_map: stack [occupancy, normalized EDT] -> (2, H, W) to match dataset.py
        static_occ = static_map.astype(np.float32)
        if self.robot_radius_px is not None:
            free = (static_occ == 0)
            edt = distance_transform_edt(free).astype(np.float32)
            edt = np.clip(edt / (3.0 * self.robot_radius_px), 0.0, 1.0)
            static_2ch = np.stack([static_occ, edt], axis=0)  # (2, H, W)
        else:
            static_2ch = static_occ[np.newaxis]  # (1, H, W) legacy path

        obs = {
            'robot_history': torch.from_numpy(robot_hist).unsqueeze(0).to(dev),
            'target_history': torch.from_numpy(target_hist).unsqueeze(0).to(dev),
            'goal_pose': torch.from_numpy(goal_pos_arr).unsqueeze(0).to(dev),
            'movable_positions': torch.from_numpy(movable_pos).unsqueeze(0).float().to(dev),
            'static_map': torch.from_numpy(static_2ch).float().unsqueeze(0).to(dev),
            'movable_map': movable_map_t,
            'box_mask': torch.from_numpy(box_mask_arr).unsqueeze(0).to(dev),
            'skill_token': torch.tensor([skill_token_int], dtype=torch.long, device=dev),
            'target_pose': torch.from_numpy(target_current_world).unsqueeze(0).to(dev),
            'robot_pose': torch.from_numpy(robot_pose_world).unsqueeze(0).to(dev),
        }
        if img_tensor is not None:
            obs['image'] = img_tensor  # (1, To, C, H, W)

        return obs
