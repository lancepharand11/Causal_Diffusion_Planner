import math
import numpy as np
import pygame
import pymunk
import torch
from collections import deque
from einops import rearrange


class ObsBuilder:
    """
    For inference time, builds observation dict for diffusion policies 
    Also builds robot-centric local occupancy maps from the env's pymunk space.

    Output dict: (all with batch dim 1 -> ! unnormalized):
        robot_history: (1, To, 4) where [x, y, sin(theta), cos(theta)]
        target_history: (1, To, 2) [x, y]
        goal_pose: (1, 2) [x, y]
        movable_positions: (1, K, To, 2) [x, y] K nearest non-target boxes over past obs steps 
        static_map: (1, 1, H, W) binary occ
        movable_map: (1, 1, H, W) binary occ
        box_mask: (1, K) bool. tells which boxes in movable positions is real
        skill_token: (1,) long
        goal_unnorm: (1, 2) for guidance cost
        target_current_unnorm: (1, 2) for guidance cost
    """
    def __init__(self, occ_size, local_map_width, k_nearest, n_obs_steps,
                 dilate_static=False, robot_radius=None):
        """
        args:
            - local_map_width: meters covered by the occ map
            - k_nearest: number of nearest non-target boxes to track
            - n_obs_steps: number of observation steps in history
            - dilate_static: dilate static obstacles by robot radius for c-space
            - robot_radius: robot radius in meters (for dilation kernel)
        """
        self.occ_size = occ_size
        self.local_map_width = local_map_width
        self.occ_ppm = occ_size / local_map_width
        self.k_nearest = k_nearest
        self.n_obs_steps = n_obs_steps
        self.dilate_static = dilate_static

        # dilation kernel for c-space inflation of static obstacles 
        if dilate_static and robot_radius is not None:
            from scipy.ndimage import binary_dilation
            self._binary_dilation = binary_dilation
            kernel_px = max(1, int(round(robot_radius * self.occ_ppm)))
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
    
    def build_static_map(self, space, robot_body, placed_box_shapes, wall_collision_type):
        """
        Robot-centric binary occ: walls + static obstacles + placed boxes.
        Optionally dilated by robot radius for c-space.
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

        return grid

    def build_movable_map(self, space, robot_body, unplaced_box_shapes):
        """
        Robot-centric binary occ: unplaced boxes + robot.
        """
        rx, ry = robot_body.position
        ra = robot_body.angle

        robot_shapes = [s for s in space.shapes if isinstance(s, pymunk.Poly) and s.body == robot_body]

        robot_grid = self._rasterize_shapes(robot_shapes, rx, ry, ra)
        box_grid = self._rasterize_shapes(unplaced_box_shapes, rx, ry, ra)

        return np.maximum(robot_grid, box_grid)

    def build(self, space, robot_body,
              placed_box_shapes, unplaced_box_shapes,
              goal_pos, skill_token_int,
              wall_collision_type,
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
            box_mask: (K,) bool, True if slot is valid. If None, all False
    
        returns: dict of tensors, all with batch dim 1, unnormalized
        """
        To = self.n_obs_steps
        K = self.k_nearest

        # pad if not enough steps (repeat first observation)
        while len(self._robot_hist) < To:
            self._robot_hist.appendleft(self._robot_hist[0].copy())
            self._target_hist.appendleft(self._target_hist[0].copy())
            self._movable_hist.appendleft(self._movable_hist[0].copy())

        robot_hist = np.stack(list(self._robot_hist), axis=0)  # (To, 4)
        target_hist = np.stack(list(self._target_hist), axis=0)  # (To, 2)

        movable_stacked = np.stack(list(self._movable_hist), axis=0)  # (To, K, 2)
        movable_pos = rearrange(movable_stacked, "To K P -> K To P")

        # image history (only present when explicitly captured, e.g. Diffusion Policy)
        img_tensor = None
        if len(self._img_hist) > 0:
            while len(self._img_hist) < To:
                self._img_hist.appendleft(self._img_hist[0].copy())
            img_stack = np.stack(list(self._img_hist), axis=0)  # (To, H, W, C)
            img_tensor = torch.from_numpy(
                rearrange(img_stack.astype(np.float32) / 255.0, "t h w c -> t c h w")
            ).unsqueeze(0).to(dev)  # (1, To, C, H, W)

        static_map = self.build_static_map(space, robot_body, placed_box_shapes, wall_collision_type)
        movable_map = self.build_movable_map(space, robot_body, unplaced_box_shapes)

        if box_mask is None:
            box_mask_arr = np.zeros(K, dtype=bool)
        else:
            box_mask_arr = np.array(box_mask, dtype=bool)

        goal_pos_arr = np.array(goal_pos, dtype=np.float32)
        target_current = target_hist[-1].copy()  # (2,)

        dev = device if device is not None else torch.device("cpu")

        obs = {
            'robot_history': torch.from_numpy(robot_hist).unsqueeze(0).to(dev),
            'target_history': torch.from_numpy(target_hist).unsqueeze(0).to(dev),
            'goal_pose': torch.from_numpy(goal_pos_arr).unsqueeze(0).to(dev),
            'movable_positions': torch.from_numpy(movable_pos).unsqueeze(0).float().to(dev),
            'static_map': torch.from_numpy(static_map).float().unsqueeze(0).unsqueeze(0).to(dev),
            'movable_map': torch.from_numpy(movable_map).float().unsqueeze(0).unsqueeze(0).to(dev),
            'box_mask': torch.from_numpy(box_mask_arr).unsqueeze(0).to(dev),
            'skill_token': torch.tensor([skill_token_int], dtype=torch.long, device=dev),
            'goal_unnorm': torch.from_numpy(goal_pos_arr.copy()).unsqueeze(0).float().to(dev),
            'target_current_unnorm': torch.from_numpy(target_current).unsqueeze(0).float().to(dev),
        }
        if img_tensor is not None:
            obs['image'] = img_tensor  # (1, To, C, H, W)

        return obs
