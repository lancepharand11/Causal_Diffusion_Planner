import argparse
import math
import os
import random

import numpy as np
import pygame
import pymunk
from pymunk import Vec2d
import torch
import yaml

from envs_common.base_env import BaseEnv
from envs_training.training_offline_methods.env import BoxPushTrainingEnv as BoxPushTrainEnv
from envs_common.obs_builder import ObsBuilder
from envs_common.common.controller.position_controller import PositionController
from envs_common.common.renderer import Renderer
from envs_common.common.robot import Robot
from envs_common.common.sim_utils import generate_sim_agent
from trajectory_planner.planner_components.trajectory_decoder import CausalTrajDecoder
import skills.types

# collision types (same as training env)
COL_ROBOT = 1
COL_BOX = 2
COL_WALL = 3

R = lambda theta: np.array(
    [[np.cos(theta), -np.sin(theta)],
     [np.sin(theta),  np.cos(theta)]]
)


class MultiBoxTestEnv(BaseEnv):
    """
    Multi-box test environment base class and shared evaluation loop.

    All test environments inherit this and only override class-level configuration:
        DEFAULT_TEST_CFG — filename of the test config YAML (in envs_test/)
        CAPTION — pygame window caption
        ENV_LABEL — label for summary prints

    Fixed goal slots loaded from a test-specific YAML config.
    N boxes spawned at random positions every episode.

    Inference loop:
        1. Skill decomp: GTSP/TSP Planner OR Greedy assignment (nearest unplaced box to robot -> nearest unassigned goal) 
        2. Build observation via ObsBuilder (placed boxes are in static map)
        3. Sample trajectory from the diffusion planner
        4. Execute via PositionController (one full chunk, then replan)
            - may change this
        5. After each segment: check placement, check placed box integrity
        6. Repeat until all boxes placed or max steps
    """
    # !IMP: subclasses must override
    DEFAULT_TEST_CFG = None
    CAPTION = "Multi-Box Test"
    ENV_LABEL = "Multi-Box"

    VALID_STRATEGIES = {"greedy", "gtsp"}

    def __init__(self, base_cfg_path=None, test_cfg_path=None,
                 goal_tolerance=None, render_on=True,
                 assignment_strategy="greedy",
                 debug_plot_no_guidance=False):
        super().__init__()

        # load base config (arena, robot, box, sim) from training
        if base_cfg_path is None:
            base_cfg_path = os.path.join(
                os.path.dirname(__file__),
                "../envs_training/training_offline_methods/config.yaml",
            )
        with open(base_cfg_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        # test env config has fixed goals + maybe static obstacles
        if test_cfg_path is None:
            test_cfg_path = os.path.join(
                os.path.dirname(__file__), self.DEFAULT_TEST_CFG)
        with open(test_cfg_path, "r") as f:
            self.test_cfg = yaml.safe_load(f)

        self.env_width = self.cfg["arena"]["width"]
        self.env_height = self.cfg["arena"]["height"]
        self.wall_thickness = self.cfg["arena"]["wall_thickness"]

        self.robot_cfg = self.cfg["robot"]
        self.robot = Robot(scale=1, vertices=self.robot_cfg["vertices"])
        self.robot_width = float(self.robot_cfg["bumper_width"])

        self.box_length = self.cfg["box"]["length"]
        self.box_width = self.cfg["box"]["width"]
        self.box_density = self.cfg["box"]["density"]
        self.box_color = tuple(self.cfg["box"]["color"])

        # ! IMP: allow override for testing at tighter/looser tolerances
        self.goal_tolerance = (goal_tolerance if goal_tolerance is not None
                               else self.cfg["goal"]["tolerance"])
        self.goal_margin = 1.5 * self.robot_width
        self.box_margin = 2.0 * self.robot_width

        # test config info 
        self.goal_positions = [tuple(g) for g in self.test_cfg["goals"]]
        self.n_goals = len(self.goal_positions)
        self.static_obstacle_specs = self.test_cfg.get("static_obstacles") or []
        # per-env timeout for the outer plan-step loop; falls back to 600 if the
        # test yaml hasn't set it
        self.max_plan_steps = int(self.test_cfg.get("max_plan_steps", 600))

        if assignment_strategy not in self.VALID_STRATEGIES:
            raise ValueError(f"Unknown assignment_strategy: {assignment_strategy}. "
                             f"Must be one of {self.VALID_STRATEGIES}")
        self.assignment_strategy = assignment_strategy

        # debug-only: when True (and apply_guidance is on at the call site), the
        # eval loop also samples a no-guidance trajectory and stashes it on
        # self.debug_no_guidance_path so it can be drawn for reference. Never executed.
        self.debug_plot_no_guidance = debug_plot_no_guidance

        self.physics_dt = self.cfg["sim"]["physics_dt"]
        self.obs_dt = self.cfg["sim"]["obs_dt"]
        self.render_fps = self.cfg.get("render_fps", 30)
        self.render_dt = 1.0 / self.render_fps
        self.steps_per_frame = int(round(self.render_dt / self.physics_dt))
        self.sim_damping = self.cfg["sim"]["damping"]
        self.sim_iterations = self.cfg["sim"]["iterations"]
        self.sim_gravity = tuple(self.cfg["sim"]["gravity"])

        # rendering
        self.render_scale = self.cfg["render_scale"]
        self.render_on = render_on
        self.renderer = None

        # skills
        self.disengage_radius = self.cfg["skills"]["disengage_radius"]
        # Distance below which we proactively flip to PushBoxToGoal even without contact.
        # Independent of disengage_radius (which is the hysteresis "stay in push" threshold).
        # Defaults to disengage_radius if not in yaml; tune larger to enter push earlier.
        self.skill_switch_threshold = self.cfg["skills"].get(
            "skill_switch_threshold", self.disengage_radius
        )

        # mutable state -> reset() reinits all of these
        self.space = None
        self.step_count = 0
        self.box_shapes = []
        self.box_bodies = []
        self.placed_boxes = set()  # box indices that reached their goal
        self.placed_box_poses = {}  # box_idx -> (x, y, angle)
        self.filled_goals = set()  # goal indices that are filled
        self.assignments = {}  # box_idx -> goal_idx
        self.current_box_idx = None
        self.current_goal_idx = None
        self.current_skill = None
        self.planned_path = None
        # debug-only reference path (no-guidance sample); not executed
        self.debug_no_guidance_path = None
        self.episode_discard = False
        # set by mark_box_placed (e.g. via auto-check inside step()) to signal the
        # test loop to abandon the current plan and replan with updated state
        self.replan_now = False

        if not pygame.get_init():
            pygame.init()
        if not render_on:
            pygame.display.set_mode((1, 1))

    def _create_space(self):
        self.space = pymunk.Space()
        self.space.iterations = self.sim_iterations
        self.space.gravity = self.sim_gravity
        self.space.damping = self.sim_damping

        h_rw = self.space.add_collision_handler(COL_ROBOT, COL_WALL)
        h_rw.pre_solve = self._prevent_boundary_intersection

        h_bw = self.space.add_collision_handler(COL_BOX, COL_WALL)
        h_bw.pre_solve = self._prevent_boundary_intersection

    def _prevent_boundary_intersection(self, arbiter, space, data):
        """
        Reflect velocity and correct penetration at wall boundaries
        """
        normal = arbiter.contact_point_set.normal
        current_velocity = arbiter.shapes[0].body.velocity
        reflection = current_velocity - 2 * current_velocity.dot(normal) * normal
        elasticity = 0.5
        new_velocity = reflection * elasticity

        penetration_depth = arbiter.contact_point_set.points[0].distance
        if penetration_depth < 0:
            arbiter.shapes[0].body.position += normal * penetration_depth

        arbiter.shapes[0].body.velocity = new_velocity
        return True

    def _create_walls(self):
        hw = self.env_width / 2
        hh = self.env_height / 2
        t = self.wall_thickness

        wall_specs = [
            [(-hw - t, -hh - t), (hw + t, -hh - t), (hw + t, -hh), (-hw - t, -hh)],
            [(-hw - t, hh), (hw + t, hh), (hw + t, hh + t), (-hw - t, hh + t)],
            [(-hw - t, -hh), (-hw, -hh), (-hw, hh), (-hw - t, hh)],
            [(hw, -hh), (hw + t, -hh), (hw + t, hh), (hw, hh)],
        ]

        for i, verts in enumerate(wall_specs):
            body = pymunk.Body(body_type=pymunk.Body.STATIC)
            shape = pymunk.Poly(body, verts, radius=0.005)
            shape.elasticity = 0.01
            shape.friction = 1.0
            shape.collision_type = COL_WALL
            shape.color = (140, 155, 155, 255)
            shape.label = "wall"
            self.space.add(body, shape)
            self.register_object(
                f"wall_{i}", skills.types.WallType, body, False,
                (140, 155, 155, 255), (self.env_width, self.wall_thickness),
            )

    def _create_static_obstacles(self):
        """Creates fixed static obstacles from test config"""
        for k, spec in enumerate(self.static_obstacle_specs):
            cx, cy = spec["position"]
            sw, sh = spec["dims"]
            verts = [
                (cx - sw / 2, cy - sh / 2), (cx + sw / 2, cy - sh / 2),
                (cx + sw / 2, cy + sh / 2), (cx - sw / 2, cy + sh / 2),
            ]
            body = pymunk.Body(body_type=pymunk.Body.STATIC)
            shape = pymunk.Poly(body, verts, radius=0.005)
            shape.elasticity = 0.01
            shape.friction = 1.0
            shape.collision_type = COL_WALL
            shape.color = (80, 80, 80, 255)
            shape.label = "obstacle"
            self.space.add(body, shape)
            self.register_object(
                f"static_obstacle_{k}", skills.types.WallType, body, False,
                (80, 80, 80, 255), (sw, sh),
            )

    def _spawn_boxes(self):
        """
        Spawn one box per goal at random positions (away from goals, obstacles, each other)
        """
        n = self.n_goals
        self.box_shapes = []
        self.box_bodies = []

        hw = self.env_width / 2 - self.box_margin
        hh = self.env_height / 2 - self.box_margin

        occupied = list(self.goal_positions)
        if self._robot is not None:
            occupied.append(tuple(self._robot.position))
        for spec in self.static_obstacle_specs:
            occupied.append(tuple(spec["position"]))

        half_l = self.box_length / 2
        half_w = self.box_width / 2
        box_verts = [(-half_l, -half_w), (half_l, -half_w),
                     (half_l, half_w), (-half_l, half_w)]

        # used * 1.8 in training env and had good separation 
        min_sep = max(self.box_length, self.box_width) * 1.8

        placed = 0
        attempts = 0
        while placed < n and attempts < 5000:
            attempts += 1
            bx = random.uniform(-hw, hw)
            by = random.uniform(-hh, hh)

            # avoid static obstacles
            too_close = False
            for spec in self.static_obstacle_specs:
                ox, oy = spec["position"]
                ow, oh = spec["dims"]
                margin = max(self.box_length, self.box_width) / 2 + 0.05
                if (ox - ow / 2 - margin < bx < ox + ow / 2 + margin and
                        oy - oh / 2 - margin < by < oy + oh / 2 + margin):
                    too_close = True
                    break
            if too_close:
                continue

            if any(math.hypot(bx - ox, by - oy) < min_sep for ox, oy in occupied):
                continue

            # angle = random.choice([0.0, math.pi / 2])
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

    def _create_robot(self):
        hw = self.env_width / 2 - self.robot_width
        hh = self.env_height / 2 - self.robot_width
        min_sep = self.robot_width * 2

        occupied = list(self.goal_positions)
        for spec in self.static_obstacle_specs:
            occupied.append(tuple(spec["position"]))

        rx, ry = 0.0, 0.0
        for _ in range(500):
            rx = random.uniform(-hw, hw)
            ry = random.uniform(-hh, hh)

            ok = True
            for spec in self.static_obstacle_specs:
                ox, oy = spec["position"]
                ow, oh = spec["dims"]
                margin = self.robot_width
                if (ox - ow / 2 - margin < rx < ox + ow / 2 + margin and
                        oy - oh / 2 - margin < ry < oy + oh / 2 + margin):
                    ok = False
                    break
            if not ok:
                continue

            if all(math.hypot(rx - ox, ry - oy) > min_sep for ox, oy in occupied):
                break

        heading = random.uniform(0, 2 * math.pi)
        agent_info = {
            "vertices": self.robot.vertices.tolist(),
            "start_pos": (rx, ry, heading),
            "color": (100, 100, 100, 255),
        }
        agent_shape = generate_sim_agent(
            self.space, agent_info,
            body_type=pymunk.Body.KINEMATIC,
            label="agent",
            wheel_vertices_list=self.robot_cfg.get("wheel_vertices"),
            front_bumper_vertices=self.robot_cfg.get("front_bumper_vertices"),
        )
        agent_shape.collision_type = COL_ROBOT
        robot_length = float(self.robot.vertices[:, 0].max() - self.robot.vertices[:, 0].min())
        self.register_robot(agent_shape.body, (robot_length, self.robot_width))

    def compute_next_assignment(self):
        """
        Calls the subtask planner for the next assignment
        returns: (box_idx, goal_idx) or (None, None) if all placed
        """
        if self.assignment_strategy == "greedy":
            return self._greedy_next_assignment()
        elif self.assignment_strategy == "gtsp":
            return self._gtsp_next_assignment()

    def _greedy_next_assignment(self):
        """
        Greedy: nearest unplaced box to robot -> nearest unassigned goal for that box.
        from collector.py
        """
        robot_pos = np.array(self._robot.position)

        best_box, best_dist = None, float("inf")
        for i, body in enumerate(self.box_bodies):
            if i in self.placed_boxes:
                continue
            d = np.linalg.norm(np.array(body.position) - robot_pos)
            if d < best_dist:
                best_dist = d
                best_box = i

        if best_box is None:
            return None, None

        box_pos = np.array(self.box_bodies[best_box].position)
        assigned_goals = set(self.assignments.values())
        best_goal, best_gd = None, float("inf")
        for j in range(self.n_goals):
            if j in assigned_goals:
                continue
            d = np.linalg.norm(np.array(self.goal_positions[j]) - box_pos)
            if d < best_gd:
                best_gd = d
                best_goal = j

        if best_goal is not None:
            self.assignments[best_box] = best_goal

        return best_box, best_goal

    def _gtsp_next_assignment(self):
        """
        TODO: implement GTSP solver
        
        Expected output:
            - ordered list of (box_idx, goal_idx) for all remaining boxes
            - return the first pair and store self.assignments[box_idx] = goal_idx
        """
        raise NotImplementedError(
            "GTSP planner not yet implemented. Use assignment_strategy='greedy'."
        )

    def check_box_at_goal(self, box_idx, goal_idx):
        """
        True if box center is within tolerance of goal AND robot is disengaged.
        The disengage check prevents triggering while the robot is still pushing.
        """
        body = self.box_bodies[box_idx]
        bx, by = body.position
        gx, gy = self.goal_positions[goal_idx]

        # first check if in the zone 
        in_zone = abs(bx - gx) < self.goal_tolerance and abs(by - gy) < self.goal_tolerance
        if not in_zone:
            return False

        # before counting it as placed, robot needs to back away first
        rx, ry = self._robot.position
        dist = math.hypot(rx - bx, ry - by)
        return dist >= self.disengage_radius

    def mark_box_placed(self, box_idx, goal_idx):
        body = self.box_bodies[box_idx]
        self.placed_boxes.add(box_idx)
        self.filled_goals.add(goal_idx)
        self.placed_box_poses[box_idx] = (body.position.x, body.position.y, body.angle)
        # parity w/ training env: clear current target so step()'s auto-check
        # doesn't keep firing on this index until the test loop assigns next
        if box_idx == self.current_box_idx:
            self.current_box_idx = None
            self.current_goal_idx = None
            self.current_skill = None
        # signal the test loop: abandon current (now-stale) plan and replan with
        # updated static_map (this box is now an obstacle, not movable)
        self.replan_now = True

    def _freeze_placed_boxes(self):
        """Zero velocity of placed boxes so they stay -> just in case"""
        for idx in self.placed_boxes:
            b = self.box_bodies[idx]
            b.velocity = Vec2d(0, 0)
            b.angular_velocity = 0

    def check_placed_box_integrity(self):
        """
        Detect if any placed box was disturbed -> flag episode for discard.
        Checks position drift, robot contact, and box-on-box contact (another
        box pushed into a placed box).
        returns: True if discard triggered
        """
        for idx, (px, py, pa) in self.placed_box_poses.items():
            b = self.box_bodies[idx]
            if math.hypot(b.position.x - px, b.position.y - py) > 0.05:
                self.episode_discard = True
                return True
            if self._in_contact_w_robot(b):
                self.episode_discard = True
                return True
            if self._placed_box_hit_by_other_box(b):
                self.episode_discard = True
                return True

        return False

    def _placed_box_hit_by_other_box(self, placed_body):
        """True if any other box is in contact with this placed box."""
        in_contact = [False]

        def check(arbiter):
            for shape in arbiter.shapes:
                if shape.body is placed_body:
                    continue
                if getattr(shape, "collision_type", None) == COL_BOX:
                    in_contact[0] = True

        placed_body.each_arbiter(check)
        return in_contact[0]

    def reset(self, seed=None, options=None):
        self._clear_registries()
        self.step_count = 0
        self.box_shapes = []
        self.box_bodies = []
        self.placed_boxes = set()
        self.placed_box_poses = {}
        self.filled_goals = set()
        self.assignments = {}
        self.current_box_idx = None
        self.current_goal_idx = None
        self.current_skill = None
        self.planned_path = None
        self.debug_no_guidance_path = None
        self.episode_discard = False
        self.replan_now = False

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self._create_space()
        self._create_walls()
        self._create_static_obstacles()
        self._create_robot()
        self._spawn_boxes()

        # build attribute dict with goal regions
        goal_side = max(self.box_length, self.box_width)
        goal_regions = {}
        for j, gpos in enumerate(self.goal_positions):
            goal_regions[f"goal_{j}"] = {
                "type": skills.types.RegionType,
                "color": "green",
                "dims": (goal_side, goal_side),
                "location": gpos,
            }
        self.build_attribute_dict(goal_regions)

        # settle physics -> noticed bench npin did this
        for _ in range(500):
            self.space.step(self.physics_dt)

        # renderer
        total_w = self.env_width + 2 * self.wall_thickness + 0.5
        total_h = self.env_height + 2 * self.wall_thickness + 0.5
        if self.render_on:
            if self.renderer is None:
                self.renderer = Renderer(
                    self.space,
                    env_width=total_w, env_height=total_h,
                    render_scale=self.render_scale,
                    background_color=(245, 245, 245),
                    caption=self.CAPTION,
                    centered=True,
                )
            else:
                self.renderer.reset(new_space=self.space)

        return self.get_world_state()

    def step(self, action):
        """
        Advance sim by one render frame (render_dt seconds).

        args:
            action: (fwd_vel, ang_vel)
        returns:
            state, info
        """
        fwd_vel, ang_vel = action
        self.step_count += 1

        gv = R(self._robot.angle) @ [fwd_vel, 0]
        self._robot.velocity = Vec2d(float(gv[0]), float(gv[1]))
        self._robot.angular_velocity = ang_vel

        for _ in range(self.steps_per_frame):
            self.space.step(self.physics_dt)

        self._freeze_placed_boxes()

        if not self.episode_discard and self.placed_boxes:
            self.check_placed_box_integrity()

        # parity w/ training env: auto-check placement on the current target every step
        # (the outer test loop also checks at segment end, but that's a sparse window)
        if (self.current_box_idx is not None
                and self.current_goal_idx is not None
                and self.current_box_idx not in self.placed_boxes):
            if self.check_box_at_goal(self.current_box_idx, self.current_goal_idx):
                self.mark_box_placed(self.current_box_idx, self.current_goal_idx)

        state = self.get_world_state()
        info = {"step": self.step_count, "discard": self.episode_discard}
        return state, info

    # useful queries
    def get_robot_pose_4d(self):
        """returns: (4,) [x, y, sin(theta), cos(theta)]"""
        x, y = self._robot.position
        a = self._robot.angle
        return np.array([x, y, np.sin(a), np.cos(a)], dtype=np.float32)

    def get_box_pos_2d(self, idx):
        """returns: (2,) [x, y] for box at index idx"""
        b = self.box_bodies[idx]
        return np.array([b.position.x, b.position.y], dtype=np.float32)

    def dist_robot_to_box(self, idx):
        rx, ry = self._robot.position
        bx, by = self.box_bodies[idx].position
        return math.hypot(rx - bx, ry - by)

    def get_k_nearest_unplaced(self, target_box_idx, k):
        """
        Get positions of K nearest unplaced non-target boxes

        returns:
            - positions: (K, 2), padded with 0s for empty slots
            - mask: (K,) bool, True for valid slots
        """
        robot_pos = np.array(self._robot.position)

        candidates = []
        for i, body in enumerate(self.box_bodies):
            if i == target_box_idx or i in self.placed_boxes:
                continue

            pos = np.array([body.position.x, body.position.y], dtype=np.float32)
            dist = np.linalg.norm(pos - robot_pos)
            candidates.append((dist, pos))

        candidates.sort(key=lambda x: x[0])

        positions = np.zeros((k, 2), dtype=np.float32)
        mask = np.zeros(k, dtype=bool)

        for j, (d, pos) in enumerate(candidates[:k]):
            positions[j] = pos
            mask[j] = True

        return positions, mask

    def render(self):
        if not self.render_on or self.renderer is None:
            return

        self.renderer.window.fill(self.renderer.background_color)
        self._draw_goals()
        self._draw_shapes()
        self._draw_planned_path()
        self._draw_hud()
        pygame.display.update()

    def _draw_goals(self):
        half_side = max(self.box_length, self.box_width) / 2 + self.goal_tolerance

        for i, gpos in enumerate(self.goal_positions):
            gx, gy = gpos

            if i in self.filled_goals:
                fill = (0, 200, 0, 160)
                border = (0, 200, 0, 255)
            elif i == self.current_goal_idx:
                fill = (255, 255, 0, 140)
                border = (255, 200, 0, 255)
            else:
                fill = (0, 200, 0, 100)
                border = (0, 200, 0, 255)

            corners = [
                self.renderer.to_pygame((gx - half_side, gy - half_side)),
                self.renderer.to_pygame((gx + half_side, gy - half_side)),
                self.renderer.to_pygame((gx + half_side, gy + half_side)),
                self.renderer.to_pygame((gx - half_side, gy + half_side)),
            ]

            surf = pygame.Surface(
                (int(self.renderer.pygame_w), int(self.renderer.pygame_h)),
                pygame.SRCALPHA,
            )
            pygame.draw.polygon(surf, fill, corners)
            self.renderer.window.blit(surf, (0, 0))
            pygame.draw.polygon(self.renderer.window, border, corners, 2)

            cx, cy = self.renderer.to_pygame((gx, gy))
            font = pygame.font.SysFont(None, 18)
            txt = font.render(f"G{i}", True, (0, 0, 0))
            self.renderer.window.blit(txt, (cx - 8, cy - 7))

    def _draw_shapes(self):
        """Draw pymunk shapes with target box highlighting"""
        static_labels = {"wall", "obstacle"}
        all_poly = [s for s in self.space.shapes if isinstance(s, pymunk.Poly)]
        statics = [s for s in all_poly if getattr(s, "label", "") in static_labels]
        dyn_solid = [s for s in all_poly if getattr(s, "label", "") not in static_labels and not s.sensor]
        dyn_sensor = [s for s in all_poly if getattr(s, "label", "") not in static_labels and s.sensor]

        target_body = None
        if self.current_box_idx is not None:
            target_body = self.box_bodies[self.current_box_idx]

        for shape in statics + dyn_solid + dyn_sensor:
            color = getattr(shape, "color", (128, 128, 128, 255))
            # ! highlight the current target box in light red
            if target_body is not None and shape.body == target_body and not shape.sensor:
                color = (255, 150, 150, 255)
            pts = [self.renderer.to_pygame(shape.body.local_to_world((x, y)))
                   for x, y in shape.get_vertices()]
            pygame.draw.polygon(self.renderer.window, color, pts)

    def _draw_planned_path(self):
        # debug reference (no-guidance sample) drawn underneath in green
        if (self.debug_no_guidance_path is not None
                and len(self.debug_no_guidance_path) >= 2):
            ref_pts = [self.renderer.to_pygame((p[0], p[1]))
                       for p in self.debug_no_guidance_path]
            pygame.draw.lines(self.renderer.window, (0, 180, 0), False, ref_pts, 2)

        if self.planned_path is None or len(self.planned_path) < 2:
            return
        pts = [self.renderer.to_pygame((p[0], p[1])) for p in self.planned_path]
        pygame.draw.lines(self.renderer.window, (160, 60, 200), False, pts, 2)

    def _draw_hud(self):
        font = pygame.font.SysFont(None, 22)
        skill_str = self.current_skill if self.current_skill else "\u2014"
        lines = [
            f"Step {self.step_count}  |  Placed {len(self.placed_boxes)}/{self.n_goals}"
            f"  |  Skill: {skill_str}  |  Tol: {self.goal_tolerance:.3f}m",
        ]
        if self.current_box_idx is not None:
            lines.append(f"Target: box_{self.current_box_idx} -> goal_{self.current_goal_idx}")
        if self.episode_discard:
            lines.append("!!! PLACED BOX DISTURBED \u2014 EPISODE DISCARDED !!!")
        y = 8
        for line in lines:
            txt = font.render(line, True, (10, 10, 10))
            self.renderer.window.blit(txt, (8, y))
            y += 20

    def close(self):
        if self.renderer:
            self.renderer.close()



def evaluate(env_cls, model_type, ckpt_path, n_episodes, apply_guidance, render_on,
             goal_tolerance=None, trained_DDP=True, seed=42,
             assignment_strategy="greedy", debug_plot_no_guidance=False):
    """
    Run multi-box push evaluation with the given env class.

    args:
        - env_cls: MultiBoxTestEnv subclass to instantiate
        - model_type: 'interleave' or 'sequential'
        - ckpt_path: path to diffusion model checkpoint
        - n_episodes: number of test episodes
        - apply_guidance: do guidance based sampling
        - goal_tolerance: override goal tolerance (meters). None = use config default
        - trained_DDP: whether checkpoint was trained with DDP
        - seed: random seed
        - assignment_strategy: 'greedy' or 'gtsp'
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    base_cfg_path = os.path.join(
        os.path.dirname(__file__),
        "../envs_training/training_offline_methods/config.yaml",
    )
    with open(base_cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    render_env = None

    # load model
    from trajectory_planner.eval_config import SequentialEvalConfig, InterleaveEvalConfig

    if model_type == "interleave":
        from trajectory_planner.interleave_diffusion import InterleaveDiffusionPlanner
        eval_cfg = InterleaveEvalConfig(seed=seed)
        policy = InterleaveDiffusionPlanner.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_DDP)
    elif model_type == "sequential":
        from trajectory_planner.sequential_diffusion import SequentialDiffusionPlanner
        eval_cfg = SequentialEvalConfig(seed=seed)
        policy = SequentialDiffusionPlanner.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_DDP)
    elif model_type == "Diffusion Policy":
        from baselines.DiffusionPolicy.policy import DiffusionUnetImagePolicy, EvalConfig
        eval_cfg = EvalConfig()
        policy = DiffusionUnetImagePolicy.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_DDP)
        render_env = BoxPushTrainEnv()
        render_env.reset(seed=eval_cfg.seed)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    policy.model.eval()
    policy.ema_model.eval()
    device = policy.device

    n_params = sum(p.numel() for p in policy.ema_model.parameters())
    print(f"Model params: {n_params:,}")

    env = env_cls(
        base_cfg_path=base_cfg_path,
        goal_tolerance=goal_tolerance,
        render_on=render_on,
        assignment_strategy=assignment_strategy,
        debug_plot_no_guidance=debug_plot_no_guidance,
    )

    occ_cfg = cfg["occ"]
    obs_builder = ObsBuilder(
        occ_size=occ_cfg["local_map_pixel_width"],
        local_map_width=occ_cfg["local_map_width"],
        k_nearest=policy.k_nearest,
        n_obs_steps=policy.n_obs_steps,
        dilate_static=occ_cfg.get("dilate_static", False),
        robot_radius=cfg["robot"]["bumper_width"] / 2,
        # Required for the 3-channel segmented movable map [robot, target_box, goal_slot]
        goal_half_extent=cfg["box"]["length"] / 2.0,
        to_robot_frame=(model_type != "Diffusion Policy"),
    )

    controller = PositionController(
        map_width=cfg["arena"]["width"],
        map_height=cfg["arena"]["height"],
        obs_dt=cfg["sim"]["obs_dt"],
    )

    # timing in the env
    obs_dt = cfg["sim"]["obs_dt"]
    render_dt = 1.0 / cfg.get("render_fps", 30)
    frames_per_segment = int(round(obs_dt / render_dt))
    Tp = policy.n_future_steps
    k_nearest = policy.k_nearest
    # per-env, comes from the test yaml (fallback 600). See <env>_config.yaml.
    max_plan_steps = env.max_plan_steps

    clock = pygame.time.Clock() if render_on else None  # need this to cap frame rate

    successes = 0
    results = []

    def _get_img(render_env):
        """Return a fresh robot-centric RGB crop for Diffusion Policy, else None."""
        if model_type == "Diffusion Policy":
            return _build_local_rgb(_render_clean_global(render_env), render_env)
        return None

    def _render_clean_global(render_env):
        """Render a clean frame with green goal slots but no target highlight, goal labels, or HUD."""
        render_env.render(highlight_goal=False, show_goals=True, show_goal_labels=False,
                        show_hud=False, update_display=False)
        return render_env.get_rgb_array()

    def _build_local_rgb(rgb_global, render_env):
        """
        Robot-centric RGB crop with same rotation as occupancy maps (robot facing up).
        Extracts a rotated crop centered on the robot at the global render resolution.
        """
        from scipy.ndimage import map_coordinates

        rx, ry = env._robot.position
        ra = env._robot.angle

        crop_px = 375  # must match training data resolution (zarr rgb: 375×375)
        half = crop_px / 2.0
        ppm = env.render_scale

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
        pygame_w = render_env.renderer.pygame_w
        pygame_h = render_env.renderer.pygame_h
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

    for ep in range(n_episodes):
        env.reset(seed=seed + ep)
        obs_builder.reset()

        current_box_idx = None
        current_goal_idx = None
        k_mask = np.zeros(k_nearest, dtype=bool)

        done = False
        success = False
        plan_step = 0

        while plan_step < max_plan_steps and not done:
            # cleared each iteration so the flag only persists within one plan execution
            env.replan_now = False

            # pick next box/goal
            if current_box_idx is None or current_box_idx in env.placed_boxes:
                current_box_idx, current_goal_idx = env.compute_next_assignment()
                env.current_box_idx = current_box_idx
                env.current_goal_idx = current_goal_idx

                if current_box_idx is None:
                    success = True
                    done = True
                    break

                # fresh obs buffer for new target
                obs_builder.reset()
                robot_pose = env.get_robot_pose_4d()
                target_pos = env.get_box_pos_2d(current_box_idx)
                k_pos, k_mask = env.get_k_nearest_unplaced(current_box_idx, k_nearest)
                img = _get_img(render_env) if render_env is not None else None
                obs_builder.append_to_buffer(robot_pose, target_pos, k_pos, img)

            plan_step += 1

            # set skill based on robot-to-box distance
            target_pos = env.get_box_pos_2d(current_box_idx)
            _, k_mask = env.get_k_nearest_unplaced(current_box_idx, k_nearest)
            dist_to_box = env.dist_robot_to_box(current_box_idx)

            # Two thresholds:
            #   - skill_switch_threshold = enter PushBoxToGoal (avoids the
            #     "afraid to make contact" failure mode at the pre-push pose since NavigateTo
            #     demos terminate without contact)
            #   - disengage_radius = hysteresis to stay in push once entered
            contact_check = env._in_contact_w_robot(env.box_bodies[current_box_idx])
            if contact_check or dist_to_box < env.skill_switch_threshold:
                skill_token = 1
            elif env.current_skill == "PushBoxToGoal" and dist_to_box < env.disengage_radius:
                skill_token = 1  # PushBoxToGoal
            else:
                skill_token = 0  # NavigateTo

            # ! IMP: new model expects goal_pose = upcoming PUSH goal during both skills
            # matches the next_push_goal data fix 
            goal = np.array(env.goal_positions[current_goal_idx], dtype=np.float32)
            if skill_token == 1:
                env.current_skill = "PushBoxToGoal"
            else:
                env.current_skill = "NavigateTo"

            # build obs
            
            placed_shapes = [env.box_shapes[i] for i in env.placed_boxes]
            unplaced_shapes = [env.box_shapes[i] for i in range(len(env.box_shapes))
                               if i not in env.placed_boxes and i != current_box_idx]
            obs = obs_builder.build(
                space=env.space,
                robot_body=env._robot,
                placed_box_shapes=placed_shapes,
                unplaced_box_shapes=unplaced_shapes,
                goal_pos=goal,
                skill_token_int=skill_token,
                wall_collision_type=COL_WALL,
                target_box_shape=env.box_shapes[current_box_idx],
                box_mask=k_mask,
                device=device,
            )

            # robot_history / target_history / movable_positions are in the obs-step robot frame
            # goal_pose / target_pose / robot_pose stay in world frame
            norm = policy.normalizer.normalize({
                'robot_traj': obs['robot_history'],
                'target_traj': obs['target_history'],
                'movable_positions': obs['movable_positions'],
            })

            # When debug_plot_no_guidance is on with apply_guidance, seed both
            # the guided and no-guidance samples from the same per-plan RNG so
            # the only difference between the two paths is guidance itself.
            # Pattern mirrors single_box_test.py.
            do_compare_sample = bool(debug_plot_no_guidance and apply_guidance)
            cmp_seed = ep * 100000 + plan_step
            gen_main = (torch.Generator(device=device).manual_seed(cmp_seed)
                        if do_compare_sample else None)

            # object future only used in guidance
            robot_future, _ = policy.sample_future_poses(
                robot_history_norm=norm['robot_traj'],
                target_history_norm=norm['target_traj'],
                target_pose=obs['target_pose'],
                goal_pose=obs['goal_pose'],
                robot_pose=obs['robot_pose'],
                movable_positions=norm['movable_positions'],
                static_map=obs['static_map'],
                movable_map=obs['movable_map'],
                box_mask=obs['box_mask'],
                skill_token=obs['skill_token'],
                # apply_guidance=(skill_token == 1),
                apply_guidance=apply_guidance,
                generator=gen_main,
                image=obs['image'], # TODO: add image
            )

            # unnorm traj -> still in obs-step robot frame so rotate xy back to world
            robot_future_unnorm = policy.normalizer.unnormalize(
                {'robot_traj': robot_future}
            )['robot_traj']  # (1, Tp, 4) robot frame

            robot_current = env.get_robot_pose_4d()
            anchor_xy = obs['robot_pose'][0, :2]
            anchor_theta = obs['robot_pose'][0, 2]
            # ! IMP: convert full 4D pose (xy + sin/cos heading) back to world frame.
            robot_future_world = CausalTrajDecoder.from_robot_frame_4d(
                robot_future_unnorm, anchor_xy, anchor_theta)  # (1, Tp, 4) world frame
            future_np = robot_future_world[0].detach().cpu().numpy()
            path, move_signs = controller.convert_waypoints(robot_current, future_np)
            env.planned_path = path

            # Debug: also sample a no-guidance trajectory for visual reference only.
            # Not executed; just drawn alongside the executed (guided) path.
            # Re-seed a fresh Generator with the same cmp_seed so guided and
            # no-guidance samples start from identical initial noise.
            if do_compare_sample:
                gen_ng = torch.Generator(device=device).manual_seed(cmp_seed)
                robot_future_ng, _ = policy.sample_future_poses(
                    robot_history_norm=norm['robot_traj'],
                    target_history_norm=norm['target_traj'],
                    target_pose=obs['target_pose'],
                    goal_pose=obs['goal_pose'],
                    robot_pose=obs['robot_pose'],
                    movable_positions=norm['movable_positions'],
                    static_map=obs['static_map'],
                    movable_map=obs['movable_map'],
                    box_mask=obs['box_mask'],
                    skill_token=obs['skill_token'],
                    apply_guidance=False,
                    generator=gen_ng,
                )
                robot_future_ng_unnorm = policy.normalizer.unnormalize(
                    {'robot_traj': robot_future_ng}
                )['robot_traj']
                robot_future_ng_world = CausalTrajDecoder.from_robot_frame_4d(
                    robot_future_ng_unnorm, anchor_xy, anchor_theta)
                future_ng_np = robot_future_ng_world[0].detach().cpu().numpy()
                ref_path, _ = controller.convert_waypoints(robot_current, future_ng_np)
                env.debug_no_guidance_path = ref_path
            else:
                env.debug_no_guidance_path = None

            # execute full predicted traj
            # controller indexes the planned reference by elapsed plan time so advance t_elapsed once per render
            # reset to 0 at each replan
            t_elapsed = 0.0
            ctrl_dt = 1.0 / env.render_fps
            # ! IMP: zero the slew-rate state at each replan so _prev_v / _prev_w
            # don't carry over from the last plan's tail and yank the controller
            controller.reset()

            for wp_idx in range(Tp):
                # ! may need to tune this, only giving frames_per_segment to reach waypoint
                # which should be fine since this is the same as training
                for _ in range(frames_per_segment):
                    robot_pose_4d = env.get_robot_pose_4d()
                    fwd, ang, dist = controller.compute_control(
                        robot_pose_4d, env.planned_path, t_elapsed, move_signs, dt=ctrl_dt)

                    env.step((fwd, ang))
                    t_elapsed += ctrl_dt

                    if render_on:
                        env.render()
                        clock.tick(env.render_fps)

                    # if dist < controller.arrival_thresh:
                    #     break

                    # if env.replan_now:
                    #     break

                # # placement happened mid-segment -> bail out of wp loop -> replan
                # # avoids robot following the now-stale plan and disturbing the placed box
                # if env.replan_now:
                #     print(f"  box_{current_box_idx} placed at goal_{current_goal_idx}"
                #           f"  ({len(env.placed_boxes)}/{env.n_goals})")
                #     if len(env.placed_boxes) == env.n_goals:
                #         success = True
                #         done = True
                #     break

                # push obs after each segment
                robot_pose = env.get_robot_pose_4d()
                target_pos = env.get_box_pos_2d(current_box_idx)
                k_pos, k_mask = env.get_k_nearest_unplaced(current_box_idx, k_nearest)
                img = _get_img(render_env) if render_env is not None else None
                obs_builder.append_to_buffer(robot_pose, target_pos, k_pos, img)

                # check placement
                if env.check_box_at_goal(current_box_idx, current_goal_idx):
                    env.mark_box_placed(current_box_idx, current_goal_idx)
                    print(f"  box_{current_box_idx} placed at goal_{current_goal_idx}"
                          f"  ({len(env.placed_boxes)}/{env.n_goals})")
                    if len(env.placed_boxes) == env.n_goals:
                        success = True
                        done = True
                        break

                if env.episode_discard:
                    print(f"  !!! Placed box disturbed, episode discarded")
                    done = True
                    break

        if success:
            successes += 1
            results.append(1)
            print(f"  Episode {ep + 1}/{n_episodes}: SUCCESS (plan steps: {plan_step})")
        else:
            results.append(0)
            reason = "discard" if env.episode_discard else "timeout"
            print(f"  Episode {ep + 1}/{n_episodes}: FAIL ({reason})")

    print(f"\n{'='*50}")
    print(f"  Env: {env_cls.ENV_LABEL}  |  Model: {model_type}  |  Assignment: {assignment_strategy}")
    print(f"  Tolerance: {env.goal_tolerance:.4f}m")
    print(f"  Success: {successes}/{n_episodes} ({100 * successes / max(n_episodes, 1):.1f}%)")
    print(f"{'='*50}")

    env.close()
    return results


def make_eval_parser(description="Multi-box push test"):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model_type", type=str, choices=["interleave", "sequential", "Diffusion Policy"], required=True)
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--n_episodes", type=int, default=10)
    parser.add_argument("--render", action="store_true", help="Show pygame rendering")
    parser.add_argument("--apply_guidance", action="store_true", default=False, help="applies guidance based sampling")
    parser.add_argument("--goal_tolerance", type=float, default=None,
                        help="Override goal tolerance in meters (default: use config)")
    parser.add_argument("--trained_ddp", action="store_true", default=True)
    parser.add_argument("--assignment", type=str, choices=["greedy", "gtsp"], default="greedy",
                        help="Box-to-goal assignment strategy (default: greedy)")
    parser.add_argument("--debug_plot_no_guidance", action="store_true", default=False,
                        help="When --apply_guidance is on, also sample (but don't execute) "
                             "a no-guidance trajectory and render it for reference")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def run_from_args(env_cls):
    parser = make_eval_parser(f"{env_cls.ENV_LABEL} multi-box push test")
    args = parser.parse_args()

    evaluate(
        env_cls=env_cls,
        model_type=args.model_type,
        ckpt_path=args.ckpt_path,
        n_episodes=args.n_episodes,
        apply_guidance=args.apply_guidance,
        render_on=args.render,
        goal_tolerance=args.goal_tolerance,
        trained_DDP=args.trained_ddp,
        seed=args.seed,
        assignment_strategy=args.assignment,
        debug_plot_no_guidance=args.debug_plot_no_guidance,
    )
