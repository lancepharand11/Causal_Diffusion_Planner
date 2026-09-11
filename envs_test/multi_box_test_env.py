import argparse
import math
import os
import random
import time
from collections import deque

import numpy as np
import pygame
import pymunk
from pymunk import Vec2d
import torch
import yaml

from envs_common.base_env import BaseEnv
from envs_training.training_offline_methods.env import BoxPushTrainingEnv as BoxPushTrainEnv
from envs_common.obs_builder import ObsBuilder
from envs_common.common.controller.position_controller import SimPositionController as PositionController
from envs_common.common.renderer import Renderer
from envs_common.common.robot import Robot
from envs_common.common.sim_utils import generate_sim_agent
from envs_test.eval_recorder import EvalRecorder
from envs_test.eval_metrics import SubtaskSnapshot, compute_spl_and_push_eff
from trajectory_planner.planner_components.trajectory_decoder import CausalTrajDecoder
from tsp_planner.planner import TSPPlanner
import skills.types

# collision types (same as training env)
COL_ROBOT = 1
COL_BOX = 2
COL_WALL = 3

# the 5 termination labels
TERMINATION_VALUES = (
    "SUCCESS",  # all boxes placed, none disturbed
    "DISTURB_BY_BOX",  # placed box displaced by the current target box
    "DISTURB_BY_ROBOT",  # placed box displaced by the robot
    "TIMEOUT_WEDGED",  # budget exhausted, current target box immobile
    "TIMEOUT_SLOW",  # budget exhausted while still making progress
)


WEDGE_WINDOW_STEPS = 300  # roughly 10 s for 30 fps rendering
WEDGE_PINNED_FRAC = 0.5  # min share of the window spent on static geometry

R = lambda theta: np.array(
    [[np.cos(theta), -np.sin(theta)],
     [np.sin(theta),  np.cos(theta)]]
)


class MultiBoxTestEnv(BaseEnv):
    """
    Multi-box test environment base class + shared evaluation loop.

    All test envs inherit this and override class-level config:
        DEFAULT_TEST_CFG -> filename of the test config YAML (in envs_test/)
        CAPTION -> pygame window caption
        ENV_LABEL -> label for summary prints

    Fixed goal slots loaded from a test-specific YAML config.
    N boxes spawned at random positions every episode.

    Inference loop:
        1. skill decomp: TSP planner OR greedy assignment (nearest unplaced box to robot -> nearest unassigned goal)
        2. build obs via ObsBuilder (placed boxes baked into static map)
        3. sample traj from the diffusion planner
        4. execute via PositionController (one full chunk, then replan)
        5. after each segment -> check placement, check placed box integrity
        6. repeat until all boxes placed or max steps
    """
    # ! IMP: subclasses must override
    DEFAULT_TEST_CFG = None
    CAPTION = "Multi-Box Test"
    ENV_LABEL = "Multi-Box"

    VALID_STRATEGIES = {"greedy", "tsp"}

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

        # test env config -> fixed goals + maybe static obstacles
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
        # goals declared as {anchor: [x, y], slots: [[i, j], ...]} entries.
        # world pos = anchor + (i, j) * spacing, where
        #   spacing = max(box_l, box_w) + 2*goal_tolerance + goal_spacing_eps
        # -> adjacent slots share an exact edge when eps=0 (the default).
        # ! IMP: nonzero eps is a sub-pixel gap that renders inconsistently via
        # to_pygame's int() truncation -> keep at 0 unless eps is a whole number
        # of render-scale pixels. slot offsets may be floats (e.g. +/-0.5 for
        # symmetric pairs). entry without `slots` collapses to a single goal at the anchor.
        spacing_eps = float(self.test_cfg.get("goal_spacing_eps", 0.0))
        spacing = (max(self.box_length, self.box_width)
                   + 2.0 * self.goal_tolerance + spacing_eps)
        self.goal_positions = []
        for entry in self.test_cfg["goals"]:
            ax, ay = entry["anchor"]
            slots = entry.get("slots", [[0.0, 0.0]])
            for si, sj in slots:
                self.goal_positions.append(
                    (ax + si * spacing, ay + sj * spacing)
                )
        self.n_goals = len(self.goal_positions)
        self.static_obstacle_specs = self.test_cfg.get("static_obstacles") or []
        # per-env timeout for the outer plan-step loop; falls back to 600 if the
        # test yaml hasn't set it
        self.max_plan_steps = int(self.test_cfg.get("max_plan_steps", 600))
        # per-env physical env.step() budget. primary timeout for offline diffusion
        # methods -> uniform across compdiffuser / interleave / sequential / DP so
        # the cap doesn't silently scale with each method's per-plan inner-loop
        # length (CompDiffuser's L_total >> Tp would let it run ~8x more env.steps
        # under a plan_step-only cap). SAM ignores this and uses sam.episode_t_max.
        self.max_env_steps = int(self.test_cfg.get("max_env_steps", 35000))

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
        # distance below which we proactively flip to PushBoxToGoal even w/o contact.
        # independent of disengage_radius (which is the hysteresis "stay in push" threshold).
        # defaults to disengage_radius if not in yaml -> tune larger to enter push earlier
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
        # cached alternating (box_idx, goal_idx) pairs from a single TSP solve at
        # episode start. None until first _tsp_next_assignment call; [] sentinel
        # = TSP failed for this episode, stay on greedy fallback.
        self._tsp_tour_pairs = None

        # eval-recorder bookkeeping (reset per episode)
        self.placement_order = []      # [(box_idx, goal_idx), ...] in placement order
        self.n_robot_wall_hits = 0     # bumped by pymunk begin callback
        self.n_box_wall_hits = 0       # bumped by pymunk begin callback

        # termination classification (reset per episode)
        # dict from _attribute_disturbance or None if no placed box was disturbed
        self.disturb_event = None
        # ring buffer of per-step static-geometry contact for the current target
        # box, for the wedged/slow split
        self._target_pinned_hist = deque(maxlen=WEDGE_WINDOW_STEPS)
        self._target_pinned_box_idx = None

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
        h_rw.begin = self._count_robot_wall_hit

        h_bw = self.space.add_collision_handler(COL_BOX, COL_WALL)
        h_bw.pre_solve = self._prevent_boundary_intersection
        h_bw.begin = self._count_box_wall_hit

    def _count_robot_wall_hit(self, arbiter, space, data):
        self.n_robot_wall_hits += 1
        return True

    def _count_box_wall_hit(self, arbiter, space, data):
        self.n_box_wall_hits += 1
        return True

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
        """Spawn one box per goal at random positions (away from goals, obstacles, each other)"""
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

        # 1.8x in training env gave good separation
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
        # ! IMP: tag the octagon body + bumper w/ COL_ROBOT so the wall handler
        # actually fires on the bumper (otherwise it has collision_type=0 and
        # the bumper drives through walls / static obstacles).
        # wheels are flipped to sensors so they don't collide w/ anything -> a
        # box that squeezed past the bumper corner into the body gap won't get
        # trapped by the wheels on reverse
        for s in agent_shape.body.shapes:
            if s.sensor:
                continue
            if getattr(s, "label", None) == "wheel":
                s.sensor = True
                continue
            s.collision_type = COL_ROBOT
        robot_length = float(self.robot.vertices[:, 0].max() - self.robot.vertices[:, 0].min())
        self.register_robot(agent_shape.body, (robot_length, self.robot_width))

    def compute_next_assignment(self):
        """
        Dispatch to the configured subtask-assignment strategy.
        returns: (box_idx, goal_idx) or (None, None) if all placed
        """
        if self.assignment_strategy == "greedy":
            return self._greedy_next_assignment()
        elif self.assignment_strategy == "tsp":
            return self._tsp_next_assignment()

    def _greedy_next_assignment(self):
        """
        Greedy -> nearest unplaced box to robot, then nearest unassigned goal for that box.
        Same convention as collector.py.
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

    def _tsp_next_assignment(self):
        """
        Solve the TSP once at the start of the episode and cache the ordered
        (box_idx, goal_idx) pairs. Subsequent calls just pop the next pair whose
        box hasn't been placed yet. Falls back to greedy if TSP fails or returns
        a malformed (non-alternating) tour -> e.g. when N boxes != M goals,
        which happens when _spawn_boxes can't fit all boxes in a tight layout.

        Mirrors envs_training/training_offline_methods/env.py so test-time
        ordering matches what SAM/guide-policy saw at train time.
        """
        if self._tsp_tour_pairs is None:
            self._tsp_tour_pairs = self._solve_tsp_tour_or_fallback()

        if not self._tsp_tour_pairs:
            # TSP failed earlier this episode -> stay on greedy
            return self._greedy_next_assignment()

        for box_idx, goal_idx in self._tsp_tour_pairs:
            if box_idx in self.placed_boxes:
                continue
            if box_idx not in self.assignments:
                self.assignments[box_idx] = goal_idx
            return box_idx, goal_idx

        return None, None

    def _solve_tsp_tour_or_fallback(self):
        """
        Run the TSP solver and parse the alternating box->goal tour. Returns
        a list of (box_idx, goal_idx) pairs on success, or an empty list on
        any failure (TSP exception, malformed tour, missing LKH binary, etc.)
        signalling the caller to fall back to greedy for the rest of this episode.
        """
        try:
            planner = TSPPlanner()
            planner.snapshot(self.get_world_state(), self.attribute_dict)
            n_boxes = len(planner.state.boxes)
            n_goals = len(planner.state.goals)
            if n_boxes != n_goals:
                raise RuntimeError(
                    f"TSP requires balanced boxes/goals; got {n_boxes} boxes "
                    f"and {n_goals} goals (likely _spawn_boxes couldn't fit "
                    f"all boxes in the random layout)."
                )

            tour = planner.solve()  # ["start", "box_a", "goal_x", ..., "end"]
            body = tour[1:-1]
            if len(body) % 2 != 0:
                raise RuntimeError(
                    f"TSP returned non-alternating tour of length {len(body)}: {tour}"
                )

            pairs = []
            for i in range(0, len(body), 2):
                a, b = body[i], body[i + 1]
                if not (a.startswith("box_") and b.startswith("goal_")):
                    raise RuntimeError(
                        f"TSP tour pair ({a}, {b}) is not box->goal; tour={tour}"
                    )
                pairs.append((int(a.split("_")[1]), int(b.split("_")[1])))

            print(f"  TSP tour: " + " -> ".join(
                [f"box_{b}@goal_{g}" for b, g in pairs]
            ))
            return pairs
        except Exception as e:
            print(f"  [WARN] TSP failed ({type(e).__name__}: {e}); "
                  f"falling back to greedy for the rest of this episode.")
            return []

    def check_box_at_goal(self, box_idx, goal_idx):
        """
        True if box center is within tolerance of goal AND robot is disengaged.
        ! IMP: disengage check prevents triggering while the robot is still pushing.
        """
        body = self.box_bodies[box_idx]
        bx, by = body.position
        gx, gy = self.goal_positions[goal_idx]

        in_zone = abs(bx - gx) < self.goal_tolerance and abs(by - gy) < self.goal_tolerance
        if not in_zone:
            return False

        # robot needs to back away before we confirm placement
        rx, ry = self._robot.position
        dist = math.hypot(rx - bx, ry - by)
        return dist >= self.disengage_radius

    def mark_box_placed(self, box_idx, goal_idx):
        """
        Record a placement and signal the outer test loop to replan.
        """
        body = self.box_bodies[box_idx]
        # eval-recorder bookkeeping: only append on the FIRST mark for this box
        if box_idx not in self.placed_boxes:
            self.placement_order.append((int(box_idx), int(goal_idx)))
        
        self.placed_boxes.add(box_idx)
        self.filled_goals.add(goal_idx)
        self.placed_box_poses[box_idx] = (body.position.x, body.position.y, body.angle)
        # parity w/ training env -> clear current target so step()'s auto-check
        # doesn't keep firing on this index until the test loop assigns next
        if box_idx == self.current_box_idx:
            self.current_box_idx = None
            self.current_goal_idx = None
            self.current_skill = None
        # signal the test loop -> abandon current (now-stale) plan and replan w/
        # updated static_map (this box is now an obstacle, not movable)
        self.replan_now = True

    def _freeze_placed_boxes(self):
        """Zero velocity of placed boxes so they stay put -> just in case"""
        for idx in self.placed_boxes:
            b = self.box_bodies[idx]
            b.velocity = Vec2d(0, 0)
            b.angular_velocity = 0

    def check_placed_box_integrity(self):
        """Detect if any placed box was knocked OUT of its goal zone -> flag episode for discard"""
        # OLD: failed on any disturbance (position drift > 0.05m, robot contact,
        # or box-on-box contact) -> changed cuz stacked box pushes to goal got marked as discard
        for idx in self.placed_box_poses.keys():
            goal_idx = self.assignments.get(idx)
            if goal_idx is None:
                continue
            b = self.box_bodies[idx]
            gx, gy = self.goal_positions[goal_idx]
            if (abs(b.position.x - gx) >= self.goal_tolerance
                    or abs(b.position.y - gy) >= self.goal_tolerance):
                if self.disturb_event is None:
                    self.disturb_event = self._attribute_disturbance(idx)
                    
                self.episode_discard = True
                return True

        return False

    def _attribute_disturbance(self, box_idx):
        """
        finds who displaced placed box

        returns: dict {box_idx, step, by_target_box, by_robot, contact_seen}
        """
        placed_body = self.box_bodies[box_idx]
        target_body = (self.box_bodies[self.current_box_idx]
                       if self.current_box_idx is not None else None)

        by_robot = self._in_contact_w_robot(placed_body)

        # box-on-box: target box if we know it, else any other box
        hit_target = [False]
        hit_any_box = [False]

        def check(arbiter):
            for shape in arbiter.shapes:
                if shape.body is placed_body:
                    continue
                if getattr(shape, "collision_type", None) == COL_BOX:
                    hit_any_box[0] = True
                    if target_body is not None and shape.body is target_body:
                        hit_target[0] = True

        placed_body.each_arbiter(check)
        by_box = hit_target[0] or (target_body is None and hit_any_box[0])

        contact_seen = by_box or by_robot
        if not contact_seen:
            # contact broke before it could be recorded -> nearest body wins
            # NOTE: just in case
            px, py = placed_body.position
            d_robot = math.hypot(self._robot.position.x - px,
                                 self._robot.position.y - py)
            d_box = (math.hypot(target_body.position.x - px,
                                target_body.position.y - py)
                     if target_body is not None else float("inf"))
            by_box = d_box <= d_robot
            by_robot = not by_box

        return {
            "box_idx": int(box_idx),
            "step": int(self.step_count),
            "by_target_box": bool(by_box),
            "by_robot": bool(by_robot),
            "contact_seen": bool(contact_seen),
        }

    def _target_touching_static(self):
        """True if the current target box is in contact w/ a wall or static obstacle"""
        idx = self.current_box_idx
        if idx is None:
            return False

        body = self.box_bodies[idx]
        # walls and static obstacles are both COL_WALL -> one check covers both
        hit = [False]

        def check(arbiter):
            for shape in arbiter.shapes:
                if shape.body is body:
                    continue
                if getattr(shape, "collision_type", None) == COL_WALL:
                    hit[0] = True

        body.each_arbiter(check)
        return hit[0]

    def _update_target_pinned_hist(self):
        """
        Sample static-geometry contact for the current target box, for the
        wedged/slow timeout split
        """
        idx = self.current_box_idx
        if idx is None:
            return  # between assignments -> keep the last target's history

        if idx != self._target_pinned_box_idx:
            self._target_pinned_hist.clear()
            self._target_pinned_box_idx = idx
        self._target_pinned_hist.append(self._target_touching_static())

    def is_current_target_wedged(self):
        """
        True if the target box sat on static geometry for at least
        WEDGE_PINNED_FRAC of the last WEDGE_WINDOW_STEPS steps.
            - NOTE: a partial window is never wedged, so a freshly assigned
        target doesn't count.
        """
        hist = self._target_pinned_hist
        if len(hist) < hist.maxlen:
            return False

        return (sum(hist) / hist.maxlen) >= WEDGE_PINNED_FRAC

    def classify_termination(self, success):
        """
        Map episode outcome -> one of TERMINATION_VALUES

        args:
            - success: True if every box ended placed at its goal
        returns: one of TERMINATION_VALUES
        """
        if success:
            return "SUCCESS"
        if self.disturb_event is not None:
            return ("DISTURB_BY_BOX" if self.disturb_event["by_target_box"]
                    else "DISTURB_BY_ROBOT")
        if self.episode_discard:
            # discard flagged w/o an attribution record -> use the tie rule
            return "DISTURB_BY_BOX"
        return "TIMEOUT_WEDGED" if self.is_current_target_wedged() else "TIMEOUT_SLOW"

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
        self._tsp_tour_pairs = None

        # eval-recorder bookkeeping
        self.placement_order = []
        self.n_robot_wall_hits = 0
        self.n_box_wall_hits = 0

        # termination classification
        self.disturb_event = None
        self._target_pinned_hist.clear()
        self._target_pinned_box_idx = None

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

        # settle physics -> benchnpin does this too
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
            - action: (fwd_vel, ang_vel)
        returns: (state, info)
        """
        fwd_vel, ang_vel = action
        self.step_count += 1

        gv = R(self._robot.angle) @ [fwd_vel, 0]
        self._robot.velocity = Vec2d(float(gv[0]), float(gv[1]))
        self._robot.angular_velocity = ang_vel

        for _ in range(self.steps_per_frame):
            self.space.step(self.physics_dt)

        self._freeze_placed_boxes()

        # before the placement check -> current_box_idx is still set if this
        # step is the one that places the box
        self._update_target_pinned_hist()

        if not self.episode_discard and self.placed_boxes:
            self.check_placed_box_integrity()

        # parity w/ training env -> auto-check placement on the current target every step
        # (outer test loop also checks at segment end, but that's a sparse window)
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

    def get_all_box_centers(self):
        """returns: (N_boxes, 2) [x, y] centers of all boxes in spawn order"""
        return np.array(
            [[b.position.x, b.position.y] for b in self.box_bodies],
            dtype=np.float32,
        )

    def dist_robot_to_box(self, idx):
        """Euclidean distance from robot to box[idx] in meters"""
        rx, ry = self._robot.position
        bx, by = self.box_bodies[idx].position
        return math.hypot(rx - bx, ry - by)

    def get_k_nearest_unplaced(self, target_box_idx, k):
        """
        Get positions of K nearest unplaced non-target boxes.

        returns:
            - positions: (K, 2), padded w/ 0s for empty slots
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

    def render(self, highlight_goal=True, show_goals=True, show_goal_labels=True,
               show_hud=True, show_path=True, update_display=True):
        """
        Render scene w/ optional overlays. Toggle off for clean RGB capture.
        ! IMP: signature matches the training env so DP train / test rendering paths agree.
        """
        if not self.render_on or self.renderer is None:
            return

        self.renderer.window.fill(self.renderer.background_color)
        if show_goals:
            self._draw_goals(highlight_current=highlight_goal, show_labels=show_goal_labels)
        self._draw_shapes(highlight_target=highlight_goal)
        if show_path:
            self._draw_planned_path()
        if show_hud:
            self._draw_hud()
        if update_display:
            pygame.display.update()

    def get_rgb_array(self, size=None):
        """Current frame as (H, W, 3) uint8. Call after render(update_display=False) for clean capture"""
        return self.renderer.get_rgb_array(size=size)

    def get_local_rgb(self):
        """
        Robot-centric RGB crop matching collector._build_local_rgb (rotated to robot up).
        crop_px = round(local_image_width * render_scale), background fill = 245.
        Used by Diffusion Policy only
        """
        from scipy.ndimage import map_coordinates

        # clean global frame -> no HUD, no path, no target highlight
        self.render(highlight_goal=False, show_goals=True, show_goal_labels=False,
                    show_hud=False, show_path=False, update_display=False)
        rgb_global = self.renderer.get_rgb_array()

        rx, ry = self._robot.position
        ra = self._robot.angle

        local_image_width = float(self.cfg["occ"]["local_image_width"])
        crop_px = int(round(local_image_width * self.render_scale))
        half = crop_px / 2.0
        ppm = self.render_scale

        out_r, out_c = np.mgrid[:crop_px, :crop_px].astype(np.float64)
        local_right = (out_c - half) / ppm
        local_fwd = (half - out_r) / ppm

        sin_a = math.sin(ra)
        cos_a = math.cos(ra)
        dx = local_right * sin_a + local_fwd * cos_a
        dy = -local_right * cos_a + local_fwd * sin_a

        pygame_w = self.renderer.pygame_w
        pygame_h = self.renderer.pygame_h
        g_col = (rx + dx) * ppm + pygame_w / 2.0
        g_row = pygame_h / 2.0 - (ry + dy) * ppm

        coords = [g_row, g_col]
        rgb_local = np.zeros((crop_px, crop_px, 3), dtype=np.uint8)
        for ch in range(3):
            rgb_local[:, :, ch] = map_coordinates(
                rgb_global[:, :, ch], coords,
                order=1, mode='constant', cval=245,
            ).astype(np.uint8)
        return rgb_local

    def _draw_goals(self, highlight_current=True, show_labels=True):
        half_side = max(self.box_length, self.box_width) / 2 + self.goal_tolerance

        for i, gpos in enumerate(self.goal_positions):
            gx, gy = gpos

            if i in self.filled_goals:
                fill = (0, 200, 0, 160)
                border = (0, 200, 0, 255)
            elif highlight_current and i == self.current_goal_idx:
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

            if show_labels:
                cx, cy = self.renderer.to_pygame((gx, gy))
                font = pygame.font.SysFont(None, 18)
                txt = font.render(f"G{i}", True, (0, 0, 0))
                self.renderer.window.blit(txt, (cx - 8, cy - 7))

    def _draw_shapes(self, highlight_target=True):
        """Draw pymunk shapes. Target box highlight toggled off for clean RGB capture"""
        static_labels = {"wall", "obstacle"}
        all_poly = [s for s in self.space.shapes if isinstance(s, pymunk.Poly)]
        statics = [s for s in all_poly if getattr(s, "label", "") in static_labels]
        dyn_solid = [s for s in all_poly if getattr(s, "label", "") not in static_labels and not s.sensor]
        dyn_sensor = [s for s in all_poly if getattr(s, "label", "") not in static_labels and s.sensor]

        target_body = None
        if highlight_target and self.current_box_idx is not None:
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



def _n_wp_inside_crop(traj_rf_xy, local_map_width):
    """
    How many leading waypoints stay inside the obs-step local map crop.
    Anything past the crop edge was predicted with no map evidence under it.

    args:
        - traj_rf_xy: (Tp, 2) planned xy in the obs-step robot frame
        - local_map_width: meters covered by the occ map (crop is centered on the robot)
    returns: int >= 1 -> always execute at least one waypoint so the robot can't stall
    """
    half = float(local_map_width) / 2.0
    inside = (np.abs(traj_rf_xy) <= half).all(axis=-1)  # (Tp,)
    first_out = int(np.argmax(~inside)) if (~inside).any() else len(inside)
    return max(1, first_out)


def evaluate(env_cls, model_type, ckpt_path, n_episodes, apply_guidance, render_on,
             goal_tolerance=None, trained_DDP=True, seed=42,
             assignment_strategy="greedy", debug_plot_no_guidance=False,
             n_comp=None, b_s=40, top_n=5, probe_b_s=4, cfg_scale=2.0,
             guidance_method=None, sam_cfg_path=None,
             eval_out_dir=None, plan_batch_size=1, n_object_samples=1,
             deterministic=False, debug=False,
             n_cost_samples=None, boltzmann_lambda=None, obj_eval_t_frac=None,
             truncate_to_crop=True, n_action_steps=None, plan_select="cost",
             cem_n_samples=64, cem_n_iters=4, cem_n_elite=8, cem_nav_mode="guide",
             start_episode=0):
    """
    Run multi-box push evaluation w/ the given env class.

    args:
        - env_cls: MultiBoxTestEnv subclass to instantiate
        - model_type: 'interleave', 'sequential', 'compdiffuser', 'sam', or 'Diffusion Policy'
        - ckpt_path: path to model checkpoint
        - n_episodes: number of test episodes
        - apply_guidance: do guidance based sampling (interleave / sequential only)
        - goal_tolerance: override goal tolerance (meters). None = use config default
        - trained_DDP: whether checkpoint was trained w/ DDP (diffusion models only)
        - seed: random seed
        - assignment_strategy: 'greedy' or 'tsp'
        - n_comp: # of CompDiffuser chunks to compose. defaults to policy.K.
                  total plan length = n_comp * t_max - (n_comp-1) * h_o.
        - b_s: # of joint candidate trajectories sampled for the real plan
        - top_n: # of best-by-seam-distance candidates blended into the final traj
        - probe_b_s: # of candidates for the cheap "probe" sample used to discover
                     the model's preferred push direction (refines q_g for the real plan).
                     0 -> disable the probe and use the straight-line heuristic.
        - cfg_scale: CFG guidance weight (compdiffuser only)
        - sam_cfg_path: path to SAM env config yaml (obs / action geometry + controller params).
                        defaults to envs_training/training_SAM_policy/config.yaml.
        - plan_batch_size: best-of-N. denoise this many UNGUIDED candidate plans per replan,
                        score each with the guidance cost and execute the lowest-cost one.
                        N>1 overrides apply_guidance. 1 = off
        - n_object_samples: K, interleave only. risk-aware best-of-N -> draw K object
                        chains per robot plan from p(tau_O | tau_R) and rank plans by the
                        mean or CVaR of their K costs (eval_cfg.risk_reduce / cvar_beta)
                        instead of one object sample. 1 = plain best-of-N. Nav replans
                        force K=1 (object is clamped, so the K rows would be identical)
        - deterministic: pin cuDNN's conv algo choice. combined with the per-plan
                        generator this is what makes a seed reproduce
        - start_episode: skip to this 0-indexed episode instead of starting at 0. ep is
                        kept as-is (NOT folded into seed) so both env.reset(seed+ep) and
                        the per-plan cmp_seed match the full run -> replays that episode
                        exactly. ! cem is the exception: its cem_rng carries state across
                        episodes, so a skipped-ahead cem run diverges
        - n_action_steps: execute at most this many leading waypoints per replan, then
                        replan. None = the full predicted horizon. Composes with
                        truncate_to_crop -> executed = min(n_keep, n_action_steps)
        - truncate_to_crop: only execute the waypoints inside the obs-step local map crop,
                        then replan. the tail beyond it had no map evidence under it
        - cem_n_samples / cem_n_iters / cem_n_elite: CEM population, iterations and
                        elite count (model_type='cem' only). Total rollouts per plan
                        = n_samples * n_iters -> sweep these and report the
                        success-vs-compute curve, not one operating point.
        - cem_nav_mode: 'guide' (scripted guide policy for NavigateTo, SPFA-routed ->
                        CEM owns only the push) or 'cem' (CEM drives both modes via
                        reach_cost, no hand-designed navigator). Report both.
                        See trajectory_planner/cem.py.

    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    cem_rng = np.random.default_rng(seed)

    base_cfg_path = os.path.join(
        os.path.dirname(__file__),
        "../envs_training/training_offline_methods/config.yaml",
    )
    with open(base_cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    if model_type == "sam":
        return _evaluate_sam(
            env_cls=env_cls, ckpt_path=ckpt_path, n_episodes=n_episodes,
            render_on=render_on, goal_tolerance=goal_tolerance, seed=seed,
            start_episode=start_episode,
            assignment_strategy=assignment_strategy,
            base_cfg_path=base_cfg_path, sam_cfg_path=sam_cfg_path,
            eval_out_dir=eval_out_dir,
        )

    # CEM baseline has no checkpoint -> reuses InterleaveEvalConfig for the cost
    # knobs + per-term c_* weights so it optimizes the same tradeoff as our guidance.
    # policy is built after env / controller / obs_builder exist (it needs them).
    is_cem = (model_type == "cem")

    # load model
    if is_cem:
        from trajectory_planner.eval_config import InterleaveEvalConfig
        from trajectory_planner.cem import CEMPlanner
        eval_cfg = InterleaveEvalConfig(seed=seed)
        policy = None
    elif model_type == "interleave":
        from trajectory_planner.eval_config import InterleaveEvalConfig
        from trajectory_planner.interleave_diffusion import InterleaveDiffusionPlanner
        eval_cfg = InterleaveEvalConfig(seed=seed)
        policy = InterleaveDiffusionPlanner.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_DDP)
    elif model_type == "interleave_MC_guide":
        # interleave + guidance on a Boltzmann average of K re-noised object evaluations,
        # drawn at a level decoupled from the object sampling chain
        from trajectory_planner.interleave_MC_guide import (
            InterleaveMCGuide, InterleaveMCGuideEvalConfig,
        )
        # ! indep_phase_t left at None -> take whatever the ckpt saved. this planner queries
        #   phase B at a level decoupled from the robot's, so it WANTS the independent-timestep
        #   checkpoints. a tied-timestep ckpt still loads, it just warns and runs off-distribution
        eval_cfg = InterleaveMCGuideEvalConfig(seed=seed)
        policy = InterleaveMCGuide.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_DDP)
    elif model_type == "joint":
        # OLD: base EvalConfig -> joint has no guidance hooks, but best-of-N still needs
        # the cost knobs to RANK candidates, so JointEvalConfig carries them
        from trajectory_planner.eval_config import JointEvalConfig
        from trajectory_planner.joint_diffusion import JointDiffusionPlanner
        eval_cfg = JointEvalConfig(seed=seed)
        policy = JointDiffusionPlanner.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_DDP)
    elif model_type == "joint_guided":
        # joint planner + DPS guidance ablation. Same checkpoint as 'joint',
        # JointGuidedEvalConfig carries the per-term c_* weights + guidance_start_frac
        from trajectory_planner.joint_guid_diffusion import (
            JointGuidedDiffusionPlanner, JointGuidedEvalConfig,
        )
        eval_cfg = JointGuidedEvalConfig(seed=seed)
        policy = JointGuidedDiffusionPlanner.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_DDP)
    elif model_type == "compdiffuser":
        from baselines.CompDiffuser.eval_config import EvalConfig as CompDiffEvalConfig
        from baselines.CompDiffuser.planner import CompDiffuser
        eval_cfg = CompDiffEvalConfig(seed=seed)
        policy = CompDiffuser.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_DDP)
    elif model_type == "Diffusion Policy":
        from baselines.DiffusionPolicy.policy import DiffusionUnetImagePolicy, EvalConfig
        eval_cfg = EvalConfig(seed=seed)
        policy = DiffusionUnetImagePolicy.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_DDP)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # per-step guidance/cost diagnostics. set after load so it works for every model_type
    if debug and policy is not None:
        policy.debug = True

    # interleave_MC_guide knobs. runtime-only (not architecture) so they can be set
    # post-load. None -> keep the config default
    if policy is not None:
        for _name, _val in (("n_cost_samples", n_cost_samples),
                            ("boltzmann_lambda", boltzmann_lambda),
                            ("obj_eval_t_frac", obj_eval_t_frac)):
            if _val is not None and hasattr(policy.eval_cfg, _name):
                setattr(policy.eval_cfg, _name, _val)

    if is_cem:
        # rollouts + cost eval are CPU-side (pymunk + scipy EDT), so no GPU hop
        device = torch.device("cpu")
    else:
        policy.model.eval()
        policy.ema_model.eval()
        # ! DP keeps obs_encoder OUTSIDE model/ema_model, so it stayed in train mode ->
        # dropout active at eval. the 2-phase planners hold their scene encoder inside
        # the model, so this is a no-op for them
        if hasattr(policy, "obs_encoder"):
            policy.obs_encoder.eval()
        device = policy.device

        n_params = sum(p.numel() for p in policy.ema_model.parameters())
        print(f"Model params: {n_params:,}")

    is_dp = (model_type == "Diffusion Policy")

    # planners that can score a batch of finished plans via score_plans
    # ! interleave_MC_guide ranks with the plain single-sample score_plans -> it takes
    #   best-of-N but not the risk-aware K object chains (that K is the guidance ensemble)
    supports_best_of_n = (model_type in ("interleave", "interleave_MC_guide", "joint")) and plan_batch_size > 1
    if plan_batch_size > 1 and not supports_best_of_n:
        print(f"[warn] plan_batch_size={plan_batch_size} ignored for model_type={model_type}")
    # OLD: best-of-N ranked on the last guided step's cost, so it required --apply_guidance.
    # it is now the unguided path -> the cost only ranks finished plans, it never steers them
    elif supports_best_of_n and apply_guidance:
        print(f"[warn] plan_batch_size={plan_batch_size} -> best-of-N runs UNGUIDED. "
              f"guidance disabled for the {plan_batch_size} candidate plans")

    # K > 1 needs p(tau_O | tau_R), which only the interleaved factorization exposes
    if n_object_samples > 1:
        if model_type != "interleave" or not supports_best_of_n:
            print(f"[warn] n_object_samples={n_object_samples} ignored -> needs "
                  f"--model_type interleave with --plan_batch_size > 1")
            n_object_samples = 1
        else:
            print(f"[info] risk-aware best-of-N: N={plan_batch_size} plans x "
                  f"K={n_object_samples} object samples, reduce="
                  f"{getattr(eval_cfg, 'risk_reduce', 'mean')} "
                  f"(cvar_beta={getattr(eval_cfg, 'cvar_beta', None)}). "
                  f"push replans cost N+N*K Phase B fwd/step; nav forces K=1")

    env = env_cls(
        base_cfg_path=base_cfg_path,
        goal_tolerance=goal_tolerance,
        render_on=render_on,
        assignment_strategy=assignment_strategy,
        debug_plot_no_guidance=debug_plot_no_guidance,
    )


    occ_cfg = cfg["occ"]
    needs_full_obs = (model_type != "compdiffuser")

    # CEM reads env state directly and only needs the current-step static map for the
    # SDF -> take the horizon/scene dims off the class, not an instance
    obs_src = CEMPlanner if is_cem else policy

    # DP is now trained on robot-frame trajectories too, so all full-obs planners use robot-frame
    obs_builder = ObsBuilder(
        occ_size=occ_cfg["local_map_pixel_width"],
        local_map_width=occ_cfg["local_map_width"],
        k_nearest=(obs_src.k_nearest if needs_full_obs else 0),
        n_obs_steps=(obs_src.n_obs_steps if needs_full_obs else 1),
        dilate_static=occ_cfg.get("dilate_static", False),
        robot_radius=cfg["robot"]["bumper_width"] / 2,
        # Required for the 3-channel segmented movable map [robot, target_box, goal_slot]
        goal_half_extent=cfg["box"]["length"] / 2.0,
        to_robot_frame=needs_full_obs,
        # ! must match TrainConfig.goal_exclusion_radius the checkpoint was trained with
        goal_exclusion_radius=getattr(eval_cfg, "goal_exclusion_radius", 0.0),
    )
    k_nearest = obs_src.k_nearest if needs_full_obs else 0

    if model_type == "compdiffuser":
        if n_comp is None:
            n_comp = policy.K
        # chunk length is fixed at policy.t_max -> n_comp is the only knob for plan length
        L_total = n_comp * policy.t_max - (n_comp - 1) * policy.h_o
        print(f"CompDiffuser: n_comp={n_comp}, t_max={policy.t_max}, "
              f"h_o={policy.h_o}, L_total={L_total}, "
              f"b_s={b_s}, top_n={top_n}, probe_b_s={probe_b_s}, cfg_scale={cfg_scale}")

    controller = PositionController(
        map_width=cfg["arena"]["width"],
        map_height=cfg["arena"]["height"],
        obs_dt=cfg["sim"]["obs_dt"],
    )

    # timing in the env
    obs_dt = cfg["sim"]["obs_dt"]
    render_dt = 1.0 / cfg.get("render_fps", 30)
    frames_per_segment = int(round(obs_dt / render_dt))

    # CEM needs env + a rollout controller + frames_per_segment, so it's built here
    # rather than in the model-loading block above
    if is_cem:
        policy = CEMPlanner(
            env=env, eval_cfg=eval_cfg, controller_cls=PositionController,
            cfg=cfg, frames_per_segment=frames_per_segment,
            obs_builder=obs_builder,
            n_samples=cem_n_samples, n_iters=cem_n_iters, n_elite=cem_n_elite,
            nav_mode=cem_nav_mode, device=device,
        )
        print(f"CEM: n_samples={cem_n_samples}, n_iters={cem_n_iters}, "
              f"n_elite={cem_n_elite}, nav_mode={cem_nav_mode}, "
              f"rollouts/plan={cem_n_samples * cem_n_iters}")
    # OLD: gated the episode timeout solely on plan_step. one plan_step is
    # very different work across methods (CompDiffuser's max_segments scales
    # with L_total = n_comp * t_max - (n_comp-1) * h_o, while interleave /
    # sequential / DP run just Tp * frames_per_segment env.steps per replan).
    # so the same plan_step cap let CompDiffuser burn ~8x more physical env
    # steps before timing out -> 50k env.steps in a single episode w/o
    # hitting the cap. switched the primary cap to env.step_count, uniform
    # across all offline diffusion methods. plan_step cap kept as a soft
    # safety bound only.
    # max_plan_steps = env.max_plan_steps
    max_plan_steps = env.max_plan_steps
    max_env_steps = env.max_env_steps
    print(f"Diffusion eval: max_env_steps={max_env_steps}, "
          f"max_plan_steps={max_plan_steps} (soft)")

    clock = pygame.time.Clock() if render_on else None  # to cap frame rate

    successes = 0
    results = []

    # eval recorder
    recorder = None
    if eval_out_dir is not None:
        recorder = EvalRecorder(
            out_dir=eval_out_dir,
            model_name=model_type,
            tolerance=env.goal_tolerance,
            n_episodes=n_episodes,
            meta={
                "seed": seed,
                "deterministic": deterministic,
                "plan_batch_size": plan_batch_size,
                "n_object_samples": n_object_samples,
                "truncate_to_crop": truncate_to_crop,
                "n_action_steps": n_action_steps,
                "plan_select": plan_select,
                "assignment_strategy": assignment_strategy,
                "apply_guidance": apply_guidance,
                "guidance_method": guidance_method,
                "n_comp": n_comp, "b_s": b_s, "top_n": top_n,
                "probe_b_s": probe_b_s, "cfg_scale": cfg_scale,
                "env_label": env_cls.ENV_LABEL,
                "n_goals": env.n_goals,  # per-episode total boxes/goals
                "wedge_window_steps": WEDGE_WINDOW_STEPS,
                "wedge_pinned_frac": WEDGE_PINNED_FRAC,
                "env_width": env.env_width, "env_height": env.env_height,
                "occ_ppm": obs_builder.occ_ppm,
                "robot_radius_m": cfg["robot"]["bumper_width"] / 2,
                "box_length_m": cfg["box"]["length"],
                "box_width_m": cfg["box"]["width"],
            },
        )

    def _take_snapshot(step_idx):
        """Snapshot current env state -> SubtaskSnapshot for SPL helper."""
        return SubtaskSnapshot(
            step_idx=step_idx,
            robot_xy=env.get_robot_pose_4d()[:2].copy(),
            box_positions=env.get_all_box_centers(),
            static_map=obs_builder.build_global_static_map(
                space=env.space,
                env_width=env.env_width,
                env_height=env.env_height,
                placed_box_shapes=[env.box_shapes[i] for i in env.placed_boxes],
                wall_collision_type=COL_WALL,
            ),
        )

    # eval-recorder per-episode state
    robot_xy_per_step = []
    skill_per_step = []
    snapshots = []
    # placements already announced this episode -> keyed off env.placement_order so
    # the print fires exactly once per box no matter which path marked it
    placements_printed = []

    def _capture_step():
        """
        Call once per env.step(): log robot xy + skill, snap any new placement
        """
        if recorder is None:
            return

        rxy = env.get_robot_pose_4d()[:2].copy()
        robot_xy_per_step.append(rxy)
        skill_per_step.append(env.current_skill or "NavigateTo")
        recorder.log_step(box_centroids=env.get_all_box_centers(), robot_xy=rxy)
        _capture_placements()

    def _capture_placements():
        """
        Snap any placements that happened since the last call 
        """
        if recorder is None:
            return
        
        while len(snapshots) - 1 < len(env.placement_order):
            snap = _take_snapshot(step_idx=len(robot_xy_per_step))
            snapshots.append(snap)
            recorder.log_box_placement(static_map_after=snap.static_map)

    def _report_placements():
        """
        Print any placement recorded since the last call. Called per frame so a
        box marked by step()'s auto-check is announced at the frame it happened,
        not at the next segment end (where check_box_at_goal may already be False
        again -> placement went unprinted and the count jumped by 2).
        """
        while len(placements_printed) < len(env.placement_order):
            box_i, goal_i = env.placement_order[len(placements_printed)]
            placements_printed.append((box_i, goal_i))
            print(f"  box_{box_i} placed at goal_{goal_i}"
                  f"  ({len(placements_printed)}/{env.n_goals})")

    # robot-centric RGB crop is only needed when DP was trained WITH the RGB ResNet.
    # Gating on policy.no_image_obs too lets a no_image_obs=True checkpoint run on
    # headless SLURM nodes (no renderer, no SDL display) without a crash here.
    dp_needs_rgb = is_dp and not getattr(policy, 'no_image_obs', False)
    def _capture_rgb():
        return env.get_local_rgb() if dp_needs_rgb else None

    for ep in range(start_episode, n_episodes):
        env.reset(seed=seed + ep)

        if needs_full_obs:
            obs_builder.reset()

        cem_nfe_total = 0
        if is_cem:
            policy.reset()  # drop warm-start mean across episodes

        current_box_idx = None
        current_goal_idx = None
        k_mask = np.zeros(k_nearest, dtype=bool) if k_nearest > 0 else np.zeros(0, dtype=bool)

        done = False
        success = False
        plan_step = 0

        # reset per-episode trace state -> clear in place so closures stay bound
        robot_xy_per_step.clear()
        skill_per_step.clear()
        snapshots.clear()
        placements_printed.clear()
        if recorder is not None:
            recorder.start_episode(
                episode=ep, seed=seed + ep, n_boxes_total=env.n_goals,
                goal_positions_xy=np.array(env.goal_positions, dtype=np.float32),
                box_initial_positions_xy=env.get_all_box_centers(),
                initial_static_map=obs_builder.build_global_static_map(
                    space=env.space,
                    env_width=env.env_width, env_height=env.env_height,
                    placed_box_shapes=[],
                    wall_collision_type=COL_WALL,
                ),
            )
            snapshots.append(_take_snapshot(step_idx=0))

        while env.step_count < max_env_steps and plan_step < max_plan_steps and not done:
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

                # fresh obs buffer for new target (skipped for compdiffuser)
                if needs_full_obs:
                    obs_builder.reset()
                    robot_pose = env.get_robot_pose_4d()
                    target_pos = env.get_box_pos_2d(current_box_idx)
                    k_pos, k_mask = env.get_k_nearest_unplaced(current_box_idx, k_nearest)
                    obs_builder.append_to_buffer(robot_pose, target_pos, k_pos,
                                                 rgb_image=_capture_rgb())

            plan_step += 1

            # current skill -> drives both compdiffuser HUD and obs_builder conditioning
            target_pos = env.get_box_pos_2d(current_box_idx)
            dist_to_box = env.dist_robot_to_box(current_box_idx)

            # two thresholds:
            #   - skill_switch_threshold = enter PushBoxToGoal (avoids the
            #     "afraid to make contact" failure mode at the pre-push pose since NavigateTo
            #     demos terminate w/o contact)
            #   - disengage_radius = hysteresis to stay in push once entered
            contact_check = env._in_contact_w_robot(env.box_bodies[current_box_idx])
            if contact_check or dist_to_box < env.skill_switch_threshold:
                skill_token = 1  # PushBoxToGoal
            elif env.current_skill == "PushBoxToGoal" and dist_to_box < env.disengage_radius:
                skill_token = 1
            else:
                skill_token = 0  # NavigateTo
            env.current_skill = "PushBoxToGoal" if skill_token == 1 else "NavigateTo"
            goal = np.array(env.goal_positions[current_goal_idx], dtype=np.float32)

            robot_current = env.get_robot_pose_4d()

            if model_type == "compdiffuser":
                # 6D state per frame: [robot_x, robot_y, sin theta, cos theta, box_x, box_y]
                box_2d = env.get_box_pos_2d(current_box_idx)
                q_s = np.concatenate([robot_current, box_2d]).astype(np.float32)
                q_s_t = torch.from_numpy(q_s).to(device)

                def _build_q_g(push_unit_np):
                    """
                    6D end state: box at goal, robot disengage_radius behind goal in push dir.
                    Heading aligned w/ push (robot reverses straight back during disengage).
                    """
                    robot_end_xy = goal - push_unit_np * env.disengage_radius
                    heading_g = math.atan2(float(push_unit_np[1]), float(push_unit_np[0]))
                    return np.array([
                        robot_end_xy[0], robot_end_xy[1],
                        math.sin(heading_g), math.cos(heading_g),
                        goal[0], goal[1],
                    ], dtype=np.float32)

                def _push_dir_from_tau(tau):
                    """
                    Read the model's actual push direction from a sampled tau.
                    Looks at box velocity in the last `lookback` frames before the box
                    first enters the goal zone (or the end of the trajectory).

                    returns: unit vec, or None if box never moves (caller falls back)
                    """
                    box_xy = tau[:, 4:6].detach().cpu().numpy()
                    d_to_goal = np.linalg.norm(box_xy - goal[None, :], axis=1)
                    in_zone = d_to_goal < (env.goal_tolerance + 0.05)
                    arrival = int(np.argmax(in_zone)) if in_zone.any() else len(box_xy) - 1
                    lookback = min(8, max(1, arrival))
                    push_vec = box_xy[arrival] - box_xy[arrival - lookback]
                    n = float(np.linalg.norm(push_vec))
                    return (push_vec / n).astype(np.float32) if n > 1e-3 else None

                # initial straight-line heuristic
                push_dir = goal - box_2d
                push_dist = float(np.linalg.norm(push_dir))
                if push_dist > 1e-6:
                    push_unit = push_dir / push_dist
                else:
                    # box already at goal -> fall back to current robot heading
                    push_unit = np.array([robot_current[3], robot_current[2]], dtype=np.float32)

                # ! cheap probe to read off the model's preferred push direction
                # then real plan w/ corrected q_g. in obstacle-free space goal - box
                # is right but w/ obstacles the model may push the box around them
                # and approach the goal from a different angle
                if probe_b_s > 0 and push_dist > 1e-6:
                    q_g_probe = _build_q_g(push_unit)
                    tau_probe, _, _ = policy.sample_future_poses(
                        q_s=q_s_t,
                        q_g=torch.from_numpy(q_g_probe).to(device),
                        n_comp=n_comp, b_s=probe_b_s, top_n=1,
                        cfg_scale=cfg_scale,
                    )
                    refined = _push_dir_from_tau(tau_probe)
                    if refined is not None:
                        push_unit = refined

                q_g = _build_q_g(push_unit)
                _t0_inf = time.perf_counter()
                tau_comp, _, _ = policy.sample_future_poses(
                    q_s=q_s_t,
                    q_g=torch.from_numpy(q_g).to(device),
                    n_comp=n_comp, b_s=b_s, top_n=top_n,
                    cfg_scale=cfg_scale,
                )
                if recorder is not None:
                    recorder.log_inference_ms((time.perf_counter() - _t0_inf) * 1000.0)
                # tau_comp: (L_comp, 6) WORLD frame, already un-normalized
                # only robot dims feed the controller -> box predictions dropped from execution
                future_np = tau_comp[:, :policy.robot_dim].detach().cpu().numpy()  # (L_comp, 4)
                env.debug_no_guidance_path = None
            else:
                _, k_mask = env.get_k_nearest_unplaced(current_box_idx, k_nearest)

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

                # robot_history / target_history / movable_positions are in the obs-step robot frame.
                # For trajectory_planner baselines goal_pose / target_pose / robot_pose stay
                # in world frame (rotated internally). DP doesn't consume target_pose/robot_pose
                # at all, but it does use goal_pose -> rotate it into the obs-step robot frame
                # so it matches what the policy's normalizer was fit on.
                if is_dp:
                    anchor_xy_np = obs['robot_pose'][0, :2].detach().cpu().numpy()
                    anchor_theta_np = float(obs['robot_pose'][0, 2].item())
                    goal_world_np = obs['goal_pose'][0].detach().cpu().numpy()
                    goal_rf_np = ObsBuilder._rotate_xy_to_robot_frame(
                        goal_world_np, anchor_xy_np, anchor_theta_np)
                    obs['goal_pose'] = (torch.from_numpy(goal_rf_np)
                                        .unsqueeze(0)
                                        .to(obs['goal_pose'].device))

            # CEM: no normalizer, no learned model -> plans in world frame straight
            # off the obs. Sits inside the same _t0_inf window as every other method
            # so the recorded latency is directly comparable.
            if is_cem:
                _t0_inf = time.perf_counter()
                future_np, cem_info = policy.plan(
                    obs=obs, box_idx=current_box_idx,
                    skill_token=skill_token, rng=cem_rng,
                )
                if recorder is not None:
                    recorder.log_inference_ms((time.perf_counter() - _t0_inf) * 1000.0)
                cem_nfe_total += cem_info['nfe']
                env.debug_no_guidance_path = None
            elif needs_full_obs:
                norm = policy.normalizer.normalize({
                    'robot_traj': obs['robot_history'],
                    'target_traj': obs['target_history'],
                    'movable_positions': obs['movable_positions'],
                })

                # When debug_plot_no_guidance is on with apply_guidance, seed both
                # the guided and no-guidance samples from the same per-plan RNG so
                # the only difference between the two paths is guidance itself.
                # DP has no guidance, so the compare sample is disabled for it.
                do_compare_sample = bool(debug_plot_no_guidance and apply_guidance) and not is_dp
                # OLD: generator=None unless comparing -> noise came from the global RNG, so it
                # depended on every draw before it. now a pure fn of (seed, ep, plan_step)
                cmp_seed = seed + ep * 100000 + plan_step
                gen_main = torch.Generator(device=device).manual_seed(cmp_seed)

                # OLD: n_plan = plan_batch_size if (supports_best_of_n and apply_guidance) else 1
                # best-of-N no longer piggybacks on guidance -> it IS the unguided path
                n_plan = plan_batch_size if supports_best_of_n else 1
                plan_cost_std = plan_cost_best = None
                plan_spread_m = obj_spread_m = obj_spread_within_m = None

                _t0_inf = time.perf_counter()
                if model_type in ("interleave", "interleave_MC_guide", "joint"):
                    # replicate the obs, denoise n_plan candidates, execute the cheapest.
                    # each candidate gets its own init noise from randn((n_plan, Tp, D))
                    tile = lambda x: x.expand(n_plan, *x.shape[1:])
                    sfp_kwargs = dict(
                        robot_history_norm=tile(norm['robot_traj']),
                        target_history_norm=tile(norm['target_traj']),
                        target_pose=tile(obs['target_pose']),
                        goal_pose=tile(obs['goal_pose']),
                        robot_pose=tile(obs['robot_pose']),
                        movable_positions=tile(norm['movable_positions']),
                        static_map=tile(obs['static_map']),
                        movable_map=tile(obs['movable_map']),
                        box_mask=tile(obs['box_mask']),
                        skill_token=tile(obs['skill_token']),
                        # best-of-N is unguided by construction -> guidance only ranks
                        apply_guidance=(apply_guidance and n_plan == 1),
                        generator=gen_main,
                    )
                    # joint has no guidance path -> its signature takes no guidance_method
                    if model_type in ("interleave", "interleave_MC_guide"):
                        sfp_kwargs['guidance_method'] = guidance_method
                        # K object samples per robot plan -> best-of-N path only
                        if n_plan > 1:
                            sfp_kwargs['n_object_samples'] = n_object_samples
                    if n_plan > 1:
                        # OLD: object_future discarded -> needed for obj spread
                        robot_future, object_future, plan_cost = policy.sample_future_poses(
                            **sfp_kwargs, best_of_n=True)
                        best = int(torch.argmin(plan_cost).item())
                        plan_cost_std = float(plan_cost.std().item())
                        plan_cost_best = float(plan_cost[best].item())
                        # spread across the N candidates BEFORE selection, in meters
                        unnorm = policy.normalizer.unnormalize
                        rf_m = unnorm({'robot_traj': robot_future})['robot_traj'][..., :2]
                        of_m = unnorm({'target_traj': object_future})['target_traj']
                        plan_spread_m = float(rf_m.std(dim=0).mean().item())
                        # OLD: obj_spread_m = float(of_m.std(dim=0).mean().item())
                        # object rows are (N*K) now -> split the two variances instead of
                        # letting std(dim=0) blend them. K collapses to 1 on nav
                        k_obj = of_m.shape[0] // rf_m.shape[0]
                        if k_obj > 1:
                            of_nk = of_m.view(rf_m.shape[0], k_obj, *of_m.shape[1:])
                            obj_spread_within_m = float(of_nk.std(dim=1).mean().item())
                            obj_spread_m = float(of_nk.mean(dim=1).std(dim=0).mean().item())
                        else:
                            obj_spread_within_m = None
                            obj_spread_m = float(of_m.std(dim=0).mean().item())

                        # alternative ranking: predicted final object position closest to its
                        # goal. uses only the model's own object prediction -> no cost terms
                        if plan_select == "obj_goal":
                            of_w = CausalTrajDecoder.from_robot_frame(
                                of_m, obs['robot_pose'][:, None, :2],
                                obs['robot_pose'][:, None, 2])
                            d_goal = (of_w[:, -1] - obs['goal_pose']).norm(dim=-1)  # (N*K,)
                            if k_obj > 1:
                                d_goal = d_goal.view(rf_m.shape[0], k_obj).mean(dim=1)
                            best = int(torch.argmin(d_goal).item())
                            plan_cost_best = float(plan_cost[best].item())
                        robot_future = robot_future[best:best + 1]
                    else:
                        robot_future, _ = policy.sample_future_poses(**sfp_kwargs)
                elif is_dp:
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
                        image=obs.get('image'),  # None when policy.no_image_obs=True
                        apply_guidance=apply_guidance,
                        generator=gen_main,
                    )
                else:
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
                        apply_guidance=apply_guidance,
                        generator=gen_main,
                    )
                if recorder is not None:
                    recorder.log_inference_ms((time.perf_counter() - _t0_inf) * 1000.0)
                    if plan_cost_std is not None:
                        recorder.log_plan_cost(plan_cost_std, plan_cost_best)
                    if plan_spread_m is not None:
                        recorder.log_plan_spread(plan_spread_m, obj_spread_m,
                                                 obj_spread_within_m)

                # unnormalize traj -> all full-obs planners (DP, interleave, sequential)
                # now output robot-frame trajectories; rotate back to world
                robot_future_unnorm = policy.normalizer.unnormalize(
                    {'robot_traj': robot_future}
                )['robot_traj']  # (1, Tp, 4)
                anchor_xy = obs['robot_pose'][0, :2]
                anchor_theta = obs['robot_pose'][0, 2]
                robot_future_world = CausalTrajDecoder.from_robot_frame_4d(
                    robot_future_unnorm, anchor_xy, anchor_theta)
                if is_dp:
                    start = policy.n_obs_steps - 1
                    end = start + policy.n_action_steps
                    future_np = robot_future_world[0, start:end].detach().cpu().numpy()
                    rf_xy = robot_future_unnorm[0, start:end, :2].detach().cpu().numpy()
                else:
                    future_np = robot_future_world[0].detach().cpu().numpy()
                    rf_xy = robot_future_unnorm[0, :, :2].detach().cpu().numpy()

                # drop the tail that leaves the local map crop -> replan from there instead
                if truncate_to_crop:
                    n_keep = _n_wp_inside_crop(rf_xy, obs_builder.local_map_width)
                    future_np = future_np[:n_keep]

                # cap the executed prefix -> shorter open-loop stretches, more replanning
                if n_action_steps is not None:
                    future_np = future_np[:max(1, int(n_action_steps))]

                # debug-only no-guidance reference (not executed)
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
            # controller indexes the planned reference by elapsed plan time -> advance t_elapsed once per render
            # reset to 0 at each replan
            t_elapsed = 0.0
            ctrl_dt = 1.0 / env.render_fps
            # ! IMP: zero the slew-rate state at each replan so _prev_v / _prev_w
            # don't carry over from the last plan's tail and yank the controller
            controller.reset()

            if model_type == "compdiffuser":
                # heading predictions dropped -> pure-pursuit on XY-only path
                # smoother than per-waypoint P-control on the curvy paths the
                # composed-chunk planner produces (no cosine-gate stalling at each bend)
                # prepend robot's current xy so the path starts at the actual robot
                # pose if it has drifted from future_np[0]
                path_xy = np.concatenate([
                    robot_current[None, :2].astype(np.float32),
                    future_np[:, :2].astype(np.float32),
                ], axis=0)
                env.planned_path = path_xy

                # lookahead ~ 1-2 robot widths -> tune if cornering looks wrong
                L_d = 0.08
                # cap segments so an episode can't hang on a path the robot
                # can't physically follow. +5 over predicted length
                max_segments = len(future_np) + 5

                for _ in range(max_segments):
                    seg_arrived = False
                    for _ in range(frames_per_segment):
                        robot_pose_4d = env.get_robot_pose_4d()
                        fwd, ang, dist = controller.compute_control_pure_pursuit(
                            robot_pose_4d, path_xy, lookahead_dist=L_d, dt=ctrl_dt)

                        env.step((fwd, ang))
                        _capture_step()
                        _report_placements()

                        if render_on:
                            env.render()
                            clock.tick(env.render_fps)

                        if dist < controller.arrival_thresh:
                            seg_arrived = True
                            break

                        # could reach in loop for longer horizon plans like CompDiff
                        if env.step_count >= max_env_steps:
                            done = True
                            break

                    # OLD: re-checked check_box_at_goal + called mark_box_placed again here.
                    # step()'s per-frame auto-check already marks it, so this either fired a
                    # 2nd time (dup print) or not at all when the robot had closed back inside
                    # disengage_radius (silent placement -> next count jumped by 2).
                    # marking + printing now both happen per frame, this just checks for done.
                    # if env.check_box_at_goal(current_box_idx, current_goal_idx):
                    #     env.mark_box_placed(current_box_idx, current_goal_idx)
                    #     _capture_placements()
                    #     print(f"  box_{current_box_idx} placed at goal_{current_goal_idx}"
                    #           f"  ({len(env.placed_boxes)}/{env.n_goals})")
                    if len(env.placed_boxes) == env.n_goals:
                        success = True
                        done = True
                        break

                    if env.episode_discard:
                        print(f"  !!! Placed box disturbed, episode discarded")
                        done = True
                        break

                    if done:
                        break

                    if seg_arrived:
                        break
            else:
                path, move_signs = controller.convert_waypoints(robot_current, future_np)
                env.planned_path = path

                for wp_idx in range(len(future_np)):
                    # ! may need to tune this, only giving frames_per_segment to reach waypoint
                    # which should be fine since this is the same as training
                    for _ in range(frames_per_segment):
                        robot_pose_4d = env.get_robot_pose_4d()
                        fwd, ang, dist = controller.compute_control(
                            robot_pose_4d, env.planned_path, t_elapsed, move_signs, dt=ctrl_dt)

                        env.step((fwd, ang))
                        _capture_step()
                        _report_placements()
                        t_elapsed += ctrl_dt

                        if render_on:
                            env.render()
                            clock.tick(env.render_fps)

                        # if dist < controller.arrival_thresh:
                        #     break

                        # if env.replan_now:
                        #     break

                        # uniform env.step budget across diffusion methods ->
                        # check inside the frame loop so we don't overshoot by
                        # a full waypoint segment before terminating
                        if env.step_count >= max_env_steps:
                            done = True
                            break

                    if done:  # env-step budget exhausted in inner frame loop
                        break

                    # # placement happened mid-segment -> bail out of wp loop -> replan
                    # # avoids robot following the now-stale plan and disturbing the placed box
                    # if env.replan_now:
                    #     print(f"  box_{current_box_idx} placed at goal_{current_goal_idx}"
                    #           f"  ({len(env.placed_boxes)}/{env.n_goals})")
                    #     if len(env.placed_boxes) == env.n_goals:
                    #         success = True
                    #         done = True
                    #     break

                    # push obs after each segment (skipped for compdiffuser)
                    if needs_full_obs:
                        robot_pose = env.get_robot_pose_4d()
                        target_pos = env.get_box_pos_2d(current_box_idx)
                        k_pos, k_mask = env.get_k_nearest_unplaced(current_box_idx, k_nearest)
                        obs_builder.append_to_buffer(robot_pose, target_pos, k_pos,
                                                     rgb_image=_capture_rgb())

                    # OLD: re-checked check_box_at_goal + called mark_box_placed again here.
                    # step()'s per-frame auto-check already marks it, so this either fired a
                    # 2nd time (dup print) or not at all when the robot had closed back inside
                    # disengage_radius (silent placement -> next count jumped by 2).
                    # marking + printing now both happen per frame, this just checks for done.
                    # if env.check_box_at_goal(current_box_idx, current_goal_idx):
                    #     env.mark_box_placed(current_box_idx, current_goal_idx)
                    #     _capture_placements()
                    #     print(f"  box_{current_box_idx} placed at goal_{current_goal_idx}"
                    #           f"  ({len(env.placed_boxes)}/{env.n_goals})")
                    if len(env.placed_boxes) == env.n_goals:
                        success = True
                        done = True
                        break

                    if env.episode_discard:
                        print(f"  !!! Placed box disturbed, episode discarded")
                        done = True
                        break

        # classify before the recorder block so it prints even w/o a recorder
        termination = env.classify_termination(success)

        if success:
            successes += 1
            results.append(1)
            print(f"  Episode {ep + 1}/{n_episodes}: SUCCESS (plan steps: {plan_step})")
        else:
            results.append(0)
            print(f"  Episode {ep + 1}/{n_episodes}: FAIL ({termination})")

        # hardware-independent compute measure -> a reviewer can't argue this away
        # with "just parallelize the rollouts" the way they can with wall-clock.
        # counted in env.step() equivalents, so directly comparable to step_count.
        if is_cem:
            print(f"    CEM forward-model calls (env.step equivalents): "
                  f"{cem_nfe_total:,}  vs executed env steps {env.step_count:,}")

        if recorder is not None:
            _capture_placements()  # defensive: catch any placement not yet snapshotted

            if success:
                failure_mode = None
            elif env.episode_discard:
                failure_mode = "placed_box_knocked"
            else:
                failure_mode = "timeout"

            spl_per_box, push_eff_per_box, _ = compute_spl_and_push_eff(
                snapshots=snapshots,
                placement_order=env.placement_order,
                goal_positions_xy=np.array(env.goal_positions, dtype=np.float32),
                robot_xy_per_step=(np.array(robot_xy_per_step)
                                   if robot_xy_per_step else np.zeros((0, 2))),
                skill_per_step=skill_per_step,
                env_width=env.env_width, env_height=env.env_height,
                ppm=obs_builder.occ_ppm,
                world_to_px_fn=obs_builder.world_to_global_px,
            )

            if len(robot_xy_per_step) >= 2:
                arr = np.asarray(robot_xy_per_step)
                total_robot_dist = float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum())
            else:
                total_robot_dist = 0.0

            recorder.end_episode(
                success=success,
                failure_mode=failure_mode,
                termination=termination,
                steps=env.step_count,
                total_robot_dist=total_robot_dist,
                boxes_placed=len(env.placed_boxes),
                placement_order=env.placement_order,
                spl_per_box=spl_per_box,
                push_eff_per_box=push_eff_per_box,
                wall_collisions_robot=env.n_robot_wall_hits,
                wall_collisions_object=env.n_box_wall_hits,
            )

    print(f"\n{'='*50}")
    print(f"  Env: {env_cls.ENV_LABEL}  |  Model: {model_type}  |  Assignment: {assignment_strategy}")
    print(f"  Tolerance: {env.goal_tolerance:.4f}m")
    # OLD: denominator was n_episodes -> wrong once start_episode skips a prefix
    n_run = n_episodes - start_episode
    print(f"  Success: {successes}/{n_run} ({100 * successes / max(n_run, 1):.1f}%)")
    print(f"{'='*50}")

    if recorder is not None:
        recorder.close()
    env.close()
    return results


def _evaluate_sam(env_cls, ckpt_path, n_episodes, render_on, goal_tolerance, seed,
                  assignment_strategy, base_cfg_path, sam_cfg_path,
                  eval_out_dir=None, start_episode=0):
    """
    SAM-policy evaluation loop. Each plan-step:
      1. compute next (box, goal) via env.compute_next_assignment()
      2. build the 4-channel local-map obs via SAMTestAdapter
      3. DQN argmax -> pixel idx -> world waypoint (or 'stay' for idx 0)
      4. drive to waypoint via SAMPositionController, calling env.step() per render frame

    Placement / replan bookkeeping is handled by env.step()'s auto-check
    (mark_box_placed sets env.replan_now -> driver bails out).
    """
    from baselines.SAMPolicy.policy import DenseActionSpacePolicy
    from baselines.SAMPolicy.test_adapter import SAMTestAdapter

    if sam_cfg_path is None:
        sam_cfg_path = os.path.join(
            os.path.dirname(__file__),
            "../envs_training/training_SAM_policy/config.yaml",
        )
    with open(sam_cfg_path, "r") as f:
        sam_cfg = yaml.safe_load(f)

    env = env_cls(
        base_cfg_path=base_cfg_path,
        goal_tolerance=goal_tolerance,
        render_on=render_on,
        assignment_strategy=assignment_strategy,
    )
    env.reset(seed=seed)  # need env state before adapter geometry init -> adapter pulls box layout from env

    adapter = SAMTestAdapter(env, sam_cfg)

    policy = DenseActionSpacePolicy(
        n_actions=adapter.n_actions,
        num_input_channels=adapter.num_channels,
        final_exploration=0.0,
        train=False,
    )
    ckpt = torch.load(ckpt_path, map_location=policy.device)
    policy.policy_net.load_state_dict(ckpt["state_dict"])
    policy.policy_net.eval()

    n_params = sum(p.numel() for p in policy.policy_net.parameters())
    print(f"SAM model params: {n_params:,}  |  ckpt: {ckpt_path}")
    print(f"SAM: local_map={adapter.local_map_pixel_width}px / "
          f"{adapter.local_map_width:.2f}m, t_max_per_action={adapter.t_max_per_action}")

    # OLD: shared the test cfg's max_plan_steps (tuned for diffusion replans
    # at ~16 frames each). SAM emits many short pixel-action drives per box,
    # so use sam.episode_t_max from the SAM cfg instead -> matches the training
    # episode length budget.
    # max_plan_steps = env.max_plan_steps
    max_plan_steps = int(sam_cfg.get("sam", {}).get("episode_t_max", 1000))
    print(f"SAM: episode cap = {max_plan_steps} dense actions "
          f"(sam.episode_t_max; env.max_plan_steps={env.max_plan_steps} ignored)")
    clock = pygame.time.Clock() if render_on else None

    successes = 0
    results = []

    # eval recorder + ObsBuilder for SPL helper (None -> recording disabled)
    # for SAM's eval only need its world-frame static_map + world->px functions
    recorder = None
    obs_builder_for_spl = None
    if eval_out_dir is not None:
        occ_cfg = sam_cfg["occ"]
        obs_builder_for_spl = ObsBuilder(
            occ_size=occ_cfg["local_map_pixel_width"],
            local_map_width=occ_cfg["local_map_width"],
            k_nearest=0, n_obs_steps=1,
            dilate_static=occ_cfg.get("dilate_static", False),
            robot_radius=sam_cfg["robot"]["bumper_width"] / 2,
            goal_half_extent=None, to_robot_frame=False,
        )
        recorder = EvalRecorder(
            out_dir=eval_out_dir,
            model_name="sam",
            tolerance=env.goal_tolerance,
            n_episodes=n_episodes,
            meta={
                "seed": seed,
                "assignment_strategy": assignment_strategy,
                "env_label": env_cls.ENV_LABEL,
                "n_goals": env.n_goals,  # per-episode total boxes/goals
                "wedge_window_steps": WEDGE_WINDOW_STEPS,
                "wedge_pinned_frac": WEDGE_PINNED_FRAC,
                "env_width": env.env_width, "env_height": env.env_height,
                "occ_ppm": obs_builder_for_spl.occ_ppm,
                "robot_radius_m": sam_cfg["robot"]["bumper_width"] / 2,
                "sam_episode_t_max": max_plan_steps,
                "sam_cfg_path": sam_cfg_path,
            },
        )

    def _take_snapshot(step_idx):
        return SubtaskSnapshot(
            step_idx=step_idx,
            robot_xy=env.get_robot_pose_4d()[:2].copy(),
            box_positions=env.get_all_box_centers(),
            static_map=obs_builder_for_spl.build_global_static_map(
                space=env.space,
                env_width=env.env_width, env_height=env.env_height,
                placed_box_shapes=[env.box_shapes[i] for i in env.placed_boxes],
                wall_collision_type=COL_WALL,
            ),
        )

    # per-episode trace state -> cleared in place each episode
    robot_xy_per_step = []
    skill_per_step = []
    snapshots = []

    def _capture_step():
        if recorder is None:
            return
        rxy = env.get_robot_pose_4d()[:2].copy()
        robot_xy_per_step.append(rxy)
        skill_per_step.append(env.current_skill or "NavigateTo")
        recorder.log_step(box_centroids=env.get_all_box_centers(), robot_xy=rxy)
        _capture_placements()

    def _capture_placements():
        if recorder is None:
            return
        while len(snapshots) - 1 < len(env.placement_order):
            snap = _take_snapshot(step_idx=len(robot_xy_per_step))
            snapshots.append(snap)
            recorder.log_box_placement(static_map_after=snap.static_map)

    for ep in range(start_episode, n_episodes):
        env.reset(seed=seed + ep)
        adapter.reset()

        current_box_idx = None
        current_goal_idx = None
        done = False
        success = False
        plan_step = 0

        # stuck-detector -> if argmax keeps picking a pixel within
        # waypoint_moving_threshold of the robot, drive_path returns
        # near-zero displacement and the obs barely changes; with eps=0
        # the policy locks onto the same pixel and burns plan_step until
        # max_plan_steps -> "freeze + timeout". Track per-plan-step
        # displacement; after STUCK_K consecutive no-move picks, do one
        # eps-greedy pick to break the loop.
        STUCK_K = 5
        STUCK_MIN_MOVE_M = 0.02
        STUCK_ESCAPE_EPS = 0.5
        stuck_streak = 0
        eps_next = 0.0
        prev_box_idx_for_stuck = None

        robot_xy_per_step.clear()
        skill_per_step.clear()
        snapshots.clear()
        if recorder is not None:
            recorder.start_episode(
                episode=ep, seed=seed + ep, n_boxes_total=env.n_goals,
                goal_positions_xy=np.array(env.goal_positions, dtype=np.float32),
                box_initial_positions_xy=env.get_all_box_centers(),
                initial_static_map=obs_builder_for_spl.build_global_static_map(
                    space=env.space,
                    env_width=env.env_width, env_height=env.env_height,
                    placed_box_shapes=[],
                    wall_collision_type=COL_WALL,
                ),
            )
            snapshots.append(_take_snapshot(step_idx=0))

        while plan_step < max_plan_steps and not done:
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

            plan_step += 1

            # skill label (HUD only) -> same heuristic as the diffusion branch above
            dist_to_box = env.dist_robot_to_box(current_box_idx)
            contact_check = env._in_contact_w_robot(env.box_bodies[current_box_idx])
            if contact_check or dist_to_box < env.skill_switch_threshold:
                env.current_skill = "PushBoxToGoal"
            elif env.current_skill == "PushBoxToGoal" and dist_to_box < env.disengage_radius:
                env.current_skill = "PushBoxToGoal"
            else:
                env.current_skill = "NavigateTo"

            # reset stuck tracking on box-assignment change
            if current_box_idx != prev_box_idx_for_stuck:
                stuck_streak = 0
                eps_next = 0.0
            prev_box_idx_for_stuck = current_box_idx

            # capture pre-action robot pose for stuck-detector
            rx_pre, ry_pre = env._robot.position.x, env._robot.position.y

            # SAM action: build obs -> argmax -> SPFA-routed path via SAMPositionController
            obs = adapter.build_obs()
            _t0_inf = time.perf_counter()
            
            action_idx, _ = policy.step(obs, exploration_eps=eps_next)
            eps_next = 0.0  # one-shot escape, fall back to greedy next pick
            if recorder is not None:
                recorder.log_inference_ms((time.perf_counter() - _t0_inf) * 1000.0)

            if action_idx == 0:
                # 'stay' -> just advance one render frame
                env.step((0.0, 0.0))
                _capture_step()
                if render_on:
                    env.render()
                    clock.tick(env.render_fps)
            else:
                # OLD: direct pixel-to-world decode + single-waypoint turn-then-drive.
                # Replaced by SAMPositionController which routes the pixel target
                # through c-space (SPFA) so the path avoids placed boxes + static
                # obstacles automatically.
                # target_xy = adapter.action_idx_to_world(action_idx)
                # env.planned_path = np.array(
                #     [[env._robot.position.x, env._robot.position.y], list(target_xy)],
                #     dtype=np.float32,
                # )
                # adapter.drive_to_waypoint(
                #     target_xy,
                #     render_fn=(env.render if render_on else None),
                #     clock=clock,
                #     render_fps=env.render_fps,
                # )
                path, move_sign = adapter.decode_action(action_idx)
                env.planned_path = np.asarray(path[:, :2], dtype=np.float32)
                adapter.drive_path(
                    path, move_sign,
                    render_fn=(env.render if render_on else None),
                    clock=clock,
                    render_fps=env.render_fps,
                    step_callback=_capture_step,
                )

            # stuck-detector update -> measure displacement this plan_step.
            # 'stay' (action_idx==0) is a deliberate no-op and doesn't count.
            rx_post, ry_post = env._robot.position.x, env._robot.position.y
            moved_m = math.hypot(rx_post - rx_pre, ry_post - ry_pre)
            if action_idx != 0 and moved_m < STUCK_MIN_MOVE_M:
                stuck_streak += 1
            else:
                stuck_streak = 0
            if stuck_streak >= STUCK_K:
                print(f"  [stuck-detector] {stuck_streak} consecutive no-move "
                      f"picks for box_{current_box_idx} -> eps={STUCK_ESCAPE_EPS} next pick")
                eps_next = STUCK_ESCAPE_EPS
                stuck_streak = 0  # one-shot bump, re-arm streak after

            # placement is auto-marked inside env.step() (via check_box_at_goal)
            # -> just check env state here for completion / discard
            if current_box_idx in env.placed_boxes:
                print(f"  box_{current_box_idx} placed at goal_{current_goal_idx}"
                      f"  ({len(env.placed_boxes)}/{env.n_goals})")
                if len(env.placed_boxes) == env.n_goals:
                    success = True
                    done = True

            if env.episode_discard:
                print(f"  !!! Placed box disturbed, episode discarded")
                done = True

        # classify before the recorder block so it prints even w/o a recorder
        termination = env.classify_termination(success)

        if success:
            successes += 1
            results.append(1)
            print(f"  Episode {ep + 1}/{n_episodes}: SUCCESS (plan steps: {plan_step})")
        else:
            results.append(0)
            print(f"  Episode {ep + 1}/{n_episodes}: FAIL ({termination})")

        if recorder is not None:
            _capture_placements()

            if success:
                failure_mode = None
            elif env.episode_discard:
                failure_mode = "placed_box_knocked"
            else:
                failure_mode = "timeout"

            spl_per_box, push_eff_per_box, _ = compute_spl_and_push_eff(
                snapshots=snapshots,
                placement_order=env.placement_order,
                goal_positions_xy=np.array(env.goal_positions, dtype=np.float32),
                robot_xy_per_step=(np.array(robot_xy_per_step)
                                   if robot_xy_per_step else np.zeros((0, 2))),
                skill_per_step=skill_per_step,
                env_width=env.env_width, env_height=env.env_height,
                ppm=obs_builder_for_spl.occ_ppm,
                world_to_px_fn=obs_builder_for_spl.world_to_global_px,
            )

            if len(robot_xy_per_step) >= 2:
                arr = np.asarray(robot_xy_per_step)
                total_robot_dist = float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum())
            else:
                total_robot_dist = 0.0

            recorder.end_episode(
                success=success,
                failure_mode=failure_mode,
                termination=termination,
                steps=env.step_count,
                total_robot_dist=total_robot_dist,
                boxes_placed=len(env.placed_boxes),
                placement_order=env.placement_order,
                spl_per_box=spl_per_box,
                push_eff_per_box=push_eff_per_box,
                wall_collisions_robot=env.n_robot_wall_hits,
                wall_collisions_object=env.n_box_wall_hits,
            )

    print(f"\n{'='*50}")
    print(f"  Env: {env_cls.ENV_LABEL}  |  Model: sam  |  Assignment: {assignment_strategy}")
    print(f"  Tolerance: {env.goal_tolerance:.4f}m")
    # OLD: denominator was n_episodes -> wrong once start_episode skips a prefix
    n_run = n_episodes - start_episode
    print(f"  Success: {successes}/{n_run} ({100 * successes / max(n_run, 1):.1f}%)")
    print(f"{'='*50}")

    if recorder is not None:
        recorder.close()
    env.close()
    return results


def make_eval_parser(description="Multi-box push test"):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model_type", type=str,
                        choices=["interleave", "interleave_MC_guide", "sequential", "joint", "joint_guided", "compdiffuser", "sam", "Diffusion Policy", "cem"],
                        required=True)
    # ! not required for --model_type cem -> it has no checkpoint. validated in run_from_args
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument("--n_episodes", type=int, default=5)
    parser.add_argument("--render", action="store_true", help="Show pygame rendering")
    parser.add_argument("--apply_guidance", action="store_true", default=False, help="applies guidance based sampling (interleave/sequential only)")
    parser.add_argument("--guidance_method", type=str, choices=["dps", "mpgd"], default=None,
                        help="Guidance method for interleave model when --apply_guidance is on. "
                             "Default: use eval_cfg.guidance_method.")
    # compdiffuser-only sampling args
    # OLD: --K_chunks (renamed n_comp), --T_per_chunk (dropped: chunk len fixed at t_max).
    parser.add_argument("--n_comp", type=int, default=None,
                        help="compdiffuser: # of chunks to compose. defaults to policy.K. "
                             "total length = n_comp * t_max - (n_comp - 1) * h_o.")
    parser.add_argument("--b_s", type=int, default=40,
                        help="compdiffuser: # of joint candidate trajectories sampled in parallel.")
    parser.add_argument("--top_n", type=int, default=5,
                        help="compdiffuser: # of best-by-seam-distance candidates to keep + blend.")
    parser.add_argument("--probe_b_s", type=int, default=4,
                        help="compdiffuser: # of candidates for the cheap probe used to refine "
                             "the q_g push direction. 0 = disable probe (use straight-line heuristic).")
    parser.add_argument("--cfg_scale", type=float, default=2.0,
                        help="compdiffuser: CFG guidance weight (reference uses 2.0).")
    parser.add_argument("--goal_tolerance", type=float, default=None,
                        help="Override goal tolerance in meters (default: use config)")
    parser.add_argument("--trained_ddp", action="store_true", default=True)
    parser.add_argument("--assignment", type=str, choices=["greedy", "tsp"], default="greedy",
                        help="Box-to-goal assignment strategy (default: greedy)")
    parser.add_argument("--debug_plot_no_guidance", action="store_true", default=False,
                        help="When --apply_guidance is on, also sample (but don't execute) "
                             "a no-guidance trajectory and render it for reference")
    # sam-only
    parser.add_argument("--sam_cfg_path", type=str, default=None,
                        help="sam: path to SAM env config yaml (obs/action geometry + "
                             "controller params). Defaults to envs_training/training_SAM_policy/config.yaml.")
    # cem-only
    parser.add_argument("--cem_n_samples", type=int, default=64,
                        help="cem: population size per iteration.")
    parser.add_argument("--cem_n_iters", type=int, default=4,
                        help="cem: refit iterations per plan. rollouts/plan = n_samples * n_iters.")
    parser.add_argument("--cem_n_elite", type=int, default=8,
                        help="cem: # of lowest-cost samples refit each iteration.")
    parser.add_argument("--cem_nav_mode", type=str, choices=["guide", "cem"], default="guide",
                        help="cem: NavigateTo handling. 'guide' = scripted guide policy "
                             "(ported from SAMPolicy/guide_policy.py) picks the target "
                             "pose, routed via SPFA so it is obstacle aware -> CEM owns "
                             "only the push and nav is privileged. 'cem' = CEM drives "
                             "nav too via reach_cost, no hand-designed navigator at "
                             "all. Report both.")
    # interleave_MC_guide knobs. None -> use InterleaveMCGuideEvalConfig defaults
    parser.add_argument("--n_cost_samples", type=int, default=None,
                        help="interleave_MC_guide: K re-noised object evaluations per guided "
                             "step. one batched Phase B pass of B*K rows")
    parser.add_argument("--boltzmann_lambda", type=float, default=None,
                        help="interleave_MC_guide: temperature in exp(-C/lambda). small -> "
                             "follow the cheapest object outcome, large -> mean cost. tune on "
                             "the printed ESS, it must sit well below K")
    parser.add_argument("--obj_eval_t_frac", type=float, default=None,
                        help="interleave_MC_guide: pin the object EVALUATION level to "
                             "frac*num_train_timesteps instead of tracking the chain's t. "
                             "<=0 tracks the chain. ! needs a ckpt trained with indep_phase_t")
    parser.add_argument("--plan_batch_size", type=int, default=1,
                        help="best-of-N: denoise N UNGUIDED candidate plans per replan, score "
                             "each with the guidance cost and execute the lowest-cost one. "
                             "interleave only. N>1 overrides --apply_guidance -> the cost "
                             "ranks plans, it never steers them")
    parser.add_argument("--n_object_samples", type=int, default=1,
                        help="risk-aware best-of-N (interleave only, needs --plan_batch_size>1): "
                             "K object chains per robot plan from p(tau_O|tau_R). Plans are "
                             "ranked by the mean or CVaR of their K costs instead of one "
                             "object sample. 1 = plain best-of-N. Nav replans force K=1. "
                             "Run --plan_batch_size 2 --n_object_samples 16 first: it reports "
                             "obj_spread_within_m, which says whether the K-reduction can "
                             "reorder plans at all before spending a full sweep on it")
    parser.add_argument("--plan_select", type=str, choices=["cost", "obj_goal"], default="cost",
                        help="best-of-N ranking rule. 'cost' = guidance cost (default); "
                             "'obj_goal' = predicted final object position closest to its "
                             "goal, using only the model's object prediction (no cost terms)")
    parser.add_argument("--n_action_steps", type=int, default=None,
                        help="execute at most this many leading waypoints per replan "
                             "(default: the full predicted horizon). composes with the "
                             "crop truncation -> executed = min(n_keep, n_action_steps)")
    parser.add_argument("--debug", action="store_true", default=False,
                        help="per-step guidance/cost diagnostics from the planner "
                             "(eval_cfg.debug). very verbose -> use with --n_episodes 1")
    parser.add_argument("--no_truncate_to_crop", action="store_true", default=False,
                        help="execute the full predicted horizon instead of stopping at the "
                             "edge of the local map crop")
    parser.add_argument("--deterministic", action="store_true", default=False,
                        help="pin cuDNN conv algos so a seed reproduces. use for reported results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start_episode", type=int, default=0,
                        help="skip to this 0-indexed episode (runs start_episode..n_episodes-1). "
                             "keeps --seed fixed so env.reset(seed+ep) and the per-plan noise "
                             "both match the full run -> replays that episode exactly. "
                             "printed 'Episode k/N' is 1-indexed, so use k-1. "
                             "! not exact for --model_type cem (its rng carries across episodes)")
    parser.add_argument("--eval_out_dir", type=str, default=None,
                        help="If set, record per-episode metrics to this dir")
    return parser


def run_from_args(env_cls):
    parser = make_eval_parser(f"{env_cls.ENV_LABEL} multi-box push test")
    args = parser.parse_args()

    if (args.apply_guidance and args.guidance_method is None
            and args.model_type in ("interleave", "interleave_MC_guide")):
        raise ValueError(
            "--apply_guidance is set but --guidance_method was not provided. "
            "Pass --guidance_method dps or --guidance_method mpgd."
        )

    if args.model_type != "cem" and args.ckpt_path is None:
        raise ValueError(f"--ckpt_path is required for --model_type {args.model_type}")

    evaluate(
        env_cls=env_cls,
        model_type=args.model_type,
        ckpt_path=args.ckpt_path,
        n_episodes=args.n_episodes,
        start_episode=args.start_episode,
        apply_guidance=args.apply_guidance,
        render_on=args.render,
        goal_tolerance=args.goal_tolerance,
        trained_DDP=args.trained_ddp,
        seed=args.seed,
        assignment_strategy=args.assignment,
        debug_plot_no_guidance=args.debug_plot_no_guidance,
        n_comp=args.n_comp,
        b_s=args.b_s,
        top_n=args.top_n,
        probe_b_s=args.probe_b_s,
        cfg_scale=args.cfg_scale,
        guidance_method=args.guidance_method,
        sam_cfg_path=args.sam_cfg_path,
        eval_out_dir=args.eval_out_dir,
        plan_batch_size=args.plan_batch_size,
        n_object_samples=args.n_object_samples,
        debug=args.debug,
        n_cost_samples=args.n_cost_samples,
        boltzmann_lambda=args.boltzmann_lambda,
        obj_eval_t_frac=args.obj_eval_t_frac,
        deterministic=args.deterministic,
        truncate_to_crop=not args.no_truncate_to_crop,
        n_action_steps=args.n_action_steps,
        plan_select=args.plan_select,
        cem_n_samples=args.cem_n_samples,
        cem_n_iters=args.cem_n_iters,
        cem_n_elite=args.cem_n_elite,
        cem_nav_mode=args.cem_nav_mode,
    )
