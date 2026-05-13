"""
Training env for the Causal Diffusion Planner and offline baselines (CompDiffuser, DiffusionPolicy).
2D pymunk box-pushing, teleop only.

Timing:
    step() advances the sim by render_dt = 1/render_fps seconds (~30 Hz) for smooth
    teleop control. The collector records observations every obs_dt seconds (every
    obs_dt/render_dt render frames), keeping the dataset sampling rate independent
    of the display rate. Physics runs at a finer physics_dt internally:
        steps_per_frame = int(render_dt / physics_dt)

Goal slot generation:
    - 50/50 chance: cluster of 3-4 adjacent goals OR a single randomly spread goal
    - goals are untilted squares (only boxes have random orientations)
    - goals always >= 1.5 * robot_width from walls

Episode logic:
    - greedy assignment: nearest unplaced box to robot -> nearest unassigned goal
    - auto skill label (NavigateTo / PushBoxToGoal) printed to terminal for the teleop user
    - episode is flagged for discard if robot or current box contacts a placed box
    - after all boxes placed, buffer frames continue recording so the user can reverse away

Based on area_clearing.py (BenchNPIN) but adapted for multi-goal placement w/ teleop data collection.
"""

import math
import os
import random

import numpy as np
import pymunk
from pymunk import Vec2d
import yaml

from envs_common.base_env import BaseEnv
from envs_common.common.renderer import Renderer
from envs_common.common.robot import Robot
from envs_common.common.sim_utils import generate_sim_agent
import skills.types

# teleop action codes
FORWARD = 0
BACKWARD = 1
LEFT = 2
RIGHT = 3
STOP = 4
SMALL_LEFT = 5
SMALL_RIGHT = 6
STOP_TURNING = 7

R = lambda theta: np.array(
    [[np.cos(theta), -np.sin(theta)], 
     [np.sin(theta), np.cos(theta)]]
)

# collision types
COL_ROBOT = 1
COL_BOX = 2
COL_WALL = 3


class BoxPushTrainingEnv(BaseEnv):
    """
    Teleop training env for multi-box pushing to goal slots.

    step() advances by render_dt (1/render_fps) for smooth control.
    Observation recording at obs_dt is handled by the collector.
    """

    VALID_STRATEGIES = {"greedy", "tsp"}

    def __init__(self, cfg_path=None, assignment_strategy="greedy"):
        super().__init__()

        if cfg_path is None:
            cfg_path = os.path.join(os.path.dirname(__file__), "config.yaml")
        with open(cfg_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        if assignment_strategy not in self.VALID_STRATEGIES:
            raise ValueError(f"Unknown assignment_strategy: {assignment_strategy}. "
                             f"Must be one of {self.VALID_STRATEGIES}")
        self.assignment_strategy = assignment_strategy

        self.env_width = self.cfg["arena"]["width"]
        self.env_height = self.cfg["arena"]["height"]
        self.wall_thickness = self.cfg["arena"]["wall_thickness"]

        self.robot_cfg = self.cfg["robot"]
        self.robot = Robot(scale=1, vertices=self.robot_cfg["vertices"])
        # Use bumper_width for margins — it's the full robot footprint including
        # the front pusher bumper (0.305m), not just the body (0.178m).
        self.robot_width = float(self.robot_cfg["bumper_width"])

        self.box_length = self.cfg["box"]["length"]
        self.box_width = self.cfg["box"]["width"]
        self.box_density = self.cfg["box"]["density"]
        self.box_color = tuple(self.cfg["box"]["color"])

        self.goal_tolerance = self.cfg["goal"]["tolerance"]
        self.min_goals = self.cfg["goal"]["min_count"]
        self.max_goals = self.cfg["goal"]["max_count"]
        self.goal_margin = 1.5 * self.robot_width  # min dist from wall for goal placement
        self.box_margin = 2.0 * self.robot_width  # min dist from wall for box spawning

        self.static_obs_prob = self.cfg["static_obstacle"]["probability"]
        self.static_obs_dims = self.cfg["static_obstacle"]["dims"]

        self.physics_dt = self.cfg["sim"]["physics_dt"]
        self.obs_dt = self.cfg["sim"]["obs_dt"]

        # render loop runs at render_fps for smooth control;
        # observations are recorded every obs_dt by the collector
        self.render_fps = self.cfg.get("render_fps", 30)
        self.render_dt = 1.0 / self.render_fps
        self.steps_per_frame = int(round(self.render_dt / self.physics_dt))
        self.sim_damping = self.cfg["sim"]["damping"]
        self.sim_iterations = self.cfg["sim"]["iterations"]
        self.sim_gravity = tuple(self.cfg["sim"]["gravity"])

        # teleop
        self.teleop_linear_speed = self.cfg["teleop"]["linear_speed"]
        self.teleop_angular_speed = self.cfg["teleop"]["angular_speed"]

        # rendering
        self.render_scale = self.cfg["render_scale"]
        self.renderer = None

        # buffer -> for recording the reverse manuever after all boxes placed 
        self.buffer_frames = self.cfg["buffer_frames_after_done"]

        # mutable state -> reset() reinits all these
        self.space = None
        self.episode_idx = -1
        self.step_count = 0
        self.buffer_countdown = -1
        self.episode_done = False
        self.episode_discard = False

        self.goal_slots = []
        self.box_shapes = []
        self.box_bodies = []
        self.placed_boxes = set()
        self.placed_box_poses = {}  # idx -> (x, y, angle) snapshot at placement time
        self.assignments = {}  # box_idx -> goal_idx

        self.current_box_idx = None
        self.current_goal_idx = None
        self.current_skill = None
        self.disengage_radius = self.cfg["skills"]["disengage_radius"]
        # boxes the (external) controller declared unreachable. _tsp_next_assignment
        # treats these like placed_boxes -> skip past them. Populated via
        # skip_current_task() and cleared on reset().
        self._skipped_boxes = set()

        self._linear_cmd = 0.0
        self._angular_cmd = 0.0
        self.has_static_obstacle = False  # ! just as an init, this gets overrided 
        self._static_obs_bounds = None
        self._robot_hit_wall = False

        # cached ordered (box_idx, goal_idx) pairs from the TSP tour. Computed
        # once per episode on first call to _tsp_next_assignment.
        self._tsp_tour_pairs = None

    # ── space & arena ────────────────────────────────────────────────

    def _create_space(self):
        self.space = pymunk.Space()
        self.space.iterations = self.sim_iterations
        self.space.gravity = self.sim_gravity
        self.space.damping = self.sim_damping

        # collision handlers — same reflection logic for both (matches area_clearing)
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

        elasticity = 1.0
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
            [(-hw - t, -hh - t), (hw + t, -hh - t), (hw + t, -hh), (-hw - t, -hh)],  # bottom
            [(-hw - t, hh), (hw + t, hh), (hw + t, hh + t), (-hw - t, hh + t)],  # top
            [(-hw - t, -hh), (-hw, -hh), (-hw, hh), (-hw - t, hh)],  # left
            [(hw, -hh), (hw + t, -hh), (hw + t, hh), (hw, hh)],  # right
        ]

        for i, verts in enumerate(wall_specs):
            body = pymunk.Body(body_type=pymunk.Body.STATIC)
            shape = pymunk.Poly(body, verts)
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

    def _create_static_obstacle(self):
        """spawns a large obstacle near the center of the arena w/ some prob"""
        if random.random() > self.static_obs_prob:
            self.has_static_obstacle = False
            return

        sw, sh = self.static_obs_dims

        # constrain obstacle bbox to the workspace, leaving robot_width clearance
        # from each wall so the robot can navigate past it
        wall_margin = self.robot_width
        cx_lim = self.env_width / 2 - sw / 2 - wall_margin
        cy_lim = self.env_height / 2 - sh / 2 - wall_margin
        if cx_lim <= 0 or cy_lim <= 0:
            # obstacle too large to fit in workspace with margin -> skip
            self.has_static_obstacle = False
            return

        self.has_static_obstacle = True
        # OLD: unconstrained cx, cy in [-1, 1] could put obstacle outside arena (e.g. cy=1.0 + sh/2=0.2 = 1.2 > env_height/2=0.775)
        # cx = random.uniform(-1.0, 1.0)
        # cy = random.uniform(-1.0, 1.0)
        # OLD: uniform across the full valid range -> spread obstacles too uniformly across arena
        # cx = random.uniform(-cx_lim, cx_lim)
        # cy = random.uniform(-cy_lim, cy_lim)
        # triangular(-lim, lim, mode=0) -> peaks at the arena center, falls to 0 at lim
        cx = random.triangular(-cx_lim, cx_lim, 0.0)
        cy = random.triangular(-cy_lim, cy_lim, 0.0)
        verts = [
            (cx - sw / 2, cy - sh / 2), (cx + sw / 2, cy - sh / 2),
            (cx + sw / 2, cy + sh / 2), (cx - sw / 2, cy + sh / 2),
        ]
        body = pymunk.Body(body_type=pymunk.Body.STATIC)
        shape = pymunk.Poly(body, verts)
        shape.elasticity = 0.01
        shape.friction = 1.0
        shape.collision_type = COL_WALL
        shape.color = (80, 80, 80, 255)
        shape.label = "obstacle"
        self.space.add(body, shape)
        self.register_object(
            "static_obstacle_center", skills.types.WallType, body, False,
            (80, 80, 80, 255), (sw, sh),
        )
        self._static_obs_bounds = (cx - sw / 2, cy - sh / 2, cx + sw / 2, cy + sh / 2)

    #
    # goal generation
    #
    def _generate_goal_slots(self):
        """
        Generate 6-10 goal slots with cluster / spread logic.
        50% -> cluster of 3-4 adjacent goals in a line
        50% -> single spread goal at a random position
        """
        n_goals = random.randint(self.min_goals, self.max_goals)
        self.goal_slots = []

        # region that goals can be generated in 
        hw = self.env_width / 2 - self.goal_margin
        hh = self.env_height / 2 - self.goal_margin

        placed = 0
        attempts = 0

        # ! IMP: goals are untilted squares -> only boxes have random orientations
        goal_side = max(self.box_length, self.box_width)  # square side = longest box dim

        while placed < n_goals and attempts < 2000:
            attempts += 1
            remaining = n_goals - placed
            use_cluster = random.random() < 0.5 and remaining >= 3

            if use_cluster:
                cluster_size = min(random.choice([3, 4]), remaining)
                line_dir = random.choice([0, 1])  # 0=horiz and 1=vert
                spacing = goal_side + 2 * self.goal_tolerance  # adjacent rendered goals touch
                extent = (cluster_size - 1) * spacing / 2

                mx = extent if line_dir == 0 else 0
                my = extent if line_dir == 1 else 0
                if mx > hw or my > hh:
                    continue

                cx = random.uniform(-hw + mx, hw - mx)
                cy = random.uniform(-hh + my, hh - my)

                new_goals = []
                ok = True
                for k in range(cluster_size):
                    offset = (k - (cluster_size - 1) / 2) * spacing
                    gx = cx + (offset if line_dir == 0 else 0)
                    gy = cy + (offset if line_dir == 1 else 0)
                    if self._goal_overlaps(gx, gy):
                        ok = False
                        break
                    new_goals.append(self._make_goal_dict(gx, gy))

                if ok and len(new_goals) == cluster_size:
                    self.goal_slots.extend(new_goals)
                    placed += cluster_size
            else:
                # spread: single goal
                gx = random.uniform(-hw, hw)
                gy = random.uniform(-hh, hh)
                if not self._goal_overlaps(gx, gy):
                    self.goal_slots.append(self._make_goal_dict(gx, gy))
                    placed += 1

        # fallback for remaining — use default min_dist
        while placed < self.min_goals and attempts < 6000:
            attempts += 1
            gx = random.uniform(-hw, hw)
            gy = random.uniform(-hh, hh)
            if not self._goal_overlaps(gx, gy):
                self.goal_slots.append(self._make_goal_dict(gx, gy))
                placed += 1

    @staticmethod
    def _make_goal_dict(gx, gy):
        return {"position": (gx, gy), "is_filled": False, "assigned_box": None}

    def _goal_overlaps(self, gx, gy):
        # rendered goal half-side; goals overlap if their squares intersect
        half = max(self.box_length, self.box_width) / 2 + self.goal_tolerance + 0.05
        for g in self.goal_slots:
            if abs(gx - g["position"][0]) < 2 * half and abs(gy - g["position"][1]) < 2 * half:
                return True
        # check static obstacle
        if self._static_obs_bounds is not None:
            sx0, sy0, sx1, sy1 = self._static_obs_bounds
            m = max(self.box_length, self.box_width) / 2 + 0.5
            if sx0 - m < gx < sx1 + m and sy0 - m < gy < sy1 + m:
                return True
        return False
    
    #
    # box & robot spawning
    #
    def _spawn_boxes(self):
        """Spawn N boxes (one per goal) at random positions."""
        n = len(self.goal_slots)
        self.box_shapes = []
        self.box_bodies = []

        hw = self.env_width / 2 - self.box_margin
        hh = self.env_height / 2 - self.box_margin
        occupied = [g["position"] for g in self.goal_slots]
        if self._robot is not None:
            occupied.append(tuple(self._robot.position))

        half_l = self.box_length / 2
        half_w = self.box_width / 2
        box_verts = [(-half_l, -half_w), (half_l, -half_w),
                     (half_l, half_w), (-half_l, half_w)]

        placed = 0
        attempts = 0
        min_sep = max(self.box_length, self.box_width) * 1.8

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
        min_sep = self.robot_width * 2  # min distance from goals/obstacles

        occupied = [g["position"] for g in self.goal_slots]
        if self._static_obs_bounds is not None:
            sx0, sy0, sx1, sy1 = self._static_obs_bounds
            occupied.append(((sx0 + sx1) / 2, (sy0 + sy1) / 2))

        # rejection sample a position away from goals and obstacles
        rx, ry = 0.0, 0.0
        for _ in range(500):
            rx = random.uniform(-hw, hw)
            ry = random.uniform(-hh, hh)
            if self._static_obs_bounds is not None:
                m = self.robot_width
                if sx0 - m < rx < sx1 + m and sy0 - m < ry < sy1 + m:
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

    #
    # assignment & skill tracking
    #
    def _compute_next_assignment(self):
        """
        Dispatch to the configured assignment strategy.
        returns: (box_idx, goal_idx) or (None, None) if all placed
        """
        if self.assignment_strategy == "tsp":
            return self._tsp_next_assignment()
        return self._greedy_next_assignment()

    def _greedy_next_assignment(self):
        """
        Greedy: nearest unplaced box to robot -> nearest unassigned goal for that box.
        """
        robot_pos = np.array(self._robot.position)

        best_box, best_dist = None, float("inf")
        for i, body in enumerate(self.box_bodies):
            if i in self.placed_boxes or i in self._skipped_boxes:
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
        for j, g in enumerate(self.goal_slots):
            if j in assigned_goals:
                continue
            d = np.linalg.norm(np.array(g["position"]) - box_pos)
            if d < best_gd:
                best_gd = d
                best_goal = j

        if best_goal is not None:
            self.assignments[best_box] = best_goal
            self.goal_slots[best_goal]["assigned_box"] = best_box
        return best_box, best_goal

    def _tsp_next_assignment(self):
        """
        Solve the TSP once at the start of the episode and cache the ordered
        (box_idx, goal_idx) pairs. Subsequent calls just pop the next pair whose
        box hasn't been placed yet. Falls back to greedy if TSP fails or returns
        a malformed (non-alternating) tour -> e.g. when N boxes != M goals,
        which happens when _spawn_boxes can't fit all boxes in a tight layout.
        """
        if self._tsp_tour_pairs is None:
            self._tsp_tour_pairs = self._solve_tsp_tour_or_fallback()

        if not self._tsp_tour_pairs:
            # TSP failed earlier this episode -> stay on greedy
            return self._greedy_next_assignment()

        for box_idx, goal_idx in self._tsp_tour_pairs:
            if box_idx in self.placed_boxes or box_idx in self._skipped_boxes:
                continue
            if box_idx not in self.assignments:
                self.assignments[box_idx] = goal_idx
                self.goal_slots[goal_idx]["assigned_box"] = box_idx
            return box_idx, goal_idx

        return None, None

    def _solve_tsp_tour_or_fallback(self):
        """
        Run the TSP solver and parse the alternating box->goal tour. Returns
        a list of (box_idx, goal_idx) pairs on success, or an empty list on
        any failure (TSP exception, malformed tour, etc.) signalling the
        caller to fall back to greedy.
        """
        from tsp_planner.planner import TSPPlanner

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

    def skip_current_task(self):
        """
        Mark the current box as unreachable so the next _update_task call
        advances past it (TSP) or excludes it from selection (greedy).
        Called by external controllers (e.g., SAMGuidePolicy when its
        stuck-detector fires).
        """
        if self.current_box_idx is not None:
            print(f"\n  [SKIP] box_{self.current_box_idx} marked unreachable; "
                  f"advancing assignment.")
            self._skipped_boxes.add(self.current_box_idx)
            self.current_box_idx = None
            self.current_goal_idx = None
            self.current_skill = None

    def _update_task(self):
        """
        Advance task assignment and print skill label to terminal
        """
        if self.current_box_idx is None or self.current_box_idx in self.placed_boxes:
            box_idx, goal_idx = self._compute_next_assignment()
            self.current_box_idx = box_idx
            self.current_goal_idx = goal_idx
            if box_idx is not None:
                gp = self.goal_slots[goal_idx]["position"]
                print(f"\n{'='*50}")
                print(f"  NEW TASK: Push box_{box_idx} -> goal_{goal_idx}")
                print(f"  Goal pos : ({gp[0]:.2f}, {gp[1]:.2f})")
                print(f"  IMP: Don't overshoot. If unsure, stop short.")
                print(f"{'='*50}")

        # determine skill from proximity to the target box
        # once contact is made, skill stays PushBoxToGoal until the robot
        # moves beyond disengage_radius from the box center
        if self.current_box_idx is not None:
            box_pos = self.box_bodies[self.current_box_idx].position
            robot_pos = self._robot.position
            dist = math.hypot(robot_pos.x - box_pos.x, robot_pos.y - box_pos.y)
            contact = self._in_contact_w_robot(self.box_bodies[self.current_box_idx])

            if contact:
                new_skill = "PushBoxToGoal"
            elif self.current_skill == "PushBoxToGoal" and dist < self.disengage_radius:
                new_skill = "PushBoxToGoal"
            else:
                new_skill = "NavigateTo"

            if new_skill != self.current_skill:
                self.current_skill = new_skill
                print(f"  SKILL: {self.current_skill}")


    def _check_box_placed(self):
        """
        Check if the box is inside the goal region AND the robot is no longer
        in contact with it.  The no-contact requirement prevents marking the box
        as placed while the robot is still pushing it through the goal zone.
        """
        if self.current_box_idx is None or self.current_goal_idx is None:
            return False

        body = self.box_bodies[self.current_box_idx]
        box_pos = body.position
        goal_pos = self.goal_slots[self.current_goal_idx]["position"]
        dx = abs(box_pos.x - goal_pos[0])
        dy = abs(box_pos.y - goal_pos[1])

        in_zone = dx < self.goal_tolerance and dy < self.goal_tolerance
        if not in_zone:
            return False

        # robot must be beyond disengage_radius before we confirm placement —
        # prevents triggering while the robot is still pushing near the goal
        robot_pos = self._robot.position
        dist = math.hypot(robot_pos.x - box_pos.x, robot_pos.y - box_pos.y)
        if dist < self.disengage_radius:
            return False

        idx = self.current_box_idx
        gidx = self.current_goal_idx
        self.placed_boxes.add(idx)
        self.goal_slots[gidx]["is_filled"] = True
        self.placed_box_poses[idx] = (body.position.x, body.position.y, body.angle)
        # record the pair used at placement time so _check_placed_box_integrity can
        # determine "is the placed box still in its goal zone?" regardless of who
        # set the assignment (env auto-assign vs external caller like SAMGuidePolicy)
        self.assignments[idx] = gidx
        print(f"\n  *** box_{idx} PLACED at goal_{gidx}! ***")
        print(f"  Placed: {len(self.placed_boxes)}/{len(self.goal_slots)}")
        if len(self.placed_boxes) < len(self.goal_slots):
            print(f"  IMPORTANT: Reverse away from the placed box now!")
        self.current_box_idx = None
        self.current_goal_idx = None
        self.current_skill = None
        return True

    def _freeze_placed_boxes(self):
        """Zero velocity of placed boxes so they stay put between physics steps."""
        for idx in self.placed_boxes:
            b = self.box_bodies[idx]
            b.velocity = Vec2d(0, 0)
            b.angular_velocity = 0

    def _check_placed_box_integrity(self):
        """
        Detect if any placed box was disturbed -> flag episode for discard.
        Checks both position drift and robot contact.
        """
        for idx, (px, py, pa) in self.placed_box_poses.items():
            b = self.box_bodies[idx]
            if math.hypot(b.position.x - px, b.position.y - py) > 0.05:
                print(f"\n  !!! DISCARD: placed box_{idx} was moved !!!")
                self.episode_discard = True
                return True
            if self._in_contact_w_robot(b):
                print(f"\n  !!! DISCARD: robot contacted placed box_{idx} !!!")
                self.episode_discard = True
                return True
        return False

    # env interface
    def reset(self, seed=None, options=None):
        """
        Reset for a new episode.
        returns: world_state dict from GeneralistBaseEnv.get_world_state()
        """
        self._clear_registries()
        self.episode_idx += 1
        self.step_count = 0
        self.buffer_countdown = -1
        self.episode_done = False
        self.episode_discard = False
        self.placed_boxes = set()
        self.placed_box_poses = {}
        self.assignments = {}
        self.current_box_idx = None
        self.current_goal_idx = None
        self.current_skill = None
        self._linear_cmd = 0.0
        self._angular_cmd = 0.0
        self.box_shapes = []
        self.box_bodies = []
        self.goal_slots = []
        self._static_obs_bounds = None
        self._robot_hit_wall = False
        self._tsp_tour_pairs = None
        self._skipped_boxes = set()

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self._create_space()
        self._create_walls()
        self._create_static_obstacle()
        self._generate_goal_slots()
        self._create_robot()
        self._spawn_boxes()

        # build attribute dict w/ goal regions so downstream code can query dims
        # goals are untilted squares
        goal_side = max(self.box_length, self.box_width)
        goal_regions = {}
        for j, g in enumerate(self.goal_slots):
            goal_regions[f"goal_{j}"] = {
                "type": skills.types.RegionType,
                "color": "green",
                "dims": (goal_side, goal_side),
                "location": g["position"],
            }
        self.build_attribute_dict(goal_regions)

        # settle physics
        for _ in range(500):
            self.space.step(self.physics_dt)

        # renderer
        total_w = self.env_width + 2 * self.wall_thickness + 0.5
        total_h = self.env_height + 2 * self.wall_thickness + 0.5
        if self.renderer is None:
            self.renderer = Renderer(
                self.space,
                env_width=total_w, env_height=total_h,
                render_scale=self.render_scale,
                background_color=(245, 245, 245),
                caption="Box Push Training",
                centered=True,
            )
        else:
            self.renderer.reset(new_space=self.space)

        self._update_task()

        print(f"\n{'#'*50}")
        print(f"  EPISODE {self.episode_idx}")
        print(f"  Goals: {len(self.goal_slots)}  |  Static obstacle: {self.has_static_obstacle}")
        print(f"  obs_dt: {self.obs_dt}s  |  render_fps: {self.render_fps}  |  render_dt: {self.render_dt:.4f}s")
        print(f"{'#'*50}")

        return self.get_world_state()

    def step(self, action=None):
        """
        Advance sim by one render frame (render_dt seconds).
        ! IMP: this is called at render_fps (~30 Hz) for smooth control.
        Observation recording at obs_dt is handled by the collector.

        args:
            - action: int teleop action code, or None to use current _linear_cmd/_angular_cmd
              (collector sets them directly from pygame key state)
        returns:
            - state: world_state dict
            - terminated: bool, true when buffer frames are done after all boxes placed
            - info: dict w/ skill, targets, discard flag, etc.
        """
        self.step_count += 1
        if action is not None:
            self._process_teleop(action)

        # apply velocity
        gv = R(self._robot.angle) @ [self._linear_cmd, 0]
        self._robot.velocity = Vec2d(float(gv[0]), float(gv[1]))
        self._robot.angular_velocity = self._angular_cmd

        # fixed number of sub-steps per render frame = consistent render_dt
        for _ in range(self.steps_per_frame):
            self.space.step(self.physics_dt)

        # freeze placed boxes before integrity check
        self._freeze_placed_boxes()

        # integrity check
        if not self.episode_discard and self.placed_boxes:
            self._check_placed_box_integrity()

        # placement check on current target box
        if not self.episode_discard and not self.episode_done:
            if self._check_box_placed():
                if len(self.placed_boxes) == len(self.goal_slots):
                    print(f"\n  *** ALL BOXES PLACED! Buffer frames starting... ***")
                    print(f"  *** REVERSE away from the last goal NOW! ***")
                    self.buffer_countdown = self.buffer_frames
                    self.episode_done = True
                
            # update assignment + skill label (contact may change mid-step)
            if not self.episode_done:
                self._update_task()

        # buffer countdown
        terminated = False
        if self.buffer_countdown > 0:
            self.buffer_countdown -= 1
            if self.buffer_countdown == 0:
                terminated = True

        self._robot_hit_wall = False

        state = self.get_world_state()
        info = {
            "step": self.step_count,
            "skill": self.current_skill,
            "current_box": self.current_box_idx,
            "current_goal": self.current_goal_idx,
            "placed_boxes": list(self.placed_boxes),
            "episode_discard": self.episode_discard,
            "all_placed": self.episode_done,
            "buffer_countdown": self.buffer_countdown,
        }
        return state, terminated, info

    def _process_teleop(self, action):
        if action == FORWARD:
            self._linear_cmd = self.teleop_linear_speed
        elif action == BACKWARD:
            self._linear_cmd = -self.teleop_linear_speed
        elif action == LEFT:
            self._angular_cmd = self.teleop_angular_speed
        elif action == RIGHT:
            self._angular_cmd = -self.teleop_angular_speed
        elif action == SMALL_LEFT:
            self._angular_cmd = self.teleop_angular_speed * 0.4
        elif action == SMALL_RIGHT:
            self._angular_cmd = -self.teleop_angular_speed * 0.4
        elif action == STOP:
            self._linear_cmd = 0.0
        elif action == STOP_TURNING:
            self._angular_cmd = 0.0

    # rendering
    def render(self, highlight_goal=True, show_goals=True, show_goal_labels=True,
               show_hud=True, update_display=True):
        """
        Render scene w/ optional goal overlays and HUD.
        args:
            - highlight_goal: if True, current target goal is lit up yellow and target box is red.
              ! IMP: set to False when collecting data for diffusion policy baseline
              since it won't have a lit up goal during test-time deployment.
            - show_goals: if False, skip all goal overlays (for clean RGB capture)
            - show_goal_labels: if False, skip "G0", "G1" text labels on goals
            - show_hud: if False, skip HUD text (for clean RGB capture)
            - update_display: if False, draw to surface but don't flip the display.
              Used for clean RGB capture so the user doesn't see the clean frame flash.
        """
        import pygame

        self.renderer.window.fill(self.renderer.background_color)
        if show_goals:
            self._draw_goals(highlight_current=highlight_goal, show_labels=show_goal_labels)

        # draw pymunk shapes manually for correct layering (goals underneath, boxes on top)
        static_labels = {"wall", "obstacle", "corner"}
        all_poly = [s for s in self.space.shapes if isinstance(s, pymunk.Poly)]
        statics = [s for s in all_poly if getattr(s, "label", "") in static_labels]
        dyn_solid = [s for s in all_poly if getattr(s, "label", "") not in static_labels and not s.sensor]
        dyn_sensor = [s for s in all_poly if getattr(s, "label", "") not in static_labels and s.sensor]

        # identify target box shape for highlighting (user display only)
        target_box_body = None
        if highlight_goal and self.current_box_idx is not None:
            target_box_body = self.box_bodies[self.current_box_idx]

        for shape in statics + dyn_solid + dyn_sensor:
            color = getattr(shape, "color", (128, 128, 128, 255))
            if target_box_body is not None and shape.body == target_box_body and not shape.sensor:
                color = (255, 150, 150, 255)  # light red for target box
            pts = [self.renderer.to_pygame(shape.body.local_to_world((x, y)))
                   for x, y in shape.get_vertices()]
            pygame.draw.polygon(self.renderer.window, color, pts)

        if show_hud:
            self._draw_hud()
        if update_display:
            pygame.display.update()

    def _draw_goals(self, highlight_current=True, show_labels=True):
        import pygame

        # rendered size = box square + tolerance on each side
        half_side = max(self.box_length, self.box_width) / 2 + self.goal_tolerance

        for i, g in enumerate(self.goal_slots):
            gx, gy = g["position"]

            # color -> green fill for all goals and current target goal is yellow
            if g["is_filled"]:
                fill = (0, 200, 0, 100)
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

            # alpha fill via surface blit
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

    def _draw_hud(self):
        import pygame

        font = pygame.font.SysFont(None, 22)
        lines = [
            f"Ep {self.episode_idx}  |  Step {self.step_count}  |  Placed {len(self.placed_boxes)}/{len(self.goal_slots)}",
        ]
        if self.current_skill:
            lines.append(f"Skill: {self.current_skill}")
        if self.current_box_idx is not None:
            lines.append(f"Target: box_{self.current_box_idx} -> goal_{self.current_goal_idx}")
        if self.episode_discard:
            lines.append("!!! EPISODE WILL BE DISCARDED !!!")
        if self.buffer_countdown > 0:
            lines.append(f"Buffer: {self.buffer_countdown} frames -- REVERSE NOW")

        y = 8
        for line in lines:
            txt = font.render(line, True, (10, 10, 10))
            self.renderer.window.blit(txt, (8, y))
            y += 20

    def get_rgb_array(self, size=None):
        """Return current frame as (H, W, 3) uint8 RGB array."""
        return self.renderer.get_rgb_array(size=size)

    def close(self):
        if self.renderer:
            self.renderer.close()
