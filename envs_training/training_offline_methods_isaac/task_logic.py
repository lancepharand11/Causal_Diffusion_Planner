import math
import random

import numpy as np

# NOTE: most of this is just copied from env.py under training_offline_methods


def make_goal_dict(gx, gy):
    return {"position": (gx, gy), "is_filled": False, "assigned_box": None}

def goal_overlaps(gx, gy, goal_slots, box_side, goal_tolerance, static_obs_bounds=None):
    """
    True if a goal at (gx, gy) would overlap an existing goal or the static obstacle
    """
    # goals overlap if their squares intersect
    half = box_side / 2 + goal_tolerance + 0.05
    for g in goal_slots:
        if abs(gx - g["position"][0]) < 2 * half and abs(gy - g["position"][1]) < 2 * half:
            return True

    if static_obs_bounds is not None:
        sx0, sy0, sx1, sy1 = static_obs_bounds
        m = box_side / 2 + 0.5
        if sx0 - m < gx < sx1 + m and sy0 - m < gy < sy1 + m:
            return True
    return False

def generate_goal_slots(cfg, box_side, static_obs_bounds=None, rng=random):
    """
    Generate goal slots with the 50/50 cluster-vs-spread logic

    Returns a list of goal-slot dicts

    args:
        - cfg: parsed config dict
        - box_side: max(box dims), square goal side
        - static_obs_bounds: (x0, y0, x1, y1) or None
    """
    g_cfg = cfg["goal"]
    n_goals = rng.randint(g_cfg["min_count"], g_cfg["max_count"])

    # valid region (arena centred at (0, 0))
    robot_width = cfg["robot"]["bumper_width"]
    goal_margin = 1.5 * robot_width
    w_valid = cfg["arena"]["width"] / 2 - goal_margin
    h_valid = cfg["arena"]["height"] / 2 - goal_margin

    goal_side = box_side
    goal_tol = g_cfg["tolerance"]

    goal_slots = []
    placed = 0
    attempts = 0

    while placed < n_goals and attempts < 2000:
        attempts += 1
        remaining = n_goals - placed
        use_cluster = rng.random() < 0.5 and remaining >= 3

        if use_cluster:
            cluster_size = min(rng.choice([3, 4]), remaining)
            line_dir = rng.choice([0, 1])  # 0=horiz, 1=vert
            spacing = goal_side + 2 * goal_tol  # adjacent rendered goals touch
            extent = (cluster_size - 1) * spacing / 2

            mx = extent if line_dir == 0 else 0
            my = extent if line_dir == 1 else 0
            if mx > w_valid or my > h_valid:
                continue

            cx = rng.uniform(-w_valid + mx, w_valid - mx)
            cy = rng.uniform(-h_valid + my, h_valid - my)

            new_goals = []
            ok = True
            for k in range(cluster_size):
                offset = (k - (cluster_size - 1) / 2) * spacing
                gx = cx + (offset if line_dir == 0 else 0)
                gy = cy + (offset if line_dir == 1 else 0)
                if goal_overlaps(gx, gy, goal_slots, box_side, goal_tol, static_obs_bounds):
                    ok = False
                    break
                new_goals.append(make_goal_dict(gx, gy))

            if ok and len(new_goals) == cluster_size:
                goal_slots.extend(new_goals)
                placed += cluster_size
        else:
            # spread: single goal
            gx = rng.uniform(-w_valid, w_valid)
            gy = rng.uniform(-h_valid, h_valid)
            if not goal_overlaps(gx, gy, goal_slots, box_side, goal_tol, static_obs_bounds):
                goal_slots.append(make_goal_dict(gx, gy))
                placed += 1

    # fallback for remaining
    while placed < g_cfg["min_count"] and attempts < 6000:
        attempts += 1
        gx = rng.uniform(-w_valid, w_valid)
        gy = rng.uniform(-h_valid, h_valid)
        if not goal_overlaps(gx, gy, goal_slots, box_side, goal_tol, static_obs_bounds):
            goal_slots.append(make_goal_dict(gx, gy))
            placed += 1

    return goal_slots


def sample_box_positions(n, cfg, goal_slots, robot_xy=None, static_obs_bounds=None, rng=random):
    """
    sample n collision-free box spawn (x, y) positions
    
    Returns list[(x, y)]
    """
    box_side = cfg["box"]["size"]
    robot_width = cfg["robot"]["bumper_width"]
    box_margin = 2.0 * robot_width
    w = cfg["arena"]["width"] / 2 - box_margin
    h = cfg["arena"]["height"] / 2 - box_margin
    min_sep = box_side * 1.8

    occupied = [g["position"] for g in goal_slots]
    if robot_xy is not None:
        occupied.append((robot_xy[0], robot_xy[1]))

    positions = []
    placed = 0
    attempts = 0
    while placed < n and attempts < 5000:
        attempts += 1
        bx = rng.uniform(-w, w)
        by = rng.uniform(-h, h)

        if static_obs_bounds is not None:
            sx0, sy0, sx1, sy1 = static_obs_bounds
            m = box_side / 2 + 0.5
            if sx0 - m < bx < sx1 + m and sy0 - m < by < sy1 + m:
                continue

        if any(math.hypot(bx - ox, by - oy) < min_sep for ox, oy in occupied):
            continue

        positions.append((bx, by))
        occupied.append((bx, by))
        placed += 1
    return positions


def sample_robot_pose(cfg, goal_slots, static_obs_bounds=None, rng=random):
    """
    Rejection-sample a robot start pose (x, y, yaw) away from goals/obstacle
    """
    robot_width = cfg["robot"]["bumper_width"]
    w = cfg["arena"]["width"] / 2 - robot_width
    h = cfg["arena"]["height"] / 2 - robot_width
    min_sep = robot_width * 2

    occupied = [g["position"] for g in goal_slots]
    if static_obs_bounds is not None:
        sx0, sy0, sx1, sy1 = static_obs_bounds
        occupied.append(((sx0 + sx1) / 2, (sy0 + sy1) / 2))

    rx, ry = 0.0, 0.0
    for _ in range(500):
        rx = rng.uniform(-w, w)
        ry = rng.uniform(-h, h)
        if static_obs_bounds is not None:
            m = robot_width
            if sx0 - m < rx < sx1 + m and sy0 - m < ry < sy1 + m:
                continue
        if all(math.hypot(rx - ox, ry - oy) > min_sep for ox, oy in occupied):
            break

    yaw = rng.uniform(0, 2 * math.pi)
    return (rx, ry, yaw)


def greedy_next_assignment(robot_xy, box_positions, goal_slots, placed_boxes,
                           skipped_boxes, assignments):
    """
    Nearest unplaced box to robot -> nearest unassigned goal for that box
    Returns (box_idx, goal_idx) or (None, None)
    """
    robot_pos = np.asarray(robot_xy, dtype=float)

    best_box, best_dist = None, float("inf")
    for i, bp in enumerate(box_positions):
        if i in placed_boxes or i in skipped_boxes:
            continue
        d = np.linalg.norm(np.asarray(bp, dtype=float) - robot_pos)
        if d < best_dist:
            best_dist = d
            best_box = i

    if best_box is None:
        return None, None

    box_pos = np.asarray(box_positions[best_box], dtype=float)
    assigned_goals = set(assignments.values())
    best_goal, best_gd = None, float("inf")
    for j, g in enumerate(goal_slots):
        if j in assigned_goals:
            continue
        d = np.linalg.norm(np.asarray(g["position"], dtype=float) - box_pos)
        if d < best_gd:
            best_gd = d
            best_goal = j

    if best_goal is not None:
        assignments[best_box] = best_goal
        goal_slots[best_goal]["assigned_box"] = best_box
    return best_box, best_goal


def solve_tsp_tour_or_fallback(world_state, attribute_dict):
    from tsp_planner.planner import TSPPlanner

    try:
        planner = TSPPlanner()
        planner.snapshot(world_state, attribute_dict)
        n_boxes = len(planner.state.boxes)
        n_goals = len(planner.state.goals)
        if n_boxes != n_goals:
            raise RuntimeError(
                f"TSP requires balanced boxes/goals; got {n_boxes} boxes and "
                f"{n_goals} goals (likely sample_box_positions couldn't fit all boxes)."
            )

        tour = planner.solve()  # ["start", "box_a", "goal_x", ..., "end"]
        body = tour[1:-1]
        if len(body) % 2 != 0:
            raise RuntimeError(f"TSP returned non-alternating tour of length {len(body)}: {tour}")

        pairs = []
        for i in range(0, len(body), 2):
            a, b = body[i], body[i + 1]
            if not (a.startswith("box_") and b.startswith("goal_")):
                raise RuntimeError(f"TSP tour pair ({a}, {b}) is not box->goal; tour={tour}")
            pairs.append((int(a.split("_")[1]), int(b.split("_")[1])))

        print("  TSP tour: " + " -> ".join(f"box_{b}@goal_{g}" for b, g in pairs))
        return pairs
    except Exception as e:
        print(f"  [WARN] TSP failed ({type(e).__name__}: {e}); "
              f"falling back to greedy for the rest of this episode.")
        return []


def tsp_next_assignment(world_state, attribute_dict, robot_xy, box_positions, goal_slots,
                        placed_boxes, skipped_boxes, assignments, tour_cache):
    if tour_cache[0] is None:
        tour_cache[0] = solve_tsp_tour_or_fallback(world_state, attribute_dict)

    if not tour_cache[0]:
        # TSP failed earlier this episode -> stay on greedy
        return greedy_next_assignment(robot_xy, box_positions, goal_slots,
                                      placed_boxes, skipped_boxes, assignments)

    for box_idx, goal_idx in tour_cache[0]:
        if box_idx in placed_boxes or box_idx in skipped_boxes:
            continue
        if box_idx not in assignments:
            assignments[box_idx] = goal_idx
            goal_slots[goal_idx]["assigned_box"] = box_idx
        return box_idx, goal_idx

    return None, None


def classify_skill(robot_xy, box_xy, in_contact, prev_skill, disengage_radius):
    dist = math.hypot(robot_xy[0] - box_xy[0], robot_xy[1] - box_xy[1])

    if in_contact:
        return "PushBoxToGoal"
    if prev_skill == "PushBoxToGoal" and dist < disengage_radius:
        return "PushBoxToGoal"
    return "NavigateTo"


def check_box_placed(box_xy, goal_pos, robot_xy, goal_tolerance, disengage_radius):
    """
    True if the target box is within goal_tolerance of the goal AND the robot
    is beyond disengage_radius
    """
    dx = abs(box_xy[0] - goal_pos[0])
    dy = abs(box_xy[1] - goal_pos[1])
    if not (dx < goal_tolerance and dy < goal_tolerance):
        return False

    # robot must be beyond disengage_radius before we confirm placement
    dist = math.hypot(robot_xy[0] - box_xy[0], robot_xy[1] - box_xy[1])
    if dist < disengage_radius:
        return False
    return True


def check_placed_box_integrity(placed_box_poses, current_box_positions, contact_fn,
                               drift_thresh=0.05):
    """
    Return the idx of the first placed box that drifted > drift_thresh or is in
    robot contact (=> discard episode) else None
    
    args:
        - placed_box_poses: dict idx -> (px, py, pyaw) snapshot at placement time
        - current_box_positions: indexable by box idx -> (x, y, ...) current pose
    """
    for idx, pose in placed_box_poses.items():
        px, py = pose[0], pose[1]
        cx, cy = current_box_positions[idx][0], current_box_positions[idx][1]
        if math.hypot(cx - px, cy - py) > drift_thresh:
            return idx
        if contact_fn(idx):
            return idx
    return None
