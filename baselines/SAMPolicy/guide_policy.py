import math

import numpy as np


class SAMGuidePolicy:
    """
    Heuristic guide-policy for jump starting the SAM policy
    
    got the idea from: https://arxiv.org/pdf/2204.02372 

    The env picks a (current_box_idx, current_goal_idx) pair from its cached TSP tour 
        - guide policy just reads those and emits a pixel-waypoint action per env step
        doing this seq of steps: navigate -> sidestep -> push -> disengage 
    
    When the robot is stuck on the current pair (placed-box / wall blocking the path) the guide
    calls env.skip_current_task() and the env advances to the next tour pair.
    """
    def __init__(self,
                 push_overshoot=0.01,
                 disengage_distance=0.15,
                 approach_margin=0.05,
                 push_side_dist=0.10,
                 at_pre_push_tol=0.10,
                 stuck_move_threshold=0.02,
                 stuck_step_threshold=100,
                 debug=False):
        self.push_overshoot = push_overshoot
        self.disengage_distance = disengage_distance
        self.approach_margin = approach_margin
        self.push_side_dist = push_side_dist
        self.at_pre_push_tol = at_pre_push_tol
        
        # stuck-detector -> if robot disp between consecutive act() calls
        # is below stuck_move_threshold for stuck_step_threshold calls in a row
        # then call skip_current_task
        self.stuck_move_threshold = stuck_move_threshold
        self.stuck_step_threshold = stuck_step_threshold
        self.debug = debug
        self._act_call_count = 0

        # set from env geometry on reset()
        self.approach_offset = None
        self._arena_hw = None
        self._arena_hh = None

        self._last_robot_pos = None
        self._stuck_steps = 0
        self._last_target_box = None

    def reset(self, env):
        """
        Call once after env.reset()
        Caches per-episode geometry
        """
        box_half = max(env.box_length, env.box_width) / 2
        robot_half = env.cfg["robot"]["bumper_width"] / 2
        
        # pre-push standoff: box_half + robot_half + margin
        self.approach_offset = box_half + robot_half + self.approach_margin

        # arena interior, leave robot radius of clearance so clipped targets
        # don't pin the robot against a wall
        self._arena_hw = env.env_width / 2 - robot_half
        self._arena_hh = env.env_height / 2 - robot_half

        self._last_robot_pos = None
        self._stuck_steps = 0
        self._last_target_box = None

    def act(self, env):
        """Return a SAM action_idx for the current env state."""
        bi = env.current_box_idx
        gi = env.current_goal_idx
        if bi is None or gi is None:
            return 0  # env has no task (tour exhausted) -> stay

        # detect env's task advancement (placement or skip) -> reset stuck history
        # so the fresh pair doesn't inherit the prior pair's counters
        if bi != self._last_target_box:
            self._stuck_steps = 0
            self._last_robot_pos = None
            self._last_target_box = bi

        # stuck-detector -> if robot hasn't moved across recent act() calls, the
        # current pair is unreachable
        robot = env._robot.position
        cur_pos = np.array([robot.x, robot.y])
        if self._last_robot_pos is not None:
            moved = float(np.linalg.norm(cur_pos - self._last_robot_pos))
            if moved < self.stuck_move_threshold:
                self._stuck_steps += 1
            else:
                self._stuck_steps = 0
        self._last_robot_pos = cur_pos

        if self._stuck_steps >= self.stuck_step_threshold:
            print(f"[GuidePolicy] stuck on box_{bi}->goal_{gi} for "
                  f"{self._stuck_steps} steps; signalling env to skip.")
            env.skip_current_task()
            self._stuck_steps = 0
            self._last_robot_pos = None
            self._last_target_box = None
            return 0  # stay one step; env reassigns on next frame

        box = env.box_bodies[bi].position
        goal = env.goal_slots[gi]["position"]

        # push direction: box -> goal, unit
        push_vec = np.array([goal[0] - box.x, goal[1] - box.y], dtype=float)
        push_dist = float(np.linalg.norm(push_vec))
        if push_dist < 1e-6:
            u = np.array([1.0, 0.0])  # degenerate: box already at goal
        else:
            u = push_vec / push_dist

        # phase selection -> recomputed every call
        in_zone = (abs(box.x - goal[0]) < env.goal_tolerance and
                   abs(box.y - goal[1]) < env.goal_tolerance)
        pre_push = np.array([box.x - u[0] * self.approach_offset,
                             box.y - u[1] * self.approach_offset])
        at_pre_push = math.hypot(robot.x - pre_push[0],
                                 robot.y - pre_push[1]) < self.at_pre_push_tol
        robot_to_box = np.array([box.x - robot.x, box.y - robot.y], dtype=float)
        robot_to_box_dist = float(np.linalg.norm(robot_to_box))
        
        # means robot sits on push-side (behind box)
        on_push_side = bool(np.dot(robot_to_box, u) > 0)

        # sidestep triggers when robot is on the goal-side of the box AND close
        # enough that a straight-line drive to pre_push would push the box in wrong direction
        # -> it moves perpendicular to push direction so the next navigate can route around the box
        sidestep_trigger_dist = self.approach_offset + 0.05
        need_sidestep = (not on_push_side) and robot_to_box_dist < sidestep_trigger_dist

        if in_zone:
            # drive directly away from box so env's disengage check passes
            phase = "DISENGAGE"
            away = np.array([robot.x - box.x, robot.y - box.y], dtype=float)
            d = float(np.linalg.norm(away))
            away = -u if d < 1e-6 else away / d
            target_x = robot.x + away[0] * self.disengage_distance
            target_y = robot.y + away[1] * self.disengage_distance
        elif at_pre_push or (on_push_side and robot_to_box_dist < self.push_side_dist):
            # aim past the goal so the straight-line drive carries box through
            phase = "PUSH"
            target_x = goal[0] + u[0] * self.push_overshoot
            target_y = goal[1] + u[1] * self.push_overshoot
        elif need_sidestep:
            # see abvove
            phase = "SIDESTEP"
            perp = np.array([-u[1], u[0]])  # rotate u by 90 deg CCW
            # pick the perp side robot is closer to
            robot_rel_box = np.array([robot.x - box.x, robot.y - box.y])
            if float(np.dot(robot_rel_box, perp)) < 0:
                perp = -perp
            sidestep_d = self.approach_offset + 0.10
            target_x = box.x + perp[0] * sidestep_d
            target_y = box.y + perp[1] * sidestep_d
        else:
            # head to pre-push pose behind the box
            phase = "NAVIGATE"
            target_x = float(pre_push[0])
            target_y = float(pre_push[1])

        # clip target into the arena interior so we never aim past a wall
        # (boxes near walls can produce pre_push / disengage targets out of bounds)
        target_x = float(np.clip(target_x, -self._arena_hw, self._arena_hw))
        target_y = float(np.clip(target_y, -self._arena_hh, self._arena_hh))

        action_idx = env._world_to_action_idx(target_x, target_y)
        self._act_call_count += 1
        if self.debug:
            pre_push_dist = math.hypot(robot.x - pre_push[0], robot.y - pre_push[1])
            print(
                f"[guide #{self._act_call_count:04d}] "
                f"(b{bi}->g{gi}) phase={phase:8s} "
                f"r_box={robot_to_box_dist:.3f} r_pre={pre_push_dist:.3f} "
                f"push_side={int(on_push_side)} stuck={self._stuck_steps} "
                f"tgt=({target_x:+.2f},{target_y:+.2f}) act={action_idx}"
            )
        return action_idx
