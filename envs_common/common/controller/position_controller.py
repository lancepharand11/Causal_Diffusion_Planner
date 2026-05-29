import numpy as np


def restrict_heading_range(heading):
    return np.mod(heading + np.pi, 2 * np.pi) - np.pi

class PositionController:
    """
    Simple position controller for the diffusion planners

    ! Uses unnormalized robot trajectory

    args:
        - map_width: arena width in m
        - map_height: arena height in m
        - heading_thresh: rad below which heading is treated as aligned
        - arrival_thresh: m below which target is treated as reached

    Output format: (N, 3) where 3 is (x, y, heading)
    """
    def __init__(self, map_width, map_height, obs_dt=0.5, max_lin_velo=0.13, max_ang_velo=2.7,
                 max_lin_accel=0.18, max_ang_accel=5.0,
                 Kp_pos=1.0, Kp_heading=2.0, arrival_thresh=0.01, heading_thresh=0.05,
                 Ki_x=0.2, Ki_y=0.2, Ki_theta=0.3, int_clamp_xy=0.5, int_clamp_theta=0.5):
        self.map_width = map_width
        self.map_height = map_height
        self.obs_dt = float(obs_dt)
        # NOTE: Kp_pos is a small term in the Kanayama controller below, only used by compute_control_p_simple
        self.Kp_pos = Kp_pos
        self.Kp_heading = Kp_heading
        self.arrival_thresh = arrival_thresh
        self.heading_thresh = heading_thresh
        self.max_lin_velo = max_lin_velo
        self.max_ang_velo = max_ang_velo
        # ! IMP: slew rate caps. bound |dv|, |dw| per control tick to prevent the
        # sudden speed-up at segment / replan boundaries that pushes the box into
        # overshoot via momentum. caller passes dt to compute_control.
        self.max_lin_accel = float(max_lin_accel)
        self.max_ang_accel = float(max_ang_accel)
        # slew state -> see reset()
        self._prev_v = 0.0
        self._prev_w = 0.0
        # ! IMP: monotonic path-progress index for pure pursuit -> bounds the
        # closest-point search to a forward window so the controller can't
        # cut loops on self-intersecting paths. reset on each new plan.
        self._path_progress_idx = 0

        # ! tuned, don't touch
        self.Ky = 1.0 # 9
        self.Kx = 1.0 # 1.2
        self.Ktheta = 2.0 #6

        # ! integral gains for Kanayama -> address steady-state drift along/across-track
        # and residual heading bias. default 0.0 -> reduces to vanilla Kanayama.
        self.Ki_x = float(Ki_x)
        self.Ki_y = float(Ki_y)
        self.Ki_theta = float(Ki_theta)
        # ! IMP: anti-windup clamps on the integrator state (m*s, m*s, rad*s).
        # bounds the accumulated error so a sustained saturation doesn't pile up
        # integral that then overshoots once the error sign flips.
        self.int_clamp_xy = float(int_clamp_xy)
        self.int_clamp_theta = float(int_clamp_theta)
        # integrator state -> see reset()
        self._int_e_x = 0.0
        self._int_e_y = 0.0
        self._int_e_theta = 0.0

    def reset(self):
        """Zero slew + integrator state. Call when starting a new plan / re-planning"""
        self._prev_v = 0.0
        self._prev_w = 0.0
        self._path_progress_idx = 0
        # ! flush integrators on replan -> stale accumulated error from the prev
        # plan would otherwise bias the first few ticks of the new plan
        self._int_e_x = 0.0
        self._int_e_y = 0.0
        self._int_e_theta = 0.0

    def convert_waypoints(self, robot_current_pose, robot_future_traj):
        """
        Build a (N, 3) waypoint path from the planner's predicted poses + the
        robot's current pose, and tag each segment forward / reverse.

        args:
            - robot_current_pose: (4,) unnormalized [x, y, sin(theta), cos(theta)]
            - robot_future_traj: (Tp, 4) unnormalized [x, y, sin(theta), cos(theta)]

        returns:
            - path: (N, 3) [x, y, heading]
            - move_signs: (N-1,) +1 forward, -1 reverse
        """
        cur_xy = robot_current_pose[:2]
        cur_heading = np.arctan2(robot_current_pose[2], robot_current_pose[3])

        waypoints = [[cur_xy[0], cur_xy[1], cur_heading]]

        for t in range(robot_future_traj.shape[0]):
            x, y = robot_future_traj[t, 0], robot_future_traj[t, 1]
            heading = np.arctan2(robot_future_traj[t, 2], robot_future_traj[t, 3])

            # clamp to arena bounds
            x = np.clip(x, -self.map_width / 2, self.map_width / 2)  # width is x
            y = np.clip(y, -self.map_height / 2, self.map_height / 2)

            waypoints.append([x, y, heading])
        
        path = np.array(waypoints)

        move_signs = np.ones(len(path) - 1)
        for i in range(len(move_signs)):
            dx = path[i + 1, 0] - path[i, 0]
            dy = path[i + 1, 1] - path[i, 1]
            disp_vec = np.array([dx, dy], dtype=np.float32)

            heading_i = path[i, 2]
            heading_vec = np.array([np.cos(heading_i), np.sin(heading_i)], dtype=np.float32)
            forward_dot = np.dot(disp_vec, heading_vec)
            if forward_dot < 0:
                move_signs[i] = -1  # reversing at this step

        return path, move_signs

    def compute_control(self, robot_pose, path, t_elapsed, move_signs, dt=1.0/30.0):
        """
        Kanayama control law for a differential-drive robot

        args:
            - robot_pose: (4,) [x, y, sin(theta), cos(theta)]
            - path: (N, 3) [x, y, heading]
            - t_elapsed: seconds since path started
            - move_signs: (N-1,) +1 forward, -1 reverse
            - dt: control tick duration in seconds. used for slew-rate limiting.
                  default = 1/30 to match render_fps=30

        returns: (v, w, dist_to_end)
        """
        assert len(move_signs) > 0, "Need to provide move signs"

        N = int(path.shape[0])

        # per-segment duration stretched so v_ref <= max_lin_velo
        seg_lens = np.linalg.norm(path[1:, :2] - path[:-1, :2], axis=1)  # (N-1,)
        v_ref_raw = seg_lens / self.obs_dt  # (N-1,) speed required at original rate
        scale = np.maximum(1.0, v_ref_raw / self.max_lin_velo)  # (N-1,) >= 1
        seg_durs = self.obs_dt * scale  # (N-1,) stretched per-segment duration
        seg_starts = np.concatenate([[0.0], np.cumsum(seg_durs)])  # (N,)
        total_dur = max(float(seg_starts[-1]), 1e-6)

        x, y = float(robot_pose[0]), float(robot_pose[1])
        theta = float(np.arctan2(robot_pose[2], robot_pose[3]))
        dist_to_end = float(np.linalg.norm(path[-1, :2] - np.array([x, y])))

        # locate segment k by cumulative seg_starts
        t = float(np.clip(t_elapsed, 0.0, total_dur - 1e-9))
        k = int(np.searchsorted(seg_starts, t, side='right') - 1)
        k = min(max(k, 0), N - 2)
        seg_dur = float(seg_durs[k])
        alpha = (t - float(seg_starts[k])) / seg_dur  # frac through current seg

        p0 = path[k]
        p1 = path[k + 1]

        # interpolated reference pose
        x_ref = p0[0] + alpha * (p1[0] - p0[0])
        y_ref = p0[1] + alpha * (p1[1] - p0[1])
        dtheta = restrict_heading_range(p1[2] - p0[2])
        theta_ref = restrict_heading_range(p0[2] + alpha * dtheta)

        # ref velos (constant within segment k). seg_dur is the per-segment stretched
        # duration -> |v_ref| <= max_lin_velo by construction
        sign = float(move_signs[k])
        seg_len = float(seg_lens[k])
        # OLD: seg_len = float(np.linalg.norm(p1[:2] - p0[:2]))
        v_ref = sign * seg_len / seg_dur
        w_ref = dtheta / seg_dur

        # put pose error in robot frame -> helps address drift
        dx = x_ref - x
        dy = y_ref - y
        e_x = np.cos(theta) * dx + np.sin(theta) * dy
        e_y = -np.sin(theta) * dx + np.cos(theta) * dy
        e_theta = restrict_heading_range(theta_ref - theta)  # how much to rotate to address error

        # floor keeps Ky / Ktheta feedback from going dead on tiny segments
        v_floor = 0.05
        v_gain = max(v_ref, v_floor) if v_ref >= 0 else min(v_ref, -v_floor)

        # ! accumulate integral state w/ anti-windup clamp -> trapezoidal-ish via dt
        self._int_e_x = float(np.clip(self._int_e_x + e_x * dt,
                                      -self.int_clamp_xy, self.int_clamp_xy))
        self._int_e_y = float(np.clip(self._int_e_y + e_y * dt,
                                      -self.int_clamp_xy, self.int_clamp_xy))
        self._int_e_theta = float(np.clip(self._int_e_theta + e_theta * dt,
                                          -self.int_clamp_theta, self.int_clamp_theta))

        # Kanayama control law w/ integral terms (P -> PI)
        v = v_ref * np.cos(e_theta) + self.Kx * e_x + self.Ki_x * self._int_e_x
        w = (w_ref
             + v_gain * (self.Ky * e_y + self.Ktheta * np.sin(e_theta))
             + self.Ki_y * self._int_e_y
             + self.Ki_theta * self._int_e_theta)

        # magnitude clip w/ kinematic brake so v can decelerate to 0 by path end under the accel limit
        v_brake = float(np.sqrt(2.0 * 0.3 * self.max_lin_accel * max(dist_to_end, 0.0)))
        v_cap = min(self.max_lin_velo, v_brake)
        # OLD: v = float(np.clip(v, -self.max_lin_velo, self.max_lin_velo))
        v = float(np.clip(v, -v_cap, v_cap))

        # magnitude clip
        w = float(np.clip(w, -self.max_ang_velo, self.max_ang_velo))

        # ! IMP: slew-rate clip -> bounds |dv|, |dw| per tick so segment-to-segment transitions stay smooth
        dv_max = self.max_lin_accel * dt
        dw_max = self.max_ang_accel * dt
        v = float(np.clip(v, self._prev_v - dv_max, self._prev_v + dv_max))
        w = float(np.clip(w, self._prev_w - dw_max, self._prev_w + dw_max))
        self._prev_v = v
        self._prev_w = w

        return (v, w, dist_to_end)

    def compute_control_p_simple(self, robot_pose, target_waypoint, move_sign=1):
        """
        Simple proportional controller w/ dynamic forward / reverse picking

        args:
            - robot_pose: (4,) [x, y, sin(theta), cos(theta)]
            - target_waypoint: (3,) [x, y, heading]

        returns: (fwd_velo, ang_velo, dist_to_target)
        """
        robot_xy = robot_pose[:2]
        robot_heading = np.arctan2(robot_pose[2], robot_pose[3])
        target_xy = target_waypoint[:2]

        diff = target_xy - robot_xy
        dist = np.linalg.norm(diff, 2)

        if dist < self.arrival_thresh:
            return 0.0, 0.0, dist

        # dynamic forward / reverse picker
        # rotation from the current heading -> body should never rotate more than 90
        angle_to_target = np.arctan2(diff[1], diff[0])
        err_forward = restrict_heading_range(angle_to_target - robot_heading)
        err_reverse = restrict_heading_range(angle_to_target + np.pi - robot_heading)
        if abs(err_forward) <= abs(err_reverse):
            use_sign = 1.0
            err = err_forward
        else:
            use_sign = -1.0
            err = err_reverse

        # gate forward speed by alignment so robot doesn't drive blindly while still rotating
        cos_gate = max(np.cos(err), 0.0)
        fwd_velo = float(np.clip(
            use_sign * self.Kp_pos * dist * cos_gate,
            -self.max_lin_velo, self.max_lin_velo,
        ))
        ang_velo = float(np.clip(
            self.Kp_heading * err,
            -self.max_ang_velo, self.max_ang_velo,
        ))
        return fwd_velo, ang_velo, dist

    def compute_control_pure_pursuit(self, robot_pose, path_xy, lookahead_dist,
                                      v_target=None, dt=1.0/30.0):
        """
        Pure-pursuit XY-only path tracker
            - heading predictions AREN'T used
            - controller steers toward a lookahead point on the path, holding
              an approximately constant forward speed, so it stays smooth on curvy
              trajectories where a go-to-waypoint P controller would brake at each
              bend via the cosine alignment gate

        Forward-only: front bumper always leads. When the lookahead is more
        than ~60 degrees off forward, rotate in place toward it (v=0) -> else
        standard pure pursuit w/ forward v.

        ! IMP: loop-safe. a monotonic _path_progress_idx bounds the closest-point
        search to a small forward window, so a self-intersecting path won't
        cut loops via Euclidean-closest jumps.

        Terminal handling: when no segment intersects the L_d circle ahead,
        aim at the path endpoint. the kinematic brake on v decays speed
        toward zero so robot stops cleanly at the last point.

        args:
            - robot_pose: (4,) [x, y, sin(theta), cos(theta)]
            - path_xy: (N, 2) waypoints in world frame
            - lookahead_dist: L_d in meters
            - v_target: target forward speed (m/s). default = self.max_lin_velo
            - dt: control tick for slew-rate clip

        returns: (v, w, dist_to_end)
        """
        if v_target is None:
            v_target = self.max_lin_velo

        x, y = float(robot_pose[0]), float(robot_pose[1])
        theta = float(np.arctan2(robot_pose[2], robot_pose[3]))
        robot_xy = np.array([x, y], dtype=np.float32)

        path_xy = np.asarray(path_xy, dtype=np.float32)
        dist_to_end = float(np.linalg.norm(path_xy[-1] - robot_xy))

        if dist_to_end < self.arrival_thresh:
            self._prev_v = 0.0
            self._prev_w = 0.0
            return 0.0, 0.0, dist_to_end

        # OLD: closest_idx = int(np.argmin(np.linalg.norm(path_xy - robot_xy, axis=1)))
        # global argmin cut loops on self-intersecting paths -> when the robot
        # was on the inbound side of a loop, the outbound side was closer in
        # Euclidean terms, so the lookahead jumped over the loop. bounded
        # forward search constrained by a monotonic progress index keeps
        # closest_idx advancing along path order, not Euclidean proximity.
        search_start = int(self._path_progress_idx)
        # forward window -> a handful of waypoints (~0.4m at obs_dt=0.5,
        # max_lin_velo=0.13 -> ~6 waypoints of nominal spacing). tighter
        # = more loop-protection but less drift-recovery, wider = inverse.
        search_end = min(len(path_xy), search_start + 6)
        local_diffs = path_xy[search_start:search_end] - robot_xy[None, :]
        local_dists = np.linalg.norm(local_diffs, axis=1)
        closest_idx = search_start + int(np.argmin(local_dists))
        self._path_progress_idx = closest_idx

        # walk forward from the closest segment -> first segment that the
        # L_d circle intersects gives the lookahead point. take the farther
        # root so we keep moving forward along the path.
        L_d = float(lookahead_dist)
        target = None
        for i in range(closest_idx, len(path_xy) - 1):
            p0 = path_xy[i]
            p1 = path_xy[i + 1]
            d = p1 - p0
            f = p0 - robot_xy
            a = float(np.dot(d, d))
            if a < 1e-12:
                continue
            b = 2.0 * float(np.dot(f, d))
            c = float(np.dot(f, f)) - L_d * L_d
            disc = b * b - 4.0 * a * c
            if disc < 0:
                continue
            sqrt_disc = float(np.sqrt(disc))
            alpha = (-b + sqrt_disc) / (2.0 * a)
            if 0.0 <= alpha <= 1.0:
                target = p0 + alpha * d
                break
            alpha = (-b - sqrt_disc) / (2.0 * a)
            if 0.0 <= alpha <= 1.0:
                target = p0 + alpha * d
                break

        # no intersection -> tail of path is inside the L_d circle; aim at endpoint
        if target is None:
            target = path_xy[-1]

        # target in robot body frame
        dx = float(target[0] - x)
        dy = float(target[1] - y)
        lx = np.cos(theta) * dx + np.sin(theta) * dy
        ly = -np.sin(theta) * dx + np.cos(theta) * dy
        L_eff_sq = lx * lx + ly * ly
        if L_eff_sq < 1e-9:
            return 0.0, 0.0, dist_to_end

        # kinematic brake -> decay v to 0 at the path endpoint under accel limit
        v_brake = float(np.sqrt(2.0 * self.max_lin_accel * max(dist_to_end, 0.0)))
        v_mag = min(abs(v_target), self.max_lin_velo, v_brake)

        # forward-only -> front bumper always leads.
        # when the lookahead is more than 60 degrees off the forward axis,
        # rotate in place toward it (no forward speed). otherwise standard pure pursuit w/ forward v.
        err = float(np.arctan2(ly, lx))
        if abs(err) > np.pi / 3:
            v = 0.0
            w = float(np.clip(self.Kp_heading * err,
                              -self.max_ang_velo, self.max_ang_velo))
        else:
            kappa = 2.0 * ly / L_eff_sq
            v = v_mag
            w = float(np.clip(v_mag * kappa,
                              -self.max_ang_velo * 0.7, self.max_ang_velo * 0.7))

        dv_max = self.max_lin_accel * dt
        dw_max = self.max_ang_accel * dt
        v = float(np.clip(v, self._prev_v - dv_max, self._prev_v + dv_max))
        w = float(np.clip(w, self._prev_w - dw_max, self._prev_w + dw_max))
        self._prev_v = v
        self._prev_w = w

        return v, w, dist_to_end
