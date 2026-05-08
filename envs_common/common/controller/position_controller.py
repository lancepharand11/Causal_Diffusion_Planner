import numpy as np


def restrict_heading_range(heading):
    return np.mod(heading + np.pi, 2 * np.pi) - np.pi

class PositionController:
    """
    Simple position controller for the diffusion planners 

    ! Uses unnormalized robot trajectory 

    args:
        - map_width in m
        - map_height in m 
        - heading_thresh in rad before 0 control input applied 
        - arrival_thresh in m before 0 control input applied

    Output format: (N, 3) where 3 is (x, y, heading)
    """
    def __init__(self, map_width, map_height, obs_dt=0.5, max_lin_velo=0.13, max_ang_velo=2.7,
                 max_lin_accel=0.18, max_ang_accel=5.0,
                 Kp_pos=1.0, Kp_heading=2.0, arrival_thresh=0.01, heading_thresh=0.05):
        # self.robot_radius = robot_radius
        self.map_width = map_width
        self.map_height = map_height
        self.obs_dt = float(obs_dt)
        # NOTE: Kp_pos is a small term in the new controller below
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
        # slew state, see reset()
        self._prev_v = 0.0
        self._prev_w = 0.0

        # ! tuned, don't touch
        self.Ky = 8
        self.Kx = 1.5
        self.Ktheta = 3

    def reset(self):
        """Zero slew state. Call when starting a new plan / re-planning."""
        self._prev_v = 0.0
        self._prev_w = 0.0

    def convert_waypoints(self, robot_current_pose, robot_future_traj):
        """
        args:
            - robot_current_pose: (4, ) unnormalized [x, y, sin(theta), cos(theta)]
            - robot_future_traj: (Tp, 4) unnormalized [x, y, sin(theta), cos(theta)]
        
        returns:
            - path: (N, 3) [x, y, heading]
            - move_signs: (N-1, ) +1 forward and -1 for reverse
        """
        cur_xy = robot_current_pose[:2]
        cur_heading = np.arctan2(robot_current_pose[2], robot_current_pose[3])

        waypoints = [[cur_xy[0], cur_xy[1], cur_heading]]

        for t in range(robot_future_traj.shape[0]):
            x, y = robot_future_traj[t, 0], robot_future_traj[t, 1]
            heading = np.arctan2(robot_future_traj[t, 2], robot_future_traj[t, 3])

            # clamp to bounds 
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
                  default = 1/30 to match render_fps=30 in single_box_test.py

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

        # ref velos (which are constant within segment k). seg_dur is the
        # per-segment stretched duration -> |v_ref| <= max_lin_velo by construction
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

        # the floor keeps Ky / Ktheta feedback from going dead on tiny segments
        v_floor = 0.05
        v_gain = max(v_ref, v_floor) if v_ref >= 0 else min(v_ref, -v_floor)

        # control law
        v = v_ref * np.cos(e_theta) + self.Kx * e_x
        w = w_ref + v_gain * (self.Ky * e_y + self.Ktheta * np.sin(e_theta))
        
        # magnitude clip with kinematic brake so v can decelerate to 0 by path end under the accel limit
        v_brake = float(np.sqrt(2.0 * self.max_lin_accel * max(dist_to_end, 0.0)))
        v_cap = min(self.max_lin_velo, v_brake)
        # OLD: v = float(np.clip(v, -self.max_lin_velo, self.max_lin_velo))
        v = float(np.clip(v, -v_cap, v_cap))

        # magnitude clip
        w = float(np.clip(w, -self.max_ang_velo, self.max_ang_velo))

        # ! IMP: slew-rate clip. bounds |dv|, |dw| per tick so segment-to-segment
        dv_max = self.max_lin_accel * dt
        dw_max = self.max_ang_accel * dt
        v = float(np.clip(v, self._prev_v - dv_max, self._prev_v + dv_max))
        w = float(np.clip(w, self._prev_w - dw_max, self._prev_w + dw_max))
        self._prev_v = v
        self._prev_w = w

        return (v, w, dist_to_end)

    def compute_control_p_simple(self, robot_pose, target_waypoint, move_sign=1):
        """
        Simple proportional controller with dynamic forward/reverse picking.
        
        args:
            - robot_pose: (4, ) [x, y, sin(theta), cos(theta)]
            - target_waypoint: (3, ) [x, y, heading]

        returns:
            - fwd_velo, ang_velo, dist_to_target
        """
        robot_xy = robot_pose[:2]
        robot_heading = np.arctan2(robot_pose[2], robot_pose[3])
        target_xy = target_waypoint[:2]

        diff = target_xy - robot_xy
        dist = np.linalg.norm(diff, 2)

        if dist < self.arrival_thresh:
            return 0.0, 0.0, dist

        # dynamic forward/reverse picker
        # rotation from the current heading -> body should never rotates more than 90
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
