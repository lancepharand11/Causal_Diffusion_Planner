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
    def __init__(self, map_width, map_height, Kp_pos=1.3, Kp_heading=2.0, arrival_thresh=0.01, heading_thresh=0.05):
        # self.robot_radius = robot_radius
        self.map_width = map_width
        self.map_height = map_height
        self.Kp_pos = Kp_pos
        self.Kp_heading = Kp_heading
        self.arrival_thresh = arrival_thresh
        self.heading_thresh = heading_thresh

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

    def compute_control(self, robot_pose, target_waypoint, move_sign=1):
        """
        P control to track a single waypoint, hands forward and reverse movement

        args:
            - robot_pose: (4, ) unnormalized [x, y, sin(theta), cos(theta)]
            - target_waypoint: (3, ) [x, y, heading]
            - move_sign: +! forward and -1 reverse 
        
        returns:
            - fwd_velo
            - ang_velo
            - dist_to_target: scalar distance remaining 
        """
        robot_xy = robot_pose[:2]
        robot_heading = np.arctan2(robot_pose[2], robot_pose[3])

        target_xy = target_waypoint[:2]
        target_heading = target_waypoint[2]

        diff = target_xy - robot_xy
        dist = np.linalg.norm(diff, 2)

        diff_heading = restrict_heading_range(target_heading - robot_heading)

        if dist < self.arrival_thresh:
            # close enough -> just correct the heading if needed
            if abs(diff_heading) < self.heading_thresh:
                return 0.0, 0.0, dist
            else:
                return 0.0, self.Kp_heading * diff_heading, dist

        # steer toward the target position, not the target heading since it seems to veer off course
        angle_to_target = np.arctan2(diff[1], diff[0])
        if move_sign < 0:
            # reversing -> so robot's front should face *away* from target
            angle_to_target = restrict_heading_range(angle_to_target + np.pi)
        heading_err_pos = restrict_heading_range(angle_to_target - robot_heading)

        # gate forward speed by alignment -> no forward drive when pointing away (turn then drive)
        cos_gate = max(np.cos(heading_err_pos), 0.0)
        fwd_vel = move_sign * self.Kp_pos * dist * cos_gate
        ang_velo = self.Kp_heading * heading_err_pos

        return fwd_vel, ang_velo, dist
