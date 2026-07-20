from __future__ import annotations

import argparse
import os
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import Twist

from tb3_pushing_msgs.msg import EpisodeEvent, SimState

from sensor_msgs.msg import Image, CameraInfo, Imu
from geometry_msgs.msg import Vector3
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSHistoryPolicy, QoSReliabilityPolicy
from rclpy.qos import qos_profile_sensor_data

import numpy as np


def parse_args():
    """--cfg path, --headless, --assignment {greedy,tsp}, --seed."""
    parser = argparse.ArgumentParser(description="IsaacSim 3D box-pushing teleop data-collection sim")
    parser.add_argument("--cfg", type=str,
        default=os.path.join(os.path.dirname(__file__), "config_isaac.yaml"),
        help="Path to the env config YAML (default: config_isaac.yaml next to this file)")
    parser.add_argument("--headless", action="store_true",
        help="Run Isaac Sim without the GUI viewport")
    parser.add_argument("--assignment", type=str, choices=["greedy", "tsp"], default="tsp",
        help="Box-to-goal assignment strategy")
    parser.add_argument("--seed", type=int, default=None,
        help="RNG seed for reproducible episodes (default: nondeterministic)")
    return parser.parse_args()


def make_simulation_app(args):
    from isaacsim import SimulationApp
    simulation_app = SimulationApp({"headless": args.headless})
    return simulation_app


class SimStatePublisher(Node):
    def __init__(self, cfg):
        super().__init__("isaac_sim_ros2_bridge")

        r = cfg["ros2"]

        self.state_pub = self.create_publisher(SimState, "/sim/state", 10)

        ep_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL  # late subs see the msg
        )
        info_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            reliability=QoSReliabilityPolicy.RELIABLE
        )
        self.event_pub = self.create_publisher(EpisodeEvent, "/sim/episode", ep_qos)

        self.rgb_pub = self.create_publisher(Image, r["rgb_topic"], qos_profile_sensor_data)
        self.depth_pub = self.create_publisher(Image, r["depth_topic"], qos_profile_sensor_data)
        self.camera_info_pub = self.create_publisher(CameraInfo, r["camera_info_topic"], info_qos)
        self.imu_pub = self.create_publisher(Imu, r["imu_topic"], qos_profile_sensor_data)
        self.odom_pub = self.create_publisher(Odometry, r["odom_topic"], 10)
        
        self._frames = r["frames"]
        self._cam_cfg = cfg["camera"]

        self._pending_cmd = None
        self.cmd_sub = self.create_subscription(String, r["user_cmd_topic"], self.callback_user_cmd, 10)

        # /cmd_vel from teleop -> latest Twist
        self._twist = Twist()
        self.vel_sub = self.create_subscription(Twist, r["cmd_vel_topic"], self.callback_cmd_vel, 10)

    def publish_state(self, sim_state : dict):
        state = SimState()
        state.header.stamp = self.get_clock().now().to_msg()
        state.episode_idx = sim_state["episode_idx"]
        state.step = sim_state["step"]
        state.skill_label = sim_state["skill_label"]
        state.target_box_idx = sim_state["target_box_idx"]
        state.current_goal_idx = sim_state["current_goal_idx"]
        state.goal_box_position = sim_state["goal_box_position"]
        state.goal_robot_position = sim_state["goal_robot_position"]
        state.next_push_goal = sim_state["next_push_goal"]
        state.in_contact_with = sim_state["in_contact_with"]
        state.box_placed = sim_state["box_placed"]
        state.all_poses_flat = sim_state["all_poses_flat"]
        state.n_boxes = sim_state["n_boxes"]
        state.episode_discard = sim_state["episode_discard"]
        state.all_placed = sim_state["all_placed"]
        self.state_pub.publish(state)
    
    def publish_episode(self, event_type, episode_idx, metadata_json=""):
        msg = EpisodeEvent()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.event_type = event_type
        msg.episode_idx = episode_idx
        msg.metadata_json = metadata_json
        self.event_pub.publish(msg)

    def publish_sensors(self, env):
        """
        Publish RGB-D + IMU + odom
        """
        # ! REM: need to set simulation app first before doing isaac sim imports 
        from isaacsim.core.utils.rotations import euler_angles_to_quat
        stamp = self.get_clock().now().to_msg()
        
        rgb_img = env.robot.camera.get_rgb()
        if rgb_img is not None: 
            rgb_img = rgb_img[..., :3]
            rgb_msg = Image()
            rgb_msg.header.stamp = stamp
            rgb_msg.header.frame_id = "camera_color_optical_frame"  # TODO: check this matches hardware
            rgb_msg.height = env.cfg["camera"]["height"]
            rgb_msg.width = env.cfg["camera"]["width"]
            rgb_msg.step = env.cfg["camera"]["width"] * 3  # step = bytes per row
            rgb_msg.data = rgb_img.astype(np.uint8).tobytes()
            rgb_msg.encoding = "rgb8"
            self.rgb_pub.publish(rgb_msg)
        else:
            print("[WARNING] No rgb image is published")
        
        depth = env.robot.camera.get_depth()
        if depth is not None:
            depth_msg = Image()
            depth_msg.header.stamp = stamp
            depth_msg.header.frame_id = "camera_depth_optical_frame"  # TODO: check this matches hardware
            depth_msg.height = env.cfg["camera"]["height"]
            depth_msg.width = env.cfg["camera"]["width"]
            d = np.nan_to_num(depth * 1000, nan=0, posinf=0, neginf=0)
            dmin, dmax = env.cfg["camera"]["depth_min"] * 1000, env.cfg["camera"]["depth_max"] * 1000
            d[(d < dmin) | (d > dmax)] = 0  # clip the depth vals
            depth_msg.data = d.astype(np.uint16).tobytes()  # in mm 
            depth_msg.step = env.cfg["camera"]["width"] * 2  # step = bytes per row
            depth_msg.encoding = "16UC1"
            self.depth_pub.publish(depth_msg)
        else:
            print("[WARNING] No depth is published")

        # camera_info: intrinsics straight from the sim camera
        info_msg = CameraInfo()
        info_msg.header.stamp = stamp
        info_msg.header.frame_id = "camera_color_optical_frame"   # matches the rgb frame
        info_msg.height = env.cfg["camera"]["height"]
        info_msg.width = env.cfg["camera"]["width"]
        K = np.asarray(env.robot.camera.get_intrinsics_matrix()).reshape(3, 3)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        info_msg.distortion_model = "plumb_bob"
        info_msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]  # sim has no lens distortion
        info_msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info_msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info_msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.camera_info_pub.publish(info_msg)

        imu_msg = Imu()
        imu_msg.header.stamp = stamp
        imu_msg.header.frame_id = "imu_frame"
        imu_dict = env.robot.imu.get_current_frame()
        ang_vel, lin_accel = imu_dict["ang_vel"], imu_dict["lin_acc"]
        imu_msg.angular_velocity = Vector3(x=float(ang_vel[0]), y=float(ang_vel[1]), z=float(ang_vel[2]))
        imu_msg.linear_acceleration = Vector3(x=float(lin_accel[0]), y=float(lin_accel[1]), z=float(lin_accel[2]))
        self.imu_pub.publish(imu_msg)
        
        odom_msg = Odometry()
        odom_msg.header.stamp = stamp
        odom_msg.header.frame_id = "odom"  # static frame
        odom_msg.child_frame_id = "base_link"  # TODO: check this
        x, y, yaw = env.robot.get_pose()
        
        # in frame_id
        odom_msg.pose.pose.position.x = x
        odom_msg.pose.pose.position.y = y
        orient = euler_angles_to_quat(np.array([0.0, 0.0, yaw]))
        odom_msg.pose.pose.orientation.w = orient[0]
        odom_msg.pose.pose.orientation.x = orient[1]
        odom_msg.pose.pose.orientation.y = orient[2]
        odom_msg.pose.pose.orientation.z = orient[3]
        
        # in child frame, which isn't fixed
        l_ang_velo, r_ang_velo = env.robot.get_wheel_velocities()
        r = env.cfg["robot"]["wheel_radius"]
        L = env.cfg["robot"]["wheel_base"]
        odom_msg.twist.twist.angular.z = (r * (r_ang_velo - l_ang_velo)) / L
        odom_msg.twist.twist.linear.x = (r * (r_ang_velo + l_ang_velo)) / 2
        self.odom_pub.publish(odom_msg)

    def poll_user_cmd(self):
        cmd, self._pending_cmd = self._pending_cmd, None 
        return cmd

    def callback_user_cmd(self, msg):
        self._pending_cmd = msg.data

    def callback_cmd_vel(self, msg):
        self._twist = msg

    def latest_cmd(self):
        """(linear_x, angular_z) from the most recent /cmd_vel Twist."""
        return self._twist.linear.x, self._twist.angular.z


def main():
    import json 
    import yaml 
    
    args = parse_args()
    app = make_simulation_app(args)
    
    from isaacsim.core.api import World 
    from isaacsim.core.utils.extensions import enable_extension
    # from isaacsim.core.simulation_manager import SimulationManager
    
    enable_extension("isaacsim.ros2.bridge")
    
    from isaacsim.robot.wheeled_robots.controllers.differential_controller import DifferentialController
    from isaac_env import BoxPushIsaacEnv
    
    with open(args.cfg, "r") as f:
        cfg = yaml.safe_load(f)
    
    sim_cfg = cfg["sim"]
    world = World(sim_cfg["physics_dt"], 
                  sim_cfg["render_dt"],
                  stage_units_in_meters=1.0)
    
    env = BoxPushIsaacEnv(world, cfg, args.assignment)
    
    # NOTE: all geom is add here
    meta = env.reset(args.seed)
    world.reset()
    
    env.robot.initialize_sensors()

    # start the viewport looking straight down at the arena
    from isaacsim.core.utils.viewports import set_camera_view
    set_camera_view(eye=[0.0, -0.01, 3.5], target=[0.0, 0.0, 0.0])

    # robot body (v, w) -> wheel joint velocities
    diff = DifferentialController(
        name="diff_ctrl",
        wheel_radius=cfg["robot"]["wheel_radius"],
        wheel_base=cfg["robot"]["wheel_base"],
        max_linear_speed=cfg["robot"]["max_lin_velo"],
        max_angular_speed=cfg["robot"]["max_ang_velo"],
    )

    rclpy.init()

    pub = SimStatePublisher(cfg)
    pub.publish_episode(EpisodeEvent.START, env.episode_idx, json.dumps(meta))

    obs_every = max(1, round(sim_cfg["obs_dt"] / sim_cfg["render_dt"]))
    steps = 0

    # custom sampling rate to reduce bag size
    sensor_period = 1.0 / float(sim_cfg.get("sensor_publish_hz", 10))
    last_sensor_pub = 0.0

    tele_lin = float(cfg["teleop"]["linear_speed"])
    tele_ang = float(cfg["teleop"]["angular_speed"])

    while app.is_running():
        rclpy.spin_once(pub, timeout_sec=0.0)

        v, w = pub.latest_cmd()
        
        # clamp incoming /cmd_vel
        v = max(-tele_lin, min(tele_lin, v))
        w = max(-tele_ang, min(tele_ang, w))
        env.robot.robot.apply_wheel_actions(diff.forward([v, w]))

        world.step(render=True)

        term, info = env.tick()

        now_s = time.monotonic()
        if now_s - last_sensor_pub >= sensor_period:
            pub.publish_sensors(env)
            last_sensor_pub = now_s
    
        steps += 1
        if steps % obs_every == 0:
            pub.publish_state(env.build_sim_state())

        cmd = pub.poll_user_cmd()
        if cmd == "quit":
            # user is done -> discard the in-progress episode, then stop
            pub.publish_episode(EpisodeEvent.DISCARD, env.episode_idx)
            time.sleep(0.3)
            break

        if term or cmd == "discard" or info["episode_discard"]:
            discard = info["episode_discard"] or cmd == "discard"
            pub.publish_episode(
                EpisodeEvent.DISCARD if discard else EpisodeEvent.SAVE,
                env.episode_idx
            )

            # Hide the robot + current boxes so the frame world.stop() render doesn't flash the OLD episode
            # "restarting" before the new layout appears
            env.robot.set_visible(False)
            for h in env.box_handles:
                h.set_visible(False)

            world.stop()
            meta = env.reset()
            world.reset()
            env.robot.set_visible(True)

            steps = 0
            pub.publish_episode(EpisodeEvent.START, env.episode_idx, json.dumps(meta))
    
    pub.destroy_node()
    rclpy.shutdown()
    app.close()
 

if __name__ == "__main__":
    main()
