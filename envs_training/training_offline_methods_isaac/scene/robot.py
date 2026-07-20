from __future__ import annotations

import os

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Gf, Sdf

from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.prims import is_prim_path_valid, delete_prim
from isaacsim.core.utils.rotations import euler_angles_to_quat, quat_to_euler_angles
from isaacsim.robot.wheeled_robots.robots import WheeledRobot
from isaacsim.sensors.camera import Camera
from isaacsim.sensors.physics import IMUSensor
from isaacsim.storage.native import get_assets_root_path


ROOT = "/World"


class BurgerRobot:
    def __init__(self, stage, world, cfg):
        self.stage = stage
        self.world = world 
        self.cfg = cfg 
        
        r_cfg = cfg["robot"]
        self.usd_path = get_assets_root_path() + "/Isaac/Robots/Turtlebot/Turtlebot3/turtlebot3_burger.usd"
        self.wheel_radius = float(r_cfg["wheel_radius"])
        self.wheel_base = float(r_cfg["wheel_base"])
        self._wheel_dof_names = r_cfg.get("wheel_dof_names", ["wheel_left_joint", "wheel_right_joint"])
        
        self.prim_path = f"{ROOT}/Burger"
        base_link_name = cfg["ros2"]["frames"].get("base_link", "base_link")
        self.base_link_path = f"{self.prim_path}/{base_link_name}"
        
        self.robot = None
        self.camera = None 
        self.imu = None 
        self.camera_prim_path = None 
        self.imu_prim_path = None 

    def load(self, start_pose):
        x, y, yaw = start_pose
        
        # just to prevent loading the prim twice
        if is_prim_path_valid(self.prim_path):
            delete_prim(self.prim_path)
        
        add_reference_to_stage(usd_path=self.usd_path, prim_path=self.prim_path)
        self._remove_lidar()  # hide the lidar since not using it
        self.robot = WheeledRobot(
            prim_path=self.prim_path, name="burger",
            wheel_dof_names=self._wheel_dof_names, create_robot=False,
            position=np.array([x, y, 0.0]),
            orientation=euler_angles_to_quat(np.array([0.0, 0.0, yaw]))
        )
        self.world.scene.add(self.robot)
        self._recolor_body([0.2, 0.2, 0.2])   # darker gray (asset materials render white here)
        self.attach_bumper()
        self.attach_camera()
        self.attach_imu()
        return self

    def attach_bumper(self):
        """
        thin bar pusher in the front of the robot
        """
        r_cfg = self.cfg["robot"]
        bw = float(r_cfg["bumper_width"])
        bd = float(r_cfg["bumper_depth"])
        bx = float(r_cfg["bumper_x_offset"])
        bz = float(r_cfg["bumper_height"])
        bh = 0.04  # vertical extent of the bar

        # A collision-only child only moves with the robot if its parent is the chassis
      
        chassis = r_cfg.get("chassis_body_prim")   # blank -> the /World/Burger root
        if not chassis:
            chassis_path = self.prim_path
        elif chassis.startswith("/"):
            chassis_path = chassis
        else:
            chassis_path = f"{self.prim_path}/{chassis}"
        print(f"[BurgerRobot] bumper parent: {chassis_path}  (valid={is_prim_path_valid(chassis_path)})")
        path = f"{chassis_path}/pusher_bumper"
        cube = UsdGeom.Cube.Define(self.stage, path)
        cube.GetSizeAttr().Set(1.0)
        xf = UsdGeom.Xformable(cube.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(bx, 0.0, bz))
        xf.AddScaleOp().Set(Gf.Vec3f(bd, bw, bh))
        cube.GetDisplayColorAttr().Set([Gf.Vec3f(0.40, 0.40, 0.45)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())   # merges into the chassis rigid body

        # The bar sits forward of the body with a gap, so it reads as detached. Add two
        # struts that bridge body -> bar (same parent -> same rigid body). Each spans x
        # from ~the body (x=0) out to the bar (x=bx); tune strut_y/strut_t to taste.
        strut_t = 0.02
        # keep struts well inside the wheels (which sit at ~wheel_base/2 = ±0.08 from center)
        strut_y = float(r_cfg["wheel_base"]) * 0.3
        for i, sy in enumerate((strut_y, -strut_y)):
            sc = UsdGeom.Cube.Define(self.stage, f"{chassis_path}/bumper_strut_{i}")
            sc.GetSizeAttr().Set(1.0)
            sxf = UsdGeom.Xformable(sc.GetPrim())
            sxf.ClearXformOpOrder()
            sxf.AddTranslateOp().Set(Gf.Vec3d(bx / 2, sy, bz))
            sxf.AddScaleOp().Set(Gf.Vec3f(bx, strut_t, strut_t))
            sc.GetDisplayColorAttr().Set([Gf.Vec3f(0.40, 0.40, 0.45)])
            UsdPhysics.CollisionAPI.Apply(sc.GetPrim())
        return path


    def attach_camera(self):
        c_cfg = self.cfg["camera"]
        w, h = int(c_cfg["width"]), int(c_cfg["height"])
        mx, my, mz = [float(v) for v in c_cfg["mount_xyz"]]
        p = np.deg2rad(abs(float(c_cfg["mount_pitch_deg"])))  # NOTE: assume downward tilt
        pixel_size = float(c_cfg["pixel_size"])  # micron

        path = f"{self.base_link_path}/realsense_camera"   # under base_link (moving body) so it follows the robot
        self.camera = Camera(prim_path=path, name="realsense", resolution=(w, h))
        self.camera_prim_path = path
        
        # USD camera coords: (-Z forward, +Y up, +X right) 
        # ! check this, could be wrong
        R = np.array([
            [0.0, np.sin(p), -np.cos(p)],
            [-1.0, 0.0, 0.0], 
            [0.0, np.cos(p), np.sin(p)]
        ])
        R = R.T
        m3 = Gf.Matrix3d(*R.flatten().tolist())
        m4 = Gf.Matrix4d()
        m4.SetIdentity()
        m4.SetRotateOnly(m3)
        m4.SetTranslateOnly(Gf.Vec3d(mx, my, mz))
        xf = UsdGeom.Xformable(self.camera.prim)
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(m4)
        
        # intrinsics 
        # ! check this
        # hfov = np.deg2rad(float(c_cfg["hfov_deg"]))
        focal_length = float(c_cfg["focal_length"]) / 1000  # m
        hor_ap = w * pixel_size * 1e-6
        vert_ap = h * pixel_size * 1e-6
        self.camera.set_focal_length(focal_length)
        # self.camera.set_focus_distance()
        # self.camera.set_lens_aperture()
        self.camera.set_horizontal_aperture(hor_ap)
        self.camera.set_vertical_aperture(vert_ap)
        
        self.camera.set_clipping_range(0.01, c_cfg["depth_max"])

        self._attach_camera_model(mx, my, mz)  # visible D435 model co-located with the sensor
        return path
            
    def attach_imu(self):
        path = f"{self.base_link_path}/imu_sensor"
        self.imu = IMUSensor(
            prim_path=path, name="imu",
            translation=np.array([0.0, 0.0, 0.05]),
            orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        )
        self.imu_prim_path = path
        return path
    
    def _recolor_body(self, rgb):
        """Bind a flat material over the Burger's asset materials (which render
        white here). strongerThanDescendants so it wins over the USD's mesh mats."""
        mat_path = f"{self.prim_path}/body_mat"
        material = UsdShade.Material.Define(self.stage, mat_path)
        shader = UsdShade.Shader.Define(self.stage, f"{mat_path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI(self.stage.GetPrimAtPath(self.prim_path)).Bind(
            material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
        )

    def initialize_sensors(self):
        if self.camera is not None:
            self.camera.initialize()
            self.camera.add_distance_to_image_plane_to_frame()  # NOTE: depth not included in the init 

        if self.imu is not None:
            self.imu.initialize()

    def set_pose(self, x, y, yaw):
        self.robot.set_world_pose(
            position=np.array([x, y, 0.0]),
            orientation=euler_angles_to_quat(np.array([0.0, 0.0, yaw])),
        )

    def set_visible(self, visible):
        """
        Toggle render visibility of the whole articulation 
        """
        img = UsdGeom.Imageable(self.stage.GetPrimAtPath(self.prim_path))
        img.MakeVisible() if visible else img.MakeInvisible()

    def _remove_lidar(self):
        """
        Hide the turtlebot3 LDS-01 lidar so the RealSense model can take its spot
        
        can't remove it since it's part of base_link 
        """
        name = self.cfg["camera"].get("lidar_prim", "base_scan")
        p = f"{self.prim_path}/{name}"
        prim = self.stage.GetPrimAtPath(p)
        if prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible()
            print(f"[BurgerRobot] lidar '{p}' hidden (made invisible)")
        else:
            print(f"[BurgerRobot] lidar prim '{p}' not found")

    def _attach_camera_model(self, mx, my, mz):
        """Reference a visible Intel RealSense D455 usd under base_link (so it moves with the
        robot), co-located with the Camera sensor. The Camera prim does the actual capture;
        this is only the appearance that replaces the removed lidar."""
        mu = self.cfg["camera"].get("model_usd")
        if not mu:
            return
        
        model_usd = mu if (os.path.exists(mu) or "://" in mu) else get_assets_root_path() + mu
        model_path = f"{self.base_link_path}/realsense_d455"   # under base_link (moving body)
        if is_prim_path_valid(model_path):
            delete_prim(model_path)
        add_reference_to_stage(usd_path=model_usd, prim_path=model_path)
        prim = self.stage.GetPrimAtPath(model_path)
        if not (prim.IsValid() and prim.GetChildren()):   # dangling ref -> empty, nothing renders
            print(f"[BurgerRobot] D455 model did NOT resolve from '{model_usd}' — check camera.model_usd")
            return
        
        # keep the model PURELY VISUAL: it sits inside the articulation (under base_link), so
        # any rigid body / collider it ships would corrupt the burger articulation. Disable.
        for cp in Usd.PrimRange(prim):
            if cp.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(cp).CreateRigidBodyEnabledAttr(False)
            if cp.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(cp).CreateCollisionEnabledAttr(False)
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(mx, my, mz))
        print(f"[BurgerRobot] D455 model at {model_path} from '{model_usd}'")

    def get_pose(self):
        pos, quat = self.robot.get_world_pose()
        return float(pos[0]), float(pos[1]), float(quat_to_euler_angles(quat)[2])

    def get_wheel_velocities(self):
        """
        returns (left, right) angular velos 
        """
        vels = self.robot.get_joint_velocities()
        idx = [self.robot.get_dof_index(n) for n in self._wheel_dof_names]
        return float(vels[idx[0]]), float(vels[idx[1]])

    def in_contact_with(self, box_handle, contact_dist=None):
        bx, by, _ = box_handle.get_pose()
        rx, ry, ryaw = self.get_pose()
        bf = float(self.cfg["robot"]["bumper_x_offset"])
        fx = rx + np.cos(ryaw) * bf
        fy = ry + np.sin(ryaw) * bf
        thr = contact_dist if contact_dist is not None \
            else (0.5 * float(self.cfg["box"]["size"]) + 0.04)
        return float(np.hypot(bx - fx, by - fy)) < thr
