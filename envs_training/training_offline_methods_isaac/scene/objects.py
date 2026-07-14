from __future__ import annotations

import random 

import numpy as np
from pxr import PhysxSchema, UsdGeom

from isaacsim.core.api.objects import DynamicCuboid
from isaacsim.core.api.materials import PhysicsMaterial
from isaacsim.core.utils.rotations import euler_angles_to_quat, quat_to_euler_angles
from isaacsim.core.utils.prims import delete_prim, is_prim_path_valid, define_prim
from isaacsim.core.api.world import World

ROOT = "/World"


def _create_box_material(stat_frict, dyn_frict, restitution=0.0):
    path = f"{ROOT}/PhysicsMaterials/box_mat"
    if is_prim_path_valid(path):
        return PhysicsMaterial(prim_path=path, name="box_mat")
    
    print("Not valid, creating custom box material")
    return PhysicsMaterial(
        prim_path=path, name="box_mat",
        static_friction=stat_frict, dynamic_friction=dyn_frict, restitution=restitution,
    )


class BoxHandle:
    """
    wraps a dynamic cuboid obj
    """
    def __init__(self, cuboid : DynamicCuboid, idx, half_size):
        self._cuboid = cuboid
        self.idx = idx 
        self._half = half_size 
        self.prim_path = cuboid.prim_path 

    def get_pose(self):
        pos, quat = self._cuboid.get_world_pose()
        yaw = float(quat_to_euler_angles(quat)[2])
        return float(pos[0]), float(pos[1]), yaw
    
    def freeze(self):
        self._cuboid.set_angular_velocity(np.zeros(3))
        self._cuboid.set_linear_velocity(np.zeros(3))

    def set_color(self, rgb):
        """Recolor the box (updates its visual material) -- for target highlighting."""
        mat = self._cuboid.get_applied_visual_material()
        if mat is not None:
            mat.set_color(np.asarray(rgb, dtype=float))

    def set_visible(self, visible):
        """Toggle render visibility only (physics unaffected). Used to hide the box for
        the single frame world.stop() renders on reset, so the sim's restore-to-spawn
        snapshot doesn't flash the old episode 'restarting'."""
        img = UsdGeom.Imageable(self._cuboid.prim)
        img.MakeVisible() if visible else img.MakeInvisible()

    def set_pose(self, x, y, yaw):
        quat = euler_angles_to_quat(np.array([0.0, 0.0, yaw]))
        self._cuboid.set_world_pose(position=np.array([x, y, self._half]), orientation=quat)


def spawn_boxes(stage, world, positions, cfg):
    """
    Creates a cube w/ random yaw
    """
    if not is_prim_path_valid(f"{ROOT}/Boxes"):
        define_prim(f"{ROOT}/Boxes", "Scope")
    
    b = cfg["box"]
    size = float(b["size"])
    mass = float(b["mass"])
    stat_frict = float(b["static_friction"])
    dyn_frict = float(b["dyn_friction"])
    ld = float(b["linear_damping"])
    ad = float(b["angular_damping"])
    color = np.array(b["color"], dtype=float)
    mat = _create_box_material(stat_frict, dyn_frict)
    
    handles = []
    for i, (x, y) in enumerate(positions):
        yaw = random.uniform(0.0, 2.0 * np.pi)
        path = f"{ROOT}/Boxes/box_{i}"
        cube = DynamicCuboid(
            prim_path=path, name=f"box_{i}",
            position=np.array([x, y, size / 2]),
            orientation=euler_angles_to_quat(np.array([0.0, 0.0, yaw])),
            scale=np.array([size, size, size]),
            color=color, mass=mass
        )
        cube.apply_physics_material(mat)
        
        # damping so boxes settle still when not pushed
        # ! keep this?? 
        rb = PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(path))
        rb.CreateLinearDampingAttr(ld)
        rb.CreateAngularDampingAttr(ad)
        
        world.scene.add(cube)
        handles.append(BoxHandle(cube, i, size / 2))
    return handles 


def clear_boxes(world : World, box_handles):
    for h in box_handles:
        world.scene.remove_object(f"box_{h.idx}")
