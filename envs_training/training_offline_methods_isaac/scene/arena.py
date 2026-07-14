from __future__ import annotations

import numpy as np 
from pxr import UsdShade, Gf, Sdf

from isaacsim.core.api.objects import GroundPlane, FixedCuboid, VisualCuboid
from isaacsim.core.api.materials import PhysicsMaterial
from isaacsim.core.utils.rotations import euler_angles_to_quat, quat_to_euler_angles
from isaacsim.core.utils.prims import delete_prim, is_prim_path_valid, define_prim
from isaacsim.core.api.world import World

import random

ROOT = "/World"

def _create_scope(path : str):
    if not is_prim_path_valid(path):
        define_prim(path, "Scope")


def _create_physics_material(path : str, name : str, stat_frict : float, dyn_frict : float, restitution=0.0):
    if is_prim_path_valid(path):
        return PhysicsMaterial(path, name)
    
    print("path not valid, creating new material object")
    return PhysicsMaterial(
        prim_path=path, name=name,
        static_friction=stat_frict, dynamic_friction=dyn_frict, restitution=restitution
    )


def _apply_unlit_material(stage, prim_path, rgb, opacity):
    """
    Bind a surface with emissive=diffuse=rgb so the decal reads in
    RGB regardless of scene lighting
    ! if issues, check this 
    """
    mat_path = prim_path + "/unlit_mat"
    material = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, mat_path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    c = Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2]))
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(c)
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(c)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(prim_path)).Bind(material)


def build_ground(stage, world, cfg):
    frict = float(cfg["arena"]["floor_friction"])
    mat = _create_physics_material(f"{ROOT}/PhysicsMaterials/floor_mat", "floor_mat", stat_frict=frict, dyn_frict=frict)
    ground = GroundPlane(prim_path=f"{ROOT}/groundPlane", name="ground",
                         z_position=0.0, physics_material=mat, color=np.array([0.96, 0.96, 0.96]))
    world.scene.add(ground)
    return ground.prim_path


def build_walls(stage, world, cfg):
    w = float(cfg["arena"]["width"])
    h = float(cfg["arena"]["height"])
    wt = float(cfg["arena"]["wall_thickness"])
    wh = float(cfg["arena"]["wall_height"])
    color = np.array([0.03, 0.03, 0.03])   # near-black (pure 0 can render flat)
    
    specs = [
        ("wall_bottom", (0.0, -(h / 2 + wt / 2)), (w + 2 * wt, wt, wh)), 
        ("wall_top", (0.0, (h / 2 + wt / 2)), (w + 2 * wt, wt, wh)), 
        ("wall_left", (-(w / 2 + wt / 2), 0.0), (wt, h, wh)), 
        ("wall_right", ((w / 2 + wt / 2), 0.0), (wt, h, wh)), 
    ]
    
    paths = []
    for name, (cx, cy), (sx, sy, sz) in specs:
        cube = FixedCuboid(
            prim_path=f"{ROOT}/Arena/{name}", name=name,
            position=np.array([cx, cy, wh / 2]),
            scale=np.array([sx, sy, sz]), color=color
        )
        world.scene.add(cube)
        paths.append(cube.prim_path)
    
    return paths


def build_static_obstacle(stage, world, cfg):
    """
    w/ some prob as seen in cfg, generate a static box
    """
    obs = cfg["static_obstacle"]
    if random.random() > obs["probability"]:
        return None, None
    
    obs_w, obs_d, obs_h = [float(v) for v in obs["dims"]]
    w = float(cfg["arena"]["width"])
    h = float(cfg["arena"]["height"])
    margin = float(cfg["robot"]["bumper_width"])  # keep obs a clearance dist from walls
    cx_lim = w / 2 - obs_w / 2 - margin
    cy_lim = h / 2 - obs_d / 2 - margin
    
    if cx_lim <= 0 or cy_lim <= 0:
        raise ValueError("Issue with obstacle size or workspace size")
    
    cx = random.triangular(-cx_lim, cx_lim, 0.0)
    cy = random.triangular(-cy_lim, cy_lim, 0.0)
    
    _create_scope(f"{ROOT}/Arena")
    
    cube = FixedCuboid(
        prim_path=f"{ROOT}/Arena/static_obstacle", name="static_obstacle",
        position=np.array([cx, cy, obs_h / 2]),
        scale=np.array([obs_w, obs_d, obs_h]),
        color=np.array([0.30, 0.30, 0.30]) 
    )
    world.scene.add(cube)
    bounds = (cx - obs_w / 2, cy - obs_d / 2, cx + obs_w / 2, cy + obs_d / 2)
    return cube.prim_path, bounds


def build_goal_decals(stage, goal_slots, cfg):
    """
    visual goal slot (no collider, no physics)
    """
    _create_scope(f"{ROOT}/Goals")
    box_size = float(cfg["box"]["size"])
    tol = float(cfg["goal"]["tolerance"])
    side = box_size + 2 * tol
    rgb = np.array(cfg["goal"]["decal_color"], dtype=float)
    alpha = float(cfg["goal"]["decal_alpha"])
    thick = 0.002

    paths = []
    for i, g in enumerate(goal_slots):
        gx, gy = g["position"]
        path = f"{ROOT}/Goals/goal_{i}"
        VisualCuboid(
            prim_path=path, name=f"goal_{i}",
            position=np.array([gx, gy, thick / 2]),
            scale=np.array([side, side, thick]), color=rgb,
        )
        _apply_unlit_material(stage, path, rgb, alpha)
        paths.append(path)
    return paths


def set_goal_color(stage, goal_path, rgb, alpha):
    """Recolor a goal decal"""
    if is_prim_path_valid(goal_path):
        _apply_unlit_material(stage, goal_path, np.asarray(rgb, float), alpha)


def clear_goal_decals(stage, decal_paths):
    for p in decal_paths:
        if is_prim_path_valid(p):
            delete_prim(p)


def clear_static_obstacle(world : World):
    if world.scene.object_exists("static_obstacle"):
        world.scene.remove_object("static_obstacle")
