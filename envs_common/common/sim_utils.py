from typing import List
from typing import Tuple

import numpy as np
import pymunk

from scipy.spatial import ConvexHull


BLACK = (0, 0, 0, 255)
RED = (255, 0, 0, 255)
GREEN = (144, 238, 144, 255)
BOX = (204, 153, 102, 255)
AGENT = (100, 100, 100, 255)
BOUNDARY = (140, 155, 155, 255)

def get_color(name):
    return globals()[name.upper()]


def create_agent(space, vertices: List, 
                 start_pos: Tuple[float, float, float], body_type: int, label: str, 
                 color=None, wheel_vertices_list=None, front_bumper_vertices=None):
    x, y, heading = start_pos
    # setup for pymunk
    body = pymunk.Body(body_type=body_type)  # mass and moment ignored when kinematic body type
    body.position = (x, y)
    body.angle = heading  # rotation of the body in radians

    dummy_shape = pymunk.Poly(None, vertices)
    centre_of_g = dummy_shape.center_of_gravity
    vs = [(vx - centre_of_g[0], vy - centre_of_g[1]) for vx, vy in vertices]

    agent_shape = pymunk.Poly(body, vs)
    agent_shape.mass = 10.0
    agent_shape.elasticity = 0.01
    agent_shape.friction = 1.0
    agent_shape.label = label
    if color is not None:
        agent_shape.color = color

    # ** colored halves for rendering (front red, rear blue)
    # vertices in local coordinates
    vs_np = np.array(vs, dtype=np.float32)

    # split along the robot's forward axis (x) into "front" (x >= 0) and "rear" (x <= 0)
    # assumed: vertices are defined in the robot frame facing +x, seems to work
    if vs_np.shape[0] >= 3:
        # small helper to build a convex polygon half
        def make_half(mask, extra_points):
            half = np.concatenate([vs_np[mask], extra_points], axis=0)
            # ensure proper vertex ordering
            hull = ConvexHull(half)
            return [tuple(half[i]) for i in hull.vertices]

        width_y = float(vs_np[:, 1].max() - vs_np[:, 1].min())
        # bridge points on the midline x = 0 at extreme y's
        bridge = np.array([[0.0, width_y / 2.0],
                           [0.0, -width_y / 2.0]], dtype=np.float32)

        front_mask = vs_np[:, 0] >= 0.0
        rear_mask = vs_np[:, 0] <= 0.0

        if front_mask.any() and rear_mask.any():
            front_vs = make_half(front_mask, bridge)
            rear_vs = make_half(rear_mask, bridge)

            # sensor-only shapes so they don't affect physics, only the rendering
            front_shape = pymunk.Poly(body, front_vs, radius=0.001)
            front_shape.sensor = True
            front_shape.label = label + "_front"
            front_shape.color = (255, 0, 0, 255)  # red

            rear_shape = pymunk.Poly(body, rear_vs, radius=0.001)
            rear_shape.sensor = True
            rear_shape.label = label + "_rear"
            rear_shape.color = (0, 0, 255, 255)  # blue
        else:
            front_shape = None
            rear_shape = None
    else:
        front_shape = None
        rear_shape = None

    # *** didn't change: wheels and front bumper
    wheels = []
    front_bumper = None

    if wheel_vertices_list is not None:
        for wheel_vertices in wheel_vertices_list:
            wheel = pymunk.Poly(body, [tuple(item) for item in wheel_vertices], radius=0.001)
            wheel.mass = 1
            wheel.elasticity = 0.01
            wheel.label = 'wheel'
            if color is not None:
                wheel.color = (0, 0, 0, 255)
            wheels.append(wheel)

    if front_bumper_vertices is not None:
        front_bumper = pymunk.Poly(body, [tuple(item) for item in front_bumper_vertices], radius=0.001)
        front_bumper.mass = 1
        front_bumper.elasticity = 0.01
        front_bumper.label = 'front_bumper'
        if color is not None:
            front_bumper.color = (76, 59, 77, 255)

    shapes_to_add = [agent_shape] + wheels
    if front_bumper is not None:
        shapes_to_add.append(front_bumper)
    if front_shape is not None and rear_shape is not None:
        shapes_to_add.extend([front_shape, rear_shape])

    space.add(body, *shapes_to_add)

    return agent_shape

def generate_sim_agent(space, agent: dict, body_type: int=pymunk.Body.DYNAMIC, 
                       label: str='agent', wheel_vertices_list: List=None, front_bumper_vertices: List=None):
    return create_agent(space, agent['vertices'], agent['start_pos'], body_type, label, color=agent['color'],
                        wheel_vertices_list=wheel_vertices_list, front_bumper_vertices=front_bumper_vertices)

def create_static(space, boundary, color=None):
    body = pymunk.Body(body_type=pymunk.Body.STATIC)
    # body.position = (x, y)
    # dummy_shape = pymunk.Poly(None, vertices)
    # centre_of_g = dummy_shape.center_of_gravity
    # vs = [(x - centre_of_g[0], y - centre_of_g[1]) for x, y in vertices]

    vs = [(x, y) for x, y in boundary['vertices']]
    shape = pymunk.Poly(body, vs)#, radius=0.001)
    shape.elasticity = 0.01
    shape.friction = 1.0
    shape.label = boundary['type']
    if color is not None:
        shape.color = color
    space.add(body, shape)
    return shape

def generate_sim_bounds(space, bounds: List[dict]):
    shapes = [create_static(space, bound, color=bound['color'])
              for bound in bounds if bound['type'] != 'corner']
    shapes.extend(generate_sim_corners(space, [bound for bound in bounds if bound['type'] == 'corner']))
    return shapes

def create_corners(space, corner, color=None):
    shapes = []
    vs1 = [(0, 0),
           (0, -1),
           (0.5*np.sin(22.5*np.pi/180), -1 + 0.5*np.cos(22.5*np.pi/180)),
           ]
    vs2 = [(0, 0),
           (0.5*np.sin(22.5*np.pi/180), -1 + 0.5*np.cos(22.5*np.pi/180)),
           (1 - 0.5*np.cos(22.5*np.pi/180), -0.5*np.sin(22.5*np.pi/180)),
           ]
    vs3 = [(0, 0),
           (1, 0),
           (1 - 0.5*np.cos(22.5*np.pi/180), -0.5*np.sin(22.5*np.pi/180)),
           ]
    
    for vs in [vs1, vs2, vs3]:
        body = pymunk.Body(body_type=pymunk.Body.STATIC)
        body.position = corner['position']
        body.angle = corner['heading']

        shape = pymunk.Poly(body, vs, radius=0.001)
        shape.elasticity = 0.01
        shape.friction = 1.0
        shape.label = 'corner'
        if color is not None:
            shape.color = color
        space.add(body, shape)
        shapes.append(shape)
    return shapes

def generate_sim_corners(space, corners: List[dict]):
    corner_shapes = []
    for corner in corners:
        cs = create_corners(space, corner, color=corner['color'])
        for shape in cs:
            corner_shapes.append(shape)
    return corner_shapes

def create_polygon(space, vertices, x, y, density, heading=0, label='poly', idx=None, radius=0.001, color=None):
    body = pymunk.Body(body_type=pymunk.Body.DYNAMIC)
    body.position = (x, y)
    body.angle = heading
    dummy_shape = pymunk.Poly(None, vertices)
    centre_of_g = dummy_shape.center_of_gravity
    vs = [(x - centre_of_g[0], y - centre_of_g[1]) for x, y in vertices]

    shape = pymunk.Poly(body, vs, radius=0.001)
    shape.density = density
    shape.elasticity = 0.01
    shape.friction = 1.0
    shape.label = label
    shape.idx = idx
    if color is not None:
        shape.color = color
    space.add(body, shape)
    return shape


def generate_sim_obs(space, obstacles: List[dict], density, color=None):
    return [
        create_polygon(
            space, (obs['vertices'] - np.array(obs['centre'])).tolist(),
            *obs['centre'], density=density, color=color
        )
        for obs in obstacles
    ]

def generate_sim_boxes(space, boxes: List[dict], density):
    return [
        create_polygon(
            space, (box['vertices'] - np.array(box['position'])).tolist(),
            *box['position'], density=density, heading=box['heading'], label='box', idx=box['idx'], radius=0, color=box['color']
        )
        for box in boxes
    ]

def generate_sim_maze(space, maze_walls):
    for pos in maze_walls:
        body = pymunk.Body(body_type=pymunk.Body.STATIC)
        shape = pymunk.Segment(body, pos[0], pos[1], 0.5)
        shape.collision_type = 3
        shape.elasticity = 0.5
        shape.friction = 0.5
        space.add(body, shape)
