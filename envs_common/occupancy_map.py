import pymunk
import numpy as np
import cv2


class OccupancyMaps:
    """
    Contains the global static and movable occupancy maps for the generalist envs 
    """
    def __init__(self, env_width : float, env_height : float, resolution : float, 
                 world_origin_x : float = 0.0, world_origin_y : float = 0.0):
        self.resolution = resolution  # res: pixels per meter
        self.height_px = int(env_height * resolution)
        self.width_px = int(env_width * resolution)
        self.world_origin_x = world_origin_x  # min world x (maps to pixel col 0)
        self.world_origin_y = world_origin_y  # min world y (maps to pixel row height-1)

        self.static_map = np.full((self.height_px, self.width_px), None, dtype=object)
        self.movable_map = np.full((self.height_px, self.width_px), None, dtype=object)


    def _rasterize_shape(self, map_arr : np.ndarray, shape : pymunk.Shape, object_id):
        mask = np.zeros((self.height_px, self.width_px), dtype=np.int8)

        if isinstance(shape, pymunk.Poly):
            vertices_world = [shape.body.local_to_world(v) for v in shape.get_vertices()]
            pts = np.array(list(self.world_to_pixel(v.x, v.y) for v in vertices_world), dtype=np.int32)
            cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], 1)  # NOTE: treat 1 as "color" to create mask
            map_arr[mask == 1] = object_id
        elif isinstance(shape, pymunk.Circle):
            center = shape.body.local_to_world(shape.offset)
            cx_pix, cy_pix = self.world_to_pixel(center.x, center.y)
            r_pix = int(shape.radius * self.resolution)
            cv2.circle(mask, (cx_pix, cy_pix), r_pix, 1, thickness=-1)  # -1 means fill shape here
            map_arr[mask == 1] = object_id
        elif isinstance(shape, pymunk.Segment):
            a = shape.body.local_to_world(shape.a)  # start point
            b = shape.body.local_to_world(shape.b)  # end point
            ax_pix, ay_pix = self.world_to_pixel(a.x, a.y)
            bx_pix, by_pix = self.world_to_pixel(b.x, b.y)
            thickness_pix = max(1, int(shape.radius * 2 * self.resolution))
            cv2.line(mask, (ax_pix, ay_pix), (bx_pix, by_pix), 1, thickness_pix)
            map_arr[mask == 1] = object_id  
        else:
            raise TypeError("Rasterize not implemented for this shape")


    def _rasterize_body(self, map_arr : np.ndarray, body : pymunk.Body, object_id):
        """
        Rasterizes all shapes on a body as a single convex hull polygon.
        This avoids tiny sub-shapes (wheels, bumpers) rasterizing as separate blobs.
        Falls back to per-shape rasterization for bodies with only one shape.
        """
        poly_shapes = [s for s in body.shapes if isinstance(s, pymunk.Poly)]
        other_shapes = [s for s in body.shapes if not isinstance(s, pymunk.Poly)]

        if len(poly_shapes) > 1:
            # collect all vertices from all poly shapes into one convex hull
            all_pts = []
            for shape in poly_shapes:
                for v in shape.get_vertices():
                    wx, wy = shape.body.local_to_world(v)
                    all_pts.append(self.world_to_pixel(wx, wy))
            pts = np.array(all_pts, dtype=np.int32).reshape(-1, 1, 2)
            hull = cv2.convexHull(pts)
            mask = np.zeros((self.height_px, self.width_px), dtype=np.int8)
            cv2.fillPoly(mask, [hull], 1)
            map_arr[mask == 1] = object_id
        else:
            for shape in poly_shapes:
                self._rasterize_shape(map_arr, shape, object_id)

        for shape in other_shapes:
            self._rasterize_shape(map_arr, shape, object_id)


    def world_to_pixel(self, x : float, y : float) -> tuple[int, int]:
        """
        converts (x, y) in meters to (col, row) in pixel array
        """
        col = int(round((x - self.world_origin_x) * self.resolution))
        row = self.height_px - 1 - int(round((y - self.world_origin_y) * self.resolution))  # flip y since pymunk has y as up
        return (col, row)


    def build_static_map(self, static_objects : dict):
        """
        Builds the static obstacles occupancy map
        NOTE: only need to call it once
        """
        self.static_map.fill(None)  # done as a reset for the map
        for obj_id, obj_data in static_objects.items():
            for shape in obj_data["body"].shapes:
                self._rasterize_shape(self.static_map, shape, obj_id)


    def update_movable_map(self, movable_objects : dict, robot : pymunk.Body):
        """
        Builds the movable obstacles occupancy map
        ! IMP: must call it after every step
        """
        self.movable_map.fill(None)  # done as a reset for the map
        self._rasterize_body(self.movable_map, robot, "robot")

        for obj_id, obj_data in movable_objects.items():
            self._rasterize_body(self.movable_map, obj_data["body"], obj_id)
