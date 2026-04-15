import numpy as np
import cv2
# from PIL import Image


class Labeler:
    """
    This is the RGB image auto labeler. Creates an annotated img for the VLM. Draws object IDs and robot heading

    args: 
        - arrow_length : length of the robot heading arrow that is drawn on the img
        - border_px : padding to add to each side of the img and this is where the labels go 
    """
    def __init__(self, resolution : int, env_width : float, env_height : float, arrow_length : int, border_px : int = 200):
        self.resolution = resolution
        self.env_width = env_width
        self.env_height = env_height
        self.arrow_length = arrow_length
        self.border_px = border_px

        self.width_px = int(env_width * resolution)
        self.height_px = int(env_height * resolution)


    def label_image(self, image : np.ndarray, state : dict, attribute_dict : dict) -> np.ndarray:
        """
        Creates label outside of the original image and draws an arrow to the object
        NOTE: arrow and labeling scheme should be non-overlapping w.r.t other arrows and labels 
        """
        # NOTE: assumed HxWx3
        image_exp = np.pad(image, ((self.border_px, self.border_px), (self.border_px, self.border_px), (0, 0)), 
                           mode='constant', constant_values=255)
        self._draw_robot_heading(image_exp, state["robot"], self.arrow_length, self.border_px)
        self._draw_object_labels(image_exp, state, self.border_px)
        return image_exp


    def _draw_object_labels(self, image : np.ndarray, state : dict, offset : int):
        buckets = {"left": [], "right": [], "top": [], "bottom": []}

        for obj_id, obj_data in state.items():
            # if obj_id == "robot":
            #     continue 

            col_px, row_px = self.world_to_pixel(*obj_data["position"])
            dist = {"left": col_px, "top": row_px, "right": self.width_px - col_px, "bottom": self.height_px - row_px}
            side = min(dist, key=dist.get)
            # NOTE: (loc, loc) tuple is end point of the label in the padded img
            buckets[side].append((obj_id, col_px + self.border_px, row_px + self.border_px))

        H_exp, W_exp = image.shape[:2]

        for side, bucket in buckets.items():
            n = len(bucket)
            if n == 0:
                continue
            
            # TODO: I don't think this works, need to fix
            # Sort by position along the border axis to avoid line crossings
            if side in ("left", "right"):
                bucket.sort(key=lambda x: x[2])  # sort by row_px
            else:
                bucket.sort(key=lambda x: x[1])  # sort by col_px

            for i, (obj_id, col_px, row_px) in enumerate(bucket):
                t = (i + 1) / (n + 1)  # spacing for labels

                # starting point for the label
                if side == "left":
                    lx, ly = self.border_px // 2, int(t * H_exp)
                elif side == "right":
                    lx, ly = W_exp - self.border_px // 2, int(t * H_exp)
                elif side == "top":
                    lx, ly = int(t * W_exp), self.border_px // 2
                else:
                    lx, ly = int(t * W_exp), H_exp - self.border_px // 2

                cv2.line(image, (lx, ly), (col_px, row_px), color=(0, 165, 255), thickness=2)
                # TODO: shift the text slightly? 
                cv2.putText(image, str(obj_id), (lx, ly), 
                            cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.8, color=(0, 0, 0), thickness=1)


    def _draw_robot_heading(self, image : np.ndarray, robot_state : dict, arrow_length : int, offset : int):
        col_px, row_px = self.world_to_pixel(*robot_state["position"])
        cx, cy = col_px + offset, row_px + offset
        angle = robot_state["angle"]
        dx = int(np.cos(angle) * arrow_length)
        # TODO: this could be wrong, put the - since y down is + 
        dy = int(-np.sin(angle) * arrow_length)
        cv2.arrowedLine(image, (cx, cy), (cx + dx, cy + dy), color=(0, 255, 0), thickness=2, tipLength=0.3)


    def world_to_pixel(self, x : float, y : float) -> tuple[int, int]:
        """
        converts (x, y) in centered world meters to (col, row) in pixel array.
        Matches Renderer.to_pygame(centered=True): origin at image center, y-up.
        """
        col = int(x * self.resolution + self.width_px / 2)
        row = int(self.height_px / 2 - y * self.resolution)
        return (col, row)
    

# def test(path : str):
#     img = Image.open(path)
#     img_array = np.asarray(img)


# if __name__ == "__main__":
#     test(path="/Users/lancepharand/Desktop/Temporal_diffusion/sim/test_RGB_obs.png")
