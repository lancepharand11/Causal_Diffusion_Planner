import numpy as np
from sim.labeler import Labeler
from sim.occupancy_map import OccupancyMaps


class TaskPlannerObservation:
    """
    Defines the input observation for the VLM task planner
    """
    def __init__(self, labeler: Labeler):
        self.labeler = labeler


    def build_obs(self, img_rgb : np.ndarray, state : dict, attribute_dict : dict) -> dict:
        """
        Returns:
            - "annotated_image" : img with object labels and robot heading drawn as an arrow
            - "attribute_text" : object attributes as formatted text
        """
        annot_img = self.labeler.label_image(img_rgb, state=state, attribute_dict=attribute_dict)
        return {
            "annotated_image": annot_img,
            "attribute_text": self._format_attribute_dict(attribute_dict),
        }


    def _format_attribute_dict(self, attribute_dict : dict) -> str:
        """
        Converts attribute_dict to str for the VLM
        Example line: box_3: {type: BoxType, movable: True, color: red, dims: (0.3, 0.3), etc.}
        """
        lines = []
        for obj_id, attrs in attribute_dict.items():
            type_name = attrs["type"].__name__
            line = line = (f"{obj_id}: {{type: {type_name}, movable: {attrs['movable']}, "
                            f"color: {attrs['color']}, dims: {attrs['dims']}, "
                            f"centroid_location: {attrs['centroid_location']}, angle: {attrs['angle']}}}")
            lines.append(line)
        return "\n".join(lines)

# TODO: update
class DiffusionObservation:
    """
    Builds the runtime observation consumed by skills and the diffusion executor
    """
    def __init__(self):
        pass

    def build_obs(self, world_state: dict, occupancy_maps: OccupancyMaps, target_mask : np.ndarray, goal_mask : np.ndarray, skill : str, attribute_dict: dict) -> dict:
        """
        Returns:
            - "static_map" : (H, W) object array, cells hold 1 or 0
            - "movable_map" : (H, W) object array, cells hold 1 or 0
            - "target_mask": (H, W) array, highlights the obj being pushed
            - "goal_mask": (H, W) array, highlights the goal region to push obj to
            - "robot_pose": (3, 1) array, current pose of robot
        """
        robot_position = np.array(world_state["robot"]["position"]).reshape(-1, 1)
        robot_angle = np.array(world_state["robot"]["angle"]).reshape(-1, 1)
        robot_pose = np.concatenate((robot_position, robot_angle), axis=0)

        return {
            "static_map": occupancy_maps.static_map,  # channel 0
            "movable_map": occupancy_maps.movable_map,  # channel 1
            "target_mask": target_mask,  # channel 2
            "goal_mask": goal_mask,  # channel 3
            "skill_token": skill,  # will prob use FiLM conditioning
            "robot_pose": robot_pose  # will set this as pose at t = 0 
        }
