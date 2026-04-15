import numpy as np
from skills.library.base import Skill
from skills.types import BoxType, RegionType
import torch
import torch.nn.functional as F
# from skills.guards.push_path_blocked_by_movable import PushPathBlockedByMovable
# from skills.guards.push_path_blocked_by_static import PushPathBlockedByStatic


class PushBoxToGoal(Skill):
    """
    Pushes a box to a goal region.
    Robot must already be aligned/in contact with the box (done ApproachBox).

    ! IMP: Skills are specifications, not executors. the diffusion model does execution, conditioned on this skill's token_id and target_token().

    Progress metric: shortest path distance from box position to goal region center.
    """
    name = "PushBoxToGoal"
    token_id = 1
    guidance_target_idx = 1  # column 1 of the (3, K) pose tensor = nearest object (the box)

    DONE_THRESHOLD = 0.2  # m — box within this distance of goal center = done
    NEAR_ROBOT_BOX_THRESHOLD = 0.5  # m — robot must be this close to box for preconditions_met

    def __init__(self, box_id, goal_region_id, env_width: float, env_height: float, resolution: float, crop_size):
        """
        args:
            box_id : object_id of the box to push (comes from VLM planner)
            goal_region_id : object_id of the goal region (comes from VLM planner)
        """
        self.box_id = box_id
        self.goal_region_id = goal_region_id
        self.resolution = resolution
        self.env_height = env_height
        self.env_width = env_width
        self.height_px = int(env_height * resolution)
        self.width_px = int(env_width * resolution)
        self.crop_size = crop_size


    def parameters(self) -> dict[str, type]:
        return {"box_id": BoxType, "goal_region": RegionType}


    def target_token(self, obs, params) -> int:
        # TODO: encode goal_region as diffusion conditioning token
        raise NotImplementedError


    def prerequisite_guards(self, obs) -> list:
        # guard1 = PushPathBlockedByMovable(self.box_id, self.goal_region_id, resolution=self.resolution, env_height=self.env_height)
        # guard2 = PushPathBlockedByStatic(self.box_id, self.goal_region_id, resolution=self.resolution, env_height=self.env_height)

        # return [
        #     guard1.check(obs),
        #     guard2.check(obs),
        # ]
        return []


    def preconditions_met(self, obs) -> bool:
        """ Robot must be near the box """
        world_state = obs["world_state"]
        robot_pos = np.array(world_state["robot"]["position"])
        box_pos = np.array(world_state[self.box_id]["position"])
        return np.linalg.norm(robot_pos - box_pos) < self.NEAR_ROBOT_BOX_THRESHOLD


    def is_done(self, obs) -> bool:
        """ Box center is within goal region bounds """
        world_state = obs["world_state"]
        box_pos = np.array(world_state[self.box_id]["position"])
        goal_pos = np.array(world_state[self.goal_region_id]["position"])
        goal_dims = obs["attribute_dict"][self.goal_region_id]["dims"]  # (width, height) in meters
        return (abs(box_pos[0] - goal_pos[0]) < goal_dims[0] / 2 and
                abs(box_pos[1] - goal_pos[1]) < goal_dims[1] / 2)


    def add_effects(self) -> list[str]:
        return ["at ?box_id ?goal_region"]


    def delete_effects(self) -> list[str]:
        # box no longer blocks whatever corridor it was in
        return ["blocked ?corridor ?box_id"]


    def lvl1_hard_gates(self, trajectory, obs) -> bool:
        """
        Hard gates — all trajectory steps must:
            - robot stays within env bounds
            - robot doesn't collide with static obstacles
        trajectory: list of step dicts {"robot": (x, y), box_id: (x, y), ...}
        """
        static_map = obs["static_map"]
        H, W = static_map.shape

        for step in trajectory:
            robot_pose = step["robot"]
            col = int(robot_pose[0] * self.resolution)
            row = H - 1 - int(robot_pose[1] * self.resolution)

            if not (0 <= row < H and 0 <= col < W):
                return False  # out of bounds
            
            if static_map[row, col] is not None:
                return False  # static obstacle collision
        return True


    def lvl2_progress_metric(self, box_pos : torch.Tensor, dist_field : torch.Tensor, center : torch.Tensor) -> np.ndarray:
        """
        Args
            - Pass in clean estimate for the box_pos (B, 2) (no angle)
            - dist_field: shortest path dist from every cell to goal (1, 1, H, W)
            - center: current element being denoised 
        """
        B = box_pos.shape[0]
        grid_coords = self.world_to_grid_normalized(box_pos, self.crop_size, self.resolution)
        grid_coords = grid_coords.view(B, 1, 1, 2)

        # grid sample finds surrounding goal region pixels and takes the weighted avg to find dist_to_goal
        # REM: lower energy is better, gradient here is dir of greatest increase but we flip sign so should be good  
        dist_to_goal = F.grid_sample(dist_field.expand(B, -1, -1, -1),
                                     grid_coords,
                                     align_corners=True)  # (B, 1, 1, 1)

        # grad of dist_to_goal w.r.t center_t  
        # the chain is: center_t -> x0_pred -> box_pos -> grid_coords -> dist_to_goal
        grad = torch.autograd.grad(dist_to_goal.sum(), center, retain_graph=True)[0]

        return dist_to_goal, grad


    def world_to_grid_normalized(self, box_pos, crop_size, resolution):
        """
        Converts robot-relative coords (m) to normalized [-1, 1] over the cropped map 

        From torch:
        grid specifies the sampling pixel locations normalized by the input spatial dimensions. 
        Therefore, it should have most values in the range of [-1, 1]. For example, 
        values x = -1, y = -1 is the left-top pixel of input, and values x = 1, y = 1 is the right-bottom pixel of input.
        """
        crop_extent = crop_size / resolution  # m
        x = box_pos[:, 0]
        y = box_pos[:, 1]

        # x and y: [-crop_extent // 2, crop_extent // 2] -> [-1, 1]
        norm_x = x / (crop_extent / 2.0)
        norm_y = -y / (crop_extent / 2.0)  # y-flip: pymunk y-up -> array y-down

        return torch.stack([norm_x, norm_y], dim=-1)


    def world_to_pixel(self, x: float, y: float) -> tuple[int, int]:
        col = int(x * self.resolution)
        row = self.height_px - 1 - int(y * self.resolution)  # y-flip: pymunk y-up -> array y-down
        return (col, row)


    def code_signature(self) -> str:
        return "PushBoxToGoal(box_id: BoxType, goal_region: RegionType)"


    def pddl_preconditions(self) -> list[str]:
        return ["done_ApproachBox ?robot ?box_id", "near ?robot ?box_id"]
