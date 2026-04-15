import numpy as np
from skills.library.base import Skill
from skills.types import PoseType
import torch
import torch.nn.functional as F


class NavigateTo(Skill):
    """
    General-purpose navigation primitive.
    For moving the robot through free space to a target pose.
    Target can be a region, object position, or pre-push staging pose.

    ! IMP: Skills are specifications, not executors — the diffusion model executes, conditioned on this skill's token_id and target_token().
    """
    name = "NavigateTo"
    token_id = 0
    guidance_target_idx = 0  # column 0 of the (3, K) pose tensor = robot
    DONE_THRESHOLD = 0.2  # m. if robot within this distance of target = done

    def __init__(self, target_pose, env_width : float, env_height : float, resolution : float, crop_size):
        self.target_pose = np.array(target_pose, dtype=float)  # target position in world coords (meters)
        self.resolution = resolution  # res: pixels per meter
        self.height_px = int(env_height * resolution)
        self.width_px = int(env_width * resolution)
        self.crop_size = crop_size


    def parameters(self) -> dict[str, type]:
        # type signature — used by PDDL auto-gen and code-gen verifier
        return {"target_pose": PoseType}


    def target_token(self, obs, params) -> int:
        # TODO: encode target_pose as diffusion conditioning token
        # depends on diffusion model's token encoding scheme
        raise NotImplementedError


    def prerequisite_guards(self, obs) -> list:
        return []  # NavigateTo has no prerequisites


    def preconditions_met(self, obs) -> bool:
        return True  # can always be called


    def is_done(self, obs) -> bool:
        robot_pos = np.array(obs["world_state"]["robot"]["position"])
        return np.linalg.norm(robot_pos - self.target_pose) < self.DONE_THRESHOLD


    def add_effects(self) -> list[str]:
        # TODO: this might be wrong
        return ["at ?robot ?target_pose"]


    def delete_effects(self) -> list[str]:
        return []


    def lvl1_hard_gates(self, trajectory, obs) -> bool:
        """
        Hard gates and all trajectory steps must:
            - stay within env bounds
            - not collide with static obstacles

        # TODO: may update this
        trajectory: list of (x, y) world positions over the future horizon
        """
        static_map = obs["static_map"]
        H, W = static_map.shape

        for step in trajectory:
            robot_pose = step["robot"]
            col = int(robot_pose[0] * self.resolution)
            row = H - 1 - int(robot_pose[1] * self.resolution)  # y-flip

            if not (0 <= row < H and 0 <= col < W):
                return False   # out of bounds
            if static_map[row, col] is not None:
                return False   # static obstacle collision
        return True


    def lvl2_progress_metric(self, robot_pos : torch.Tensor, dist_field : torch.Tensor, center : torch.Tensor) -> np.ndarray:
        """
        Args
            - Pass in clean estimate for the robot_pos (B, 2) (no angle)
            - dist_field: shortest path dist from every cell to goal (1, 1, H, W)
            - center: current element being denoised 
        """
        B = robot_pos.shape[0]
        grid_coords = self.world_to_grid_normalized(robot_pos)
        grid_coords = grid_coords.view(B, 1, 1, 2)

        # grid sample finds surrounding goal region pixels and takes the weighted avg to find dist_to_goal
        # REM: lower energy is better, gradient here is dir of greatest increase but we flip sign so should be good  
        dist_to_goal = F.grid_sample(dist_field.expand(B, -1, -1, -1),
                                     grid_coords,
                                     align_corners=True)  # (B, 1, 1, 1)

        # grad of dist_to_goal w.r.t center_t 
        # the chain is: center_t -> x0_pred -> robot_pos -> grid_coords -> dist_to_goal
        grad = torch.autograd.grad(dist_to_goal.sum(), center, retain_graph=True)[0]

        return dist_to_goal, grad


    def world_to_grid_normalized(self, robot_pos, crop_size, resolution):
        """
        Converts robot-relative coords (m) to normalized [-1, 1] over the cropped map 

        From torch:
        grid specifies the sampling pixel locations normalized by the input spatial dimensions. 
        Therefore, it should have most values in the range of [-1, 1]. For example, 
        values x = -1, y = -1 is the left-top pixel of input, and values x = 1, y = 1 is the right-bottom pixel of input.
        """
        crop_extent = crop_size / resolution  # m
        x = robot_pos[:, 0]
        y = robot_pos[:, 1]

        # x and y: [-crop_extent // 2, crop_extent // 2] -> [-1, 1]
        norm_x = x / (crop_extent / 2.0)
        norm_y = -y / (crop_extent / 2.0)  # y-flip: pymunk y-up -> array y-down

        return torch.stack([norm_x, norm_y], dim=-1)
    

    def world_to_pixel(self, x : float, y : float) -> tuple[int, int]:
        """
        converts (x, y) in meters to (col, row) in pixel array
        """
        col = int(x * self.resolution)
        row = self.height_px - 1 - int(y * self.resolution)  # flip y since pymunk has y as up
        return (col, row)


    def code_signature(self) -> str:
        return "NavigateTo(target_pose: PoseType)"


    def pddl_preconditions(self) -> list[str]:
        return []   # no preconditions
