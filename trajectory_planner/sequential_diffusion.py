import torch

from trajectory_planner.diffusion_core import (
    DiffusionPlannerBase,
    ModelConfig,
    TrainConfig,
    DiffusionTrainConfig,  # back-compat alias
)
from trajectory_planner.energy_functions import tweedie_x0, guidance_cost, push_direction
from trajectory_planner.eval_config import SequentialEvalConfig
from trajectory_planner.planner_components.trajectory_decoder import CausalTrajDecoder

__all__ = [
    "SequentialDiffusionPlanner",
    "SequentialEvalConfig",
    "TrainConfig",
    "DiffusionTrainConfig",
]


class SequentialDiffusionPlanner(DiffusionPlannerBase):
    """
    Sequential two-phase causal diffusion planner.

    Fully denoise the robot trajectory (Phase A), then fully denoise the object trajectory
    (Phase B) conditioned on the clean robot trajectory 

    Goal-conditioned guidance, when active, runs as post-hoc refinement on the clean robot
    trajectory: K iterations backpropped through Phase B. Phase B is then re-run with the refined robot trajectory.
    """
    EVAL_CONFIG_CLS = SequentialEvalConfig

    # teacher-forcing noise std for Phase B robot conditioning during training
    TF_NOISE_STD = 0.05

    def __init__(self,
                 model_cfg: ModelConfig,
                 eval_cfg: SequentialEvalConfig,
                 *,
                 rank=None,
                 local_rank=None,
                 skill_vocab=None,
                 ):
        super().__init__(
            model_cfg=model_cfg,
            eval_cfg=eval_cfg,
            rank=rank,
            local_rank=local_rank,
            skill_vocab=skill_vocab,
        )
        self.n_refine_steps = eval_cfg.n_refine_steps
        self.refine_t_frac = eval_cfg.refine_t_frac

    def _phase_b_robot_window_for_loss(self,
                                       robot_traj: torch.Tensor,
                                       robot_hist: torch.Tensor,
                                       robot_future_clean: torch.Tensor,
                                       robot_eps: torch.Tensor,
                                       timesteps: torch.Tensor) -> torch.Tensor:
        # teacher forcing for phase B: GT robot with small noise.
        # Matches inference where Phase B always sees a clean robot trajectory.
        tf_noise = torch.randn(robot_future_clean.shape, device=robot_future_clean.device, dtype=robot_future_clean.dtype, generator=self.g)
        robot_fut_tf = robot_future_clean + self.TF_NOISE_STD * tf_noise
        out = torch.cat([robot_hist, robot_fut_tf], dim=1)
        return out

    # ******* Inference ********
    def sample_future_poses(self,
                            robot_history_norm: torch.Tensor,
                            target_history_norm: torch.Tensor,
                            target_pose: torch.Tensor,
                            goal_pose: torch.Tensor,
                            robot_pose: torch.Tensor,
                            movable_positions: torch.Tensor,
                            static_map: torch.Tensor,
                            movable_map: torch.Tensor,
                            box_mask: torch.Tensor,
                            skill_token: torch.Tensor,
                            use_ema: bool = True,
                            generator=None,
                            apply_guidance: bool = False,
                            ):
        """
        args:
            robot_history_norm: (B, To, robot_pose_dim) normalized, xy in obs-step robot frame
            target_history_norm: (B, To, box_pose_dim) normalized, xy in obs-step robot frame
            target_pose: (B, box_pose_dim) WORLD-frame target box pose at obs_step
                         (adaLN cond + reused as the guidance "current target")
            goal_pose: (B, goal_dim) WORLD-frame goal at obs_step
                       (adaLN cond + reused as the guidance goal)
            robot_pose: (B, 3) WORLD-frame robot pose at obs_step
            movable_positions: (B, N_boxes, n_obs, box_pose_dim) normalized, in obs-step robot frame
            static_map: (B, 1, H, W)
            movable_map: (B, 1 OR 3 OR 4, H, W)
            box_mask: (B, N_boxes) bool
            skill_token: (B,)
            apply_guidance: if True runs goal conditioned refinement on the clean
                            robot trajectory

        Returns: normalized robot_future (B, Tp, robot_pose_dim), normalized object_future (B, Tp, box_pose_dim)
        """
        device = self.device
        model = self.ema_model if use_ema else self.model
        B = robot_history_norm.shape[0]
        To, Tp = self.n_obs_steps, self.n_future_steps

        scheduler = self.noise_scheduler
        scheduler.set_timesteps(self.num_inference_steps, device=device)

        scene_tokens, scene_kpm = model.encoder_scene(movable_positions, static_map, movable_map, box_mask)

        # Phase A: fully denoise robot trajectory
        robot_future = torch.randn((B, Tp, self.robot_pose_dim), device=device, generator=generator)
        # a_prev = robot_history_norm[:, -1:]

        for t in scheduler.timesteps:
            timestep = int(t.item())
            t_batch = torch.full((B,), timestep, device=device, dtype=torch.long)

            # # anchor slot 0 at current noise lvl
            # robot_future, _ = self._anchor_first_waypoint(
            #     robot_future, a_prev, t_batch, generator
            # )

            robot_window = torch.cat([robot_history_norm, robot_future], dim=1)

            with torch.no_grad():
                robot_eps_full = self._phase_forward(
                    model, "A", robot_window, t_batch, skill_token, goal_pose,
                    target_pose, robot_pose, scene_tokens, scene_kpm,
                )

            robot_eps = robot_eps_full[:, To:]  # (B, Tp, robot_pose_dim)
            robot_future = scheduler.step(robot_eps, timestep, robot_future, eta=self.ddim_eta).prev_sample

        # # final clamp -> plant the exact anchor
        # robot_future = robot_future.clone()
        # robot_future[:, :1] = a_prev

        # Phase B: fully denoise object trajectory conditioned on the clean robot
        robot_clean_window = torch.cat([robot_history_norm, robot_future], dim=1)
        object_future = self._denoise_object_full(
            model, target_history_norm, robot_clean_window, skill_token,
            goal_pose, target_pose, robot_pose, scene_tokens, scene_kpm, generator=generator,
        )

        # update robot traj by guidance cost through Phase B -> post refinement
        if apply_guidance:
            T_train = scheduler.config.num_train_timesteps
            refine_t = max(1, int(T_train * self.refine_t_frac))

            is_push = (skill_token != 0)

            if is_push.any():
                # compute d_hat once from the fully denoised object_future before the refinement loop
                obj_init_unnorm = self.normalizer.unnormalize(
                    {'target_traj': object_future})['target_traj']
                obj_init_world = CausalTrajDecoder.from_robot_frame(
                    obj_init_unnorm,
                    robot_pose[:, None, :2],
                    robot_pose[:, None, 2],
                )
                fixed_d_hat = push_direction(target_pose, obj_init_world[:, 0]).detach()

                for _ in range(self.n_refine_steps):
                    robot_future = robot_future.detach().requires_grad_(True)
                    robot_clean_window = torch.cat([robot_history_norm, robot_future], dim=1)

                    # noise current obj estimate at moderate t
                    t_refine = torch.full((B,), refine_t, device=device, dtype=torch.long)
                    refine_noise = torch.randn_like(object_future)
                    obj_noised = scheduler.add_noise(object_future.detach(), refine_noise, t_refine)
                    obj_window = torch.cat([target_history_norm, obj_noised], dim=1)

                    # ! forward Phase B with grad -> gradient flows through robot_window conditioning
                    obj_eps_full = self._phase_forward(
                        model, "B", obj_window, t_refine, skill_token, goal_pose,
                        target_pose, robot_pose, scene_tokens, scene_kpm,
                        robot_window=robot_clean_window,
                    )
                    obj_eps = obj_eps_full[:, To:].float()

                    alpha_bar_refine = scheduler.alphas_cumprod[refine_t].to(device)
                    obj_x0_hat = tweedie_x0(obj_noised, obj_eps, alpha_bar_refine)

                    # unnormalize, then map obs-step robot frame -> world to match goal/target
                    obj_x0_unnorm = self.normalizer.unnormalize(
                        {'target_traj': obj_x0_hat})['target_traj']
                    obj_x0_world = CausalTrajDecoder.from_robot_frame(
                        obj_x0_unnorm,
                        robot_pose[:, None, :2],
                        robot_pose[:, None, 2],
                    )

                    # pass the fixed_d_hat 
                    # ! all unnormed and in world frame
                    cost = guidance_cost(
                        target_traj_unnorm=obj_x0_world,
                        goal_unnorm=goal_pose,
                        target_current_unnorm=target_pose,
                        d_hat_override=fixed_d_hat,
                    )

                    grad = torch.autograd.grad(cost, robot_future)[0]  # (B, Tp, robot pose dim)
                    grad = self._clip_grad_per_sample(grad)

                    push_mask = is_push.float()[:, None, None]
                    robot_future = robot_future.detach() - self.guidance_scale * grad * push_mask

                # re-run Phase B with the refined robot trajectory
                robot_clean_window = torch.cat([robot_history_norm, robot_future.detach()], dim=1)
                object_future = self._denoise_object_full(
                    model, target_history_norm, robot_clean_window, skill_token,
                    goal_pose, target_pose, robot_pose, scene_tokens, scene_kpm, generator=generator,
                )

        return robot_future, object_future
