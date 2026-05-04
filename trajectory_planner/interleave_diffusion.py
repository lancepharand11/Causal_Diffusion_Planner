import torch

from trajectory_planner.diffusion_core import (
    DiffusionPlannerBase,
    ModelConfig,
    TrainConfig,
    DiffusionTrainConfig,  # back-compat alias
)
from trajectory_planner.energy_functions import tweedie_x0, guidance_cost, push_direction
from trajectory_planner.eval_config import InterleaveEvalConfig
from trajectory_planner.planner_components.trajectory_decoder import CausalTrajDecoder

__all__ = [
    "InterleaveDiffusionPlanner",
    "InterleaveEvalConfig",
    "TrainConfig",
    "DiffusionTrainConfig",
]


class InterleaveDiffusionPlanner(DiffusionPlannerBase):
    """
    Interleaved two-phase causal diffusion planner.

    At each DDIM step, denoise the robot trajectory first (Phase A), then denoise the object
    trajectory (Phase B) conditioned on the robot's already-denoised state at this step.
    """
    EVAL_CONFIG_CLS = InterleaveEvalConfig

    def __init__(self,
                 model_cfg: ModelConfig,
                 eval_cfg: InterleaveEvalConfig,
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
        self.r_g = 0.1
        self.guidance_start_frac = eval_cfg.guidance_start_frac

    def _phase_b_robot_window_for_loss(self,
                                       robot_traj: torch.Tensor,
                                       robot_hist: torch.Tensor,
                                       robot_future_clean: torch.Tensor,
                                       robot_eps: torch.Tensor,
                                       timesteps: torch.Tensor) -> torch.Tensor:
        # Phase B robot conditioning: robot noised to the next (more denoised) timestep
        # Matches inference where Phase B sees robot after one DDIM step
        step_size = self.noise_scheduler.config.num_train_timesteps // self.num_inference_steps
        timesteps_next = (timesteps - step_size).clamp(min=0)
        robot_noised_next = self.noise_scheduler.add_noise(robot_future_clean, robot_eps, timesteps_next)
        return torch.cat([robot_hist, robot_noised_next], dim=1)  # (B, T, robot_pose_dim)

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
                        (anchors the obs-step robot frame for to_robot_frame inside the model)
            movable_positions: (B, N_boxes, n_obs, box_pose_dim) normalized, in obs-step robot frame
            static_map: (B, 1, H, W)
            movable_map: (B, 1, H, W)
            box_mask: (B, N_boxes) bool
            skill_token: (B,)
            apply_guidance: if True, run goal-conditioned guidance through Phase B
                            (per-sample masked by skill_token != 0).

        Returns: normalized -> robot_future (B, Tp, robot_pose_dim), object_future (B, Tp, box_pose_dim)
        """
        device = self.device
        model = self.ema_model if use_ema else self.model
        B = robot_history_norm.shape[0]
        To, Tp = self.n_obs_steps, self.n_future_steps

        scheduler = self.noise_scheduler
        scheduler.set_timesteps(self.num_inference_steps, device=device)

        scene_tokens, scene_kpm = model.encoder_scene(movable_positions, static_map, movable_map, box_mask)

        robot_future = torch.randn((B, Tp, self.robot_pose_dim), device=device, generator=generator)
        object_future = torch.randn((B, Tp, self.box_pose_dim), device=device, generator=generator)

        # guidance setup
        if apply_guidance:
            T_train = scheduler.config.num_train_timesteps
            guidance_start_t = int(T_train * self.guidance_start_frac)
            is_push = (skill_token != 0)

            # skip guidance when no sample is near the goal
            box_dist = (goal_pose - target_pose).norm(dim=-1)  # (B,)
            GUIDE_DIST_THRESH = 2.0 * self.r_g
            near_goal_any = (box_dist < GUIDE_DIST_THRESH).any()

            fixed_d_hat = None

        for t in scheduler.timesteps:
            timestep = int(t.item())
            t_batch = torch.full((B,), timestep, device=device, dtype=torch.long)

            # ! IMP: guidance only in later steps (lower t) where Tweedie estimate is cleaner
            guide_now = (apply_guidance 
                         and (timestep < guidance_start_t) 
                         and is_push.any()
                         and near_goal_any)
            
            if guide_now:
                # guidance chain: tau^R_t -> Tweedie A -> Phase B -> Tweedie B -> cost
                robot_future = robot_future.detach().requires_grad_(True)
                robot_window = torch.cat([robot_history_norm, robot_future], dim=1)

                robot_eps_full = self._phase_forward(
                    model, "A", robot_window, t_batch, skill_token, goal_pose,
                    target_pose, robot_pose, scene_tokens, scene_kpm,
                )
                robot_eps = robot_eps_full[:, To:].float()

                # get est for robot
                alpha_bar = scheduler.alphas_cumprod[timestep].to(device)
                robot_x0_hat = tweedie_x0(robot_future, robot_eps, alpha_bar)

                # phase B conditioned on robot est
                robot_cond = torch.cat([robot_history_norm, robot_x0_hat], dim=1)
                obj_window_g = torch.cat([target_history_norm, object_future.detach()], dim=1)

                obj_eps_full_g = self._phase_forward(
                    model, "B", obj_window_g, t_batch, skill_token, goal_pose,
                    target_pose, robot_pose, scene_tokens, scene_kpm,
                    robot_window=robot_cond,
                )
                obj_eps_g = obj_eps_full_g[:, To:].float()

                # get est for object
                obj_x0_hat = tweedie_x0(object_future.detach(), obj_eps_g, alpha_bar)

                # unnormalize, then map obs-step robot frame -> world to match goal/target
                obj_x0_unnorm = self.normalizer.unnormalize(
                    {'target_traj': obj_x0_hat})['target_traj']
                obj_x0_world = CausalTrajDecoder.from_robot_frame(
                    obj_x0_unnorm,
                    robot_pose[:, None, :2],
                    robot_pose[:, None, 2],
                )

                if fixed_d_hat is None: 
                    fixed_d_hat = push_direction(target_pose, obj_x0_world[:, 0]).detach()

                # OLD: cost recomputed d_hat internally every iteration -> no need it should be fixed, also causes push axis to rotate within plan
                # cost = guidance_cost(
                #     target_traj_unnorm=obj_x0_world,
                #     goal_unnorm=goal_pose,
                #     target_current_unnorm=target_pose,
                #     r_g=self.r_g
                # )

                # pass the fixed_d_hat (only computed once per plan above)
                cost = guidance_cost(
                    target_traj_unnorm=obj_x0_world,
                    goal_unnorm=goal_pose,
                    target_current_unnorm=target_pose,
                    r_g=self.r_g,
                    alpha=20.0,
                    beta=50.0,
                    d_hat_override=fixed_d_hat,
                )

                # debug stuff: where is the predicted endpoint along the push axis, and how fast is it moving?
                with torch.no_grad():
                    e = obj_x0_world[:, -1] - goal_pose
                    diag_d_hat = fixed_d_hat
                    e_par = (e * diag_d_hat).sum(dim=-1)
                    e_norm = e.norm(dim=-1)
                    v_term = obj_x0_world[:, -1] - obj_x0_world[:, -2]
                    v_par = (v_term * diag_d_hat).sum(dim=-1)
                    print(f"  [push-diag] t={timestep} "
                        f"e_par={e_par[0].item():+.4f} (>0=overshoot) "
                        f"e_norm={e_norm[0].item():.4f} "
                        f"v_par={v_par[0].item():+.4f} (>0=fwd vel) "
                        f"d_hat=[{diag_d_hat[0, 0].item():+.3f}, {diag_d_hat[0, 1].item():+.3f}]")

                # gradient w.r.t tau_R^t
                grad = torch.autograd.grad(cost, robot_future)[0]
                gn_pre_norm = grad.reshape(grad.shape[0], -1).norm(dim=-1).mean().item()
                grad = self._clip_grad_per_sample(grad)

                # debug stuff
                gn_post_norm = grad.reshape(grad.shape[0], -1).norm(dim=-1).mean().item()
                print(f"  [guide-diag] t={timestep} cost={cost.item():.5f} "
                      f"|grad|_pre_clip={gn_pre_norm:.5f} "
                      f"|grad|_post_clip={gn_post_norm:.5f} "
                      f"clip_thresh={self.grad_max_norm}")

                robot_future = robot_future.detach()
                # NOTE: reuse robot_eps from guidance pass to avoid another Phase A fwd
                robot_eps_for_ddim = robot_eps.detach()
            else:
                robot_eps_for_ddim = None

            # Phase A for denoise robot (if not using guidance)
            if robot_eps_for_ddim is None:
                # standard forward (no grad needed)
                robot_window = torch.cat([robot_history_norm, robot_future], dim=1)

                with torch.no_grad():
                    robot_eps_full = self._phase_forward(
                        model, "A", robot_window, t_batch, skill_token, goal_pose,
                        target_pose, robot_pose, scene_tokens, scene_kpm,
                    )
                robot_eps_for_ddim = robot_eps_full[:, To:]

            # DDIM reverse step for robot
            robot_future = scheduler.step(robot_eps_for_ddim, timestep, robot_future, eta=self.ddim_eta).prev_sample

            # apply guidance correction after DDIM step
            if guide_now:
                push_mask = is_push.float()[:, None, None]
                robot_future = robot_future - self.guidance_scale * grad * push_mask

            # Phase B: denoise object conditioned on stepped robot
            robot_cond_window = torch.cat([robot_history_norm, robot_future], dim=1)
            object_window = torch.cat([target_history_norm, object_future], dim=1)

            with torch.no_grad():
                object_eps_full = self._phase_forward(
                    model, "B", object_window, t_batch, skill_token, goal_pose,
                    target_pose, robot_pose, scene_tokens, scene_kpm,
                    robot_window=robot_cond_window,
                )

            object_eps = object_eps_full[:, To:]
            object_future = scheduler.step(object_eps, timestep, object_future, eta=self.ddim_eta).prev_sample

        return robot_future, object_future
