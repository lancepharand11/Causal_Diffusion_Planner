import torch

from trajectory_planner.diffusion_core import (
    DiffusionPlannerBase,
    ModelConfig,
    TrainConfig,
    DiffusionTrainConfig,  # back-compat alias
)
from trajectory_planner.eval_config import EvalConfig, JointEvalConfig

__all__ = [
    "JointDiffusionPlanner",
    "EvalConfig",
    "JointEvalConfig",
    "TrainConfig",
    "DiffusionTrainConfig",
]


class JointDiffusionPlanner(DiffusionPlannerBase):
    """
    Joint diffusion planner
        - Models P(robot_traj, obj_traj) directly -> NO factorization, no causal phase split
        - Both robot and object futures are noised at the same diffusion timestep and denoised
        together in a single decoder pass (full cross-K attention between the two trajs)

    Uses the same Decoder Transformer arch as the 2-phase planners
    Only the forward path differs -> goes through forward_joint instead of forward_phase A/B
    """
    EVAL_CONFIG_CLS = JointEvalConfig

    def __init__(self,
                 model_cfg: ModelConfig,
                 eval_cfg: EvalConfig,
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

    # isn't used in joint -> kept as a no-op 
    def _phase_b_robot_window_for_loss(self,
                                       robot_traj: torch.Tensor,
                                       robot_hist: torch.Tensor,
                                       robot_future_clean: torch.Tensor,
                                       robot_eps: torch.Tensor,
                                       timesteps: torch.Tensor) -> torch.Tensor:
        return None
    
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
                            best_of_n: bool = False,
                            ):
        """
        Joint DDIM: at each step run forward_joint once and step both trajs together
            -> single denoiser pass per DDIM step (vs 2 in sequential/interleave)

        args: same as sequential/interleave
            best_of_n: rank the B samples by the guidance cost and also return the
                       per-sample (B,) cost. Denoising is unguided either way -> the
                       joint model has no guidance path, so this only scores the
                       finished plan. Caller does the argmin.

        Returns: normalized robot_future (B, Tp, robot_pose_dim),
                 normalized object_future (B, Tp, box_pose_dim)
                 plus cost (B,) when best_of_n
        """
        device = self.device
        model = self.ema_model if use_ema else self.model
        B = robot_history_norm.shape[0]
        To, Tp = self.n_obs_steps, self.n_future_steps

        scheduler = self.noise_scheduler
        scheduler.set_timesteps(self.num_inference_steps, device=device)

        # init noise for both trajs
        robot_future = torch.randn((B, Tp, self.robot_pose_dim), device=device, generator=generator)
        obj_future = torch.randn((B, Tp, self.box_pose_dim), device=device, generator=generator)

        for t in scheduler.timesteps:
            timestep = int(t.item())
            t_batch = torch.full((B,), timestep, device=device, dtype=torch.long)

            robot_window = torch.cat([robot_history_norm, robot_future], dim=1)
            obj_window = torch.cat([target_history_norm, obj_future], dim=1)

            with torch.no_grad():
                with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                    robot_eps_full, obj_eps_full = model(
                        robot_window=robot_window,
                        obj_window=obj_window,
                        diffusion_t=t_batch,
                        skill_token=skill_token,
                        goal_pose=goal_pose,
                        target_pose=target_pose,
                        robot_pose=robot_pose,
                        other_box_poses=movable_positions,
                        static_map=static_map,
                        movable_map=movable_map,
                        box_mask=box_mask,
                        joint=True,
                    )

            robot_out = robot_eps_full[:, To:]
            obj_out = obj_eps_full[:, To:]

            # DDIM step both at the same t -> shared schedule, paired updates
            # scheduler was built with prediction_type, so eps vs v needs no branch here
            robot_future = scheduler.step(robot_out, timestep, robot_future, eta=self.ddim_eta).prev_sample
            obj_future = scheduler.step(obj_out, timestep, obj_future, eta=self.ddim_eta).prev_sample

        # ! NavigateTo: object is stationary so just clamp obj prediction to last observed pose
        nav_mask = (skill_token == 0)
        if nav_mask.any():
            last_obj = target_history_norm[:, -1:].expand(B, Tp, self.box_pose_dim).contiguous()
            obj_future = torch.where(nav_mask[:, None, None], last_obj, obj_future)

        if best_of_n:
            # rank on the finished (t=0) plan. sdf/gate/axis are derived inside from the obs
            plan_cost = self.score_plans(
                robot_future, obj_future,
                target_pose=target_pose, goal_pose=goal_pose, robot_pose=robot_pose,
                skill_token=skill_token, static_map=static_map,
            )
            return robot_future, obj_future, plan_cost

        return robot_future, obj_future


    # ********* loss *********
    def compute_loss(self, batch, model=None):
        device = self.device

        if model is None:
            model = self.model

        # robot_traj / target_traj / movable_positions are in obs-step robot frame.
        # goal_pose / target_pose / robot_pose are in WORLD frame
        robot_traj = batch['robot_traj'].float()
        target_traj = batch['target_traj'].float()
        goal_pose = batch['goal_pose'].float()
        target_pose = batch['target_pose'].float()
        robot_pose = batch['robot_pose'].float()
        movable_positions = batch['movable_positions'].float()
        box_mask = batch['box_mask'].bool()
        static_map = batch['static_map'].float()
        movable_map = batch['movable_map'].float()
        skill_token = batch['skill_token'].long()
        valid_len = batch['valid_len'].long()

        nbatch = self.normalizer.normalize({
            'robot_traj': robot_traj,
            'target_traj': target_traj,
            'movable_positions': movable_positions,
        })
        robot_traj = nbatch['robot_traj']
        target_traj = nbatch['target_traj']
        movable_positions = nbatch['movable_positions']  # (B, K, n_obs, 2)

        B = robot_traj.shape[0]
        To = self.n_obs_steps
        Ta = self.n_future_steps

        # ! single shared timestep per sample -> both trajs live at the same noise level
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (B,), device=device).long()

        robot_hist = robot_traj[:, :To]
        robot_future_clean = robot_traj[:, To:]
        obj_hist = target_traj[:, :To]
        obj_future_clean = target_traj[:, To:]

        # valid-step mask
        valid_future_len = (valid_len - To).clamp(min=0, max=Ta)
        future_mask = (
            torch.arange(Ta, device=device)[None, :] < valid_future_len[:, None]
        ).float()  # (B, Ta)

        # add noise independently to robot and object futures at the SAME t per sample
        robot_eps = torch.randn(robot_future_clean.shape, device=device, dtype=robot_future_clean.dtype, generator=self.g)
        robot_noised = self.noise_scheduler.add_noise(robot_future_clean, robot_eps, timesteps)

        obj_eps = torch.randn(obj_future_clean.shape, device=device, dtype=obj_future_clean.dtype, generator=self.g)
        obj_noised = self.noise_scheduler.add_noise(obj_future_clean, obj_eps, timesteps)

        robot_window = torch.cat([robot_hist, robot_noised], dim=1)  # (B, T, 4)
        obj_window = torch.cat([obj_hist, obj_noised], dim=1)  # (B, T, 2)

        # ! route through model() with joint=True so DDP grad sync still works
        with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
            robot_pred, obj_pred = model(
                robot_window=robot_window,
                obj_window=obj_window,
                diffusion_t=timesteps,
                skill_token=skill_token,
                goal_pose=goal_pose,
                target_pose=target_pose,
                robot_pose=robot_pose,
                other_box_poses=movable_positions,
                static_map=static_map,
                movable_map=movable_map,
                box_mask=box_mask,
                joint=True,
            )

            robot_pred_future = robot_pred[:, To:]
            obj_pred_future = obj_pred[:, To:]

            # eps under epsilon, velocity under v_prediction
            robot_target = self.model_target(robot_future_clean, robot_eps, timesteps)
            obj_target = self.model_target(obj_future_clean, obj_eps, timesteps)

            # per-feature SE for robot (B, Ta, 4) -> kept un-reduced so can log per feature
            robot_se_per_feat = (robot_pred_future - robot_target) ** 2
            robot_mse = robot_se_per_feat.mean(dim=-1)  # (B, Ta)

            obj_mse = ((obj_pred_future - obj_target) ** 2).mean(dim=-1)  # (B, Ta)

            # zero out object loss for NavigateTo -> object is stationary so no obj signal to learn
            obj_skill_mask = (skill_token != 0).float()[:, None]  # (B, 1)
            obj_future_mask = future_mask * obj_skill_mask  # (B, Ta)

            robot_loss = (robot_mse * future_mask).sum() / future_mask.sum().clamp(min=1)
            obj_loss = (obj_mse * obj_future_mask).sum() / obj_future_mask.sum().clamp(min=1)
            loss = robot_loss + obj_loss

            # per-feature robot loss
            robot_loss_per_feat = (
                robot_se_per_feat * future_mask[..., None]
            ).sum(dim=(0, 1)) / future_mask.sum().clamp(min=1)

        return loss, robot_loss, obj_loss, robot_loss_per_feat

    # ********* validation recon *********
    def _accumulate_recon_mse(self, vbatch, recon_t_values, recon_mses_by_t, recon_ema_mses_by_t):
        """
        One-step x0 reconstruction MSE at fixed t values using the joint forward
        """
        device = self.device

        robot_traj_v = vbatch['robot_traj'].float()
        target_traj_v = vbatch['target_traj'].float()
        goal_pose_v = vbatch['goal_pose'].float()
        target_pose_v = vbatch['target_pose'].float()
        robot_pose_v = vbatch['robot_pose'].float()
        movable_v = vbatch['movable_positions'].float()
        box_mask_v = vbatch['box_mask'].bool()
        static_map_v = vbatch['static_map'].float()
        movable_map_v = vbatch['movable_map'].float()
        skill_tok_v = vbatch['skill_token'].long()
        valid_len_v = vbatch['valid_len'].long()

        nvbatch = self.normalizer.normalize({
            'robot_traj': robot_traj_v,
            'target_traj': target_traj_v,
            'movable_positions': movable_v,
        })
        robot_traj_v = nvbatch['robot_traj']
        target_traj_v = nvbatch['target_traj']
        movable_v = nvbatch['movable_positions']

        To = self.n_obs_steps
        robot_hist_v = robot_traj_v[:, :To]
        robot_future_v = robot_traj_v[:, To:]
        obj_hist_v = target_traj_v[:, :To]
        obj_future_v = target_traj_v[:, To:]

        B_v = robot_traj_v.shape[0]
        Ta = robot_future_v.shape[1]

        valid_future_len = (valid_len_v - To).clamp(min=0, max=Ta)
        future_mask = (
            torch.arange(Ta, device=device)[None, :] < valid_future_len[:, None]
        ).float()

        # mask obj recon for NavigateTo (object is stationary so won't be denoised at eval)
        obj_skill_mask_v = (skill_tok_v != 0).float()[:, None]
        obj_future_mask_v = future_mask * obj_skill_mask_v  # (B, Ta)

        for t_int in recon_t_values:
            t_bv = torch.full((B_v,), t_int, device=device, dtype=torch.long)

            # noise both at the same t -> matches joint training
            r_noise_v = torch.randn(robot_future_v.shape, device=device, dtype=robot_future_v.dtype, generator=self.g)
            o_noise_v = torch.randn(obj_future_v.shape, device=device, dtype=obj_future_v.dtype, generator=self.g)
            r_noised = self.noise_scheduler.add_noise(robot_future_v, r_noise_v, t_bv)
            o_noised = self.noise_scheduler.add_noise(obj_future_v, o_noise_v, t_bv)

            robot_win = torch.cat([robot_hist_v, r_noised], dim=1)
            obj_win = torch.cat([obj_hist_v, o_noised], dim=1)

            for mdl, mse_dict in [(self.model, recon_mses_by_t),
                                   (self.ema_model, recon_ema_mses_by_t)]:
                with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                    r_eps, o_eps = mdl(
                        robot_window=robot_win, obj_window=obj_win,
                        diffusion_t=t_bv, skill_token=skill_tok_v,
                        goal_pose=goal_pose_v, target_pose=target_pose_v,
                        robot_pose=robot_pose_v,
                        other_box_poses=movable_v,
                        static_map=static_map_v, movable_map=movable_map_v,
                        box_mask=box_mask_v,
                        joint=True,
                    )

                # one step x0 prediction (direct inversion) for both trajs
                abar = self.noise_scheduler.alphas_cumprod[t_int].to(device)
                r_out = r_eps[:, To:]
                o_out = o_eps[:, To:]
                if self.prediction_type == "v_prediction":
                    r_x0 = self.tweedie_x0(r_noised, None, abar, v_pred=r_out)
                    o_x0 = self.tweedie_x0(o_noised, None, abar, v_pred=o_out)
                else:
                    r_x0 = self.tweedie_x0(r_noised, r_out, abar)
                    o_x0 = self.tweedie_x0(o_noised, o_out, abar)
                robot_step_mse = ((r_x0 - robot_future_v) ** 2).mean(dim=-1)  # (B, Ta)
                obj_step_mse = ((o_x0 - obj_future_v) ** 2).mean(dim=-1)  # (B, Ta)

                robot_recon = (robot_step_mse * future_mask).sum() / future_mask.sum().clamp(min=1)
                obj_recon = (obj_step_mse * obj_future_mask_v).sum() / obj_future_mask_v.sum().clamp(min=1)
                masked_mse = robot_recon + obj_recon
                mse_dict[t_int].append(masked_mse.item())
