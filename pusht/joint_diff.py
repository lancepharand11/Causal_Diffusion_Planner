import torch

from pusht.pusht_diff_core import (
    PushTDiffusionBase,
    ModelConfig,
    TrainConfig,
)

__all__ = [
    "JointDiffusionPlanner",
    "ModelConfig",
    "TrainConfig",
]


class JointDiffusionPlanner(PushTDiffusionBase):
    """
    Joint diffusion planner for pusht
    
    Uses the same decoder as the interleave planner -> just uses forward_joint instead
    """
    JOINT = True

    # isn't used in joint -> kept as a no-op
    def _phase_b_robot_window_for_loss(self,
                                       robot_hist: torch.Tensor,
                                       robot_future_clean: torch.Tensor,
                                       robot_eps: torch.Tensor,
                                       timesteps: torch.Tensor) -> torch.Tensor:
        return None

    # ******* Inference ********
    @torch.no_grad()
    def sample_future_poses(self,
                            robot_history_norm: torch.Tensor,
                            target_history_norm: torch.Tensor,
                            block_kp_norm: torch.Tensor,
                            kp_disp_norm: torch.Tensor,
                            dist_norm: torch.Tensor,
                            dist_rb_norm: torch.Tensor,
                            use_ema: bool = True,
                            generator=None,
                            **guidance_kwargs,
                            ):
        """
        Joint DDIM: at each step run forward_joint once and step both trajs together
            -> single denoiser pass per DDIM step (vs 2 in interleave)

        args: same as interleave. guidance_kwargs (apply_guidance, score_only, the WORLD
              poses) are accepted and IGNORED -> joint has no guidance path yet

        returns: normalized robot_future (B, Tp, robot_pose_dim),
                 block_future (B, Tp, t_pose_dim), then cost/sel_gap as None so the
                 rollout can unpack the same 4 values it gets from interleave
        """
        if guidance_kwargs.get("apply_guidance"):
            raise NotImplementedError("joint has no guidance path -> run it unguided")
        device = self.device
        model = self.ema_model if use_ema else self.model
        B = robot_history_norm.shape[0]
        To, Tp = self.n_obs_steps, self.n_future_steps

        scheduler = self.noise_scheduler
        scheduler.set_timesteps(self.num_inference_steps, device=device)

        # init noise for both trajs
        robot_future = torch.randn((B, Tp, self.robot_pose_dim), device=device, generator=generator)
        block_future = torch.randn((B, Tp, self.t_pose_dim), device=device, generator=generator)

        for t in scheduler.timesteps:
            timestep = int(t.item())
            t_batch = torch.full((B,), timestep, device=device, dtype=torch.long)

            robot_window = torch.cat([robot_history_norm, robot_future], dim=1)
            block_window = torch.cat([target_history_norm, block_future], dim=1)

            with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                robot_eps_full, block_eps_full = model.forward_joint(
                    robot_window, block_window, t_batch,
                    kp_disp_norm, block_kp_norm, dist_norm, dist_rb_norm,
                )

            robot_out = robot_eps_full[:, To:].float()
            block_out = block_eps_full[:, To:].float()

            robot_future = scheduler.step(robot_out, timestep, robot_future, eta=self.ddim_eta).prev_sample
            block_future = scheduler.step(block_out, timestep, block_future, eta=self.ddim_eta).prev_sample

        return robot_future, block_future, None, None
