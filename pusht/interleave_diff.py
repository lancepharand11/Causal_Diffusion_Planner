import torch

from pusht.pusht_diff_core import (
    PushTDiffusionBase,
    ModelConfig,
    TrainConfig,
)

from pusht.pusht_energy_func import *

__all__ = [
    "InterleaveDiffusionPlanner",
    "ModelConfig",
    "TrainConfig",
]


class InterleaveDiffusionPlanner(PushTDiffusionBase):
    """
    Interleaved two-phase causal diffusion planner for pusht

    At each DDIM step, denoise the agent trajectory first (Phase A), then denoise the T
    block keypoint trajectory (Phase B) conditioned on the agent's already-denoised
    estimate at this step
    """
    JOINT = False

    @staticmethod
    def _alpha_bar_prev(scheduler, timestep, step_size, device):
        prev_t = timestep - step_size
        if prev_t >= 0:
            return scheduler.alphas_cumprod[prev_t].to(device)
        return scheduler.final_alpha_cumprod.to(device)

    @staticmethod
    def _mpgd_rescale(x0_corr, eps, alpha_bar_t, alpha_bar_prev, eta=0.0, generator=None):
        """
        MPGD Eq. 6 rescale of a corrected x0 estimate
        """
        if eta > 0:
            sigma_sq = (eta ** 2) * ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)) \
                       * (1.0 - alpha_bar_t / alpha_bar_prev)
            sigma_sq = sigma_sq.clamp(min=0.0)
            sigma = sigma_sq.sqrt()
        else:
            sigma_sq = torch.zeros_like(alpha_bar_t)
            sigma = torch.zeros_like(alpha_bar_t)

        eps_coef = (1.0 - alpha_bar_prev - sigma_sq).clamp(min=0.0).sqrt()
        out = alpha_bar_prev.sqrt() * x0_corr + eps_coef * eps
        if eta > 0:
            z = torch.randn(x0_corr.shape, device=x0_corr.device,
                            dtype=x0_corr.dtype, generator=generator)
            out = out + sigma * z
        return out

    @staticmethod
    def _to_world(traj_rf: torch.Tensor, robot_xy: torch.Tensor) -> torch.Tensor:
        """
        (B, T, D) robot frame -> world, D in {2, Kp}

        ! PushT's agent frame is TRANSLATION-ONLY (no heading), so this is one addition.
        The mobile robot needs from_robot_frame's rotation instead
        """
        B, T, D = traj_rf.shape
        return (traj_rf.reshape(B, T, -1, 2) + robot_xy[:, None, None, :]).reshape(B, T, D)

    def _phase_b_robot_window_for_loss(self,
                                       robot_hist: torch.Tensor,
                                       robot_future_clean: torch.Tensor,
                                       robot_eps: torch.Tensor,
                                       timesteps: torch.Tensor) -> torch.Tensor:
        # Phase B robot conditioning: robot noised to the next (more denoised) timestep
        # Proxy for the x0 estimate Phase B sees at inference after one DDIM step 
        # -> at low t, these are roughly the same, which is when conditioning is used due to the new gating
        step_size = self.noise_scheduler.config.num_train_timesteps // self.num_inference_steps
        timesteps_next = (timesteps - step_size).clamp(min=0)
        robot_noised_next = self.noise_scheduler.add_noise(robot_future_clean, robot_eps, timesteps_next)
        return torch.cat([robot_hist, robot_noised_next], dim=1)  # (B, T, robot_pose_dim)

    # ******* Inference ********
    def sample_future_poses(self,
                            robot_history_norm: torch.Tensor,
                            target_history_norm: torch.Tensor,
                            block_kp_norm: torch.Tensor,
                            kp_disp_norm: torch.Tensor,
                            dist_norm: torch.Tensor,
                            target_pose: torch.Tensor = None,
                            goal_pose: torch.Tensor = None,
                            robot_pose: torch.Tensor = None,
                            use_ema: bool = True,
                            apply_guidance: bool = False,
                            guidance_method: str = None,
                            generator=None,
                            ):
        """
        args: the *_norm ones are normalized and in the obs-step agent frame
            robot_history_norm: (B, To, robot_pose_dim)
            target_history_norm: (B, To, Kp)
            block_kp_norm: (B, t_pose_dim) block keypoints at obs_step
            kp_disp_norm: (B, t_pose_dim) goal_kp - block_kp
            dist_norm: (B, 1) centroid distance
            target_pose: (B, Kp) WORLD T block keypoints at obs_step. guidance only
            goal_pose: (B, Kp) WORLD goal keypoints. guidance only
            robot_pose: (B, 2) WORLD agent xy at obs_step. guidance only
            apply_guidance: needs the three WORLD args above

        returns: normalized -> robot_future (B, Tp, robot_pose_dim), block_future (B, Tp, t_pose_dim)
        """
        if apply_guidance and any(x is None for x in (target_pose, goal_pose, robot_pose)):
            raise ValueError("apply_guidance needs target_pose, goal_pose and robot_pose (WORLD frame)")
        device = self.device
        model = self.ema_model if use_ema else self.model
        B = robot_history_norm.shape[0]
        To, Tp = self.n_obs_steps, self.n_future_steps

        scheduler = self.noise_scheduler
        scheduler.set_timesteps(self.num_inference_steps, device=device)

        robot_future = torch.randn((B, Tp, self.robot_pose_dim), device=device, generator=generator)
        block_future = torch.randn((B, Tp, self.t_pose_dim), device=device, generator=generator)
        
        # guidance setup
        if apply_guidance:
            ec = self.eval_cfg
            if guidance_method is None:
                guidance_method = getattr(ec, 'guidance_method', 'mpgd')
            assert guidance_method in ('mpgd', 'dps'), \
                f"guidance_method must be 'mpgd' or 'dps', got {guidance_method!r}"

            T_train = scheduler.config.num_train_timesteps
            guidance_start_t = int(T_train * self.guidance_start_frac)

            # MPGD-only: stop early so eps_theta can try to clean up off-manifold drift
            # DPS re-projects via eps_theta at every iteration so end_frac is ignored
            if guidance_method == 'mpgd':
                guidance_end_t = int(T_train * getattr(ec, 'guidance_end_frac', 0.0))
            else:
                guidance_end_t = 0

            # step sizes (per-term)
            c_place = (ec.c_place if ec.c_place is not None else self.guidance_scale)
            c_pred = (ec.c_pred if ec.c_pred is not None else self.guidance_scale)
            c_retreat = (ec.c_retreat if ec.c_retreat is not None else self.guidance_scale)

            # ! lock push axis from current obs before the loop
            # PER KEYPOINT (B, N, 2)
            geom_delta = goal_pose.reshape(B, -1, 2) - target_pose.reshape(B, -1, 2)
            fixed_d_hat = (geom_delta / geom_delta.norm(dim=-1, keepdim=True).clamp(min=1e-7)).detach()

            # ! IMP: mode indicators computed ONCE per plan from current obs
            b_bad = bad_approach_indicator(
                robot_pose, target_pose, goal_pose,
                c_align=ec.c_align, r_placed=ec.r_placed,
            )
            b_placed = already_placed_indicator(target_pose, goal_pose, r_placed=ec.r_placed)
            m_retreat = retreat_gate(b_bad, b_placed)

            if self.debug:
                print(f"  [mode-diag] b_bad={b_bad[0].item():.3f} "
                        f"b_placed={b_placed[0].item():.3f} "
                        f"m_retreat={m_retreat[0].item():.3f}")

        step_size = scheduler.config.num_train_timesteps // self.num_inference_steps

        cost = None

        for t in scheduler.timesteps:
            timestep = int(t.item())
            t_batch = torch.full((B,), timestep, device=device, dtype=torch.long)
            alpha_bar_t = scheduler.alphas_cumprod[timestep].to(device)

            # guidance window: active for t in [guidance_end_t, guidance_start_t)
            guide_now = (apply_guidance
                         and (timestep <= guidance_start_t)
                         and (timestep >= guidance_end_t))

            # method dictates Phase A grad mode and what we diff w.r.t
            #   -> mpgd: grad_wrt is detached robot_x0_var so Phase A no grad
            #   -> dps: grad_wrt is robot_future itself so Phase A WITH grad
            phase_a_with_grad = guide_now and guidance_method == 'dps'

            # Phase A -> agent
            with torch.set_grad_enabled(phase_a_with_grad):
                if phase_a_with_grad:
                    robot_future = robot_future.detach().requires_grad_(True)
                robot_window = torch.cat([robot_history_norm, robot_future], dim=1)
                with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                    robot_eps_full = model.forward_phase(
                        robot_window, t_batch, kp_disp_norm, block_kp_norm, dist_norm, phase="A",
                    )
                robot_eps = robot_eps_full[:, To:].float()
                # clean estimate is what Phase B conditions on
                robot_x0_hat = self.tweedie_x0(robot_future, robot_eps, alpha_bar_t)

            if guide_now:
                if guidance_method == 'mpgd':
                    robot_x0_var = robot_x0_hat.detach().requires_grad_(True)
                    grad_wrt = robot_x0_var
                    robot_for_cost = robot_x0_var
                    phase_b_robot_cond = robot_x0_var
                else:  # dps
                    grad_wrt = robot_future
                    robot_for_cost = robot_x0_hat
                    phase_b_robot_cond = robot_x0_hat
            else:
                grad_wrt = None
                robot_for_cost = robot_x0_hat
                phase_b_robot_cond = robot_x0_hat

            # Phase B -> T block keypoints
            with torch.set_grad_enabled(guide_now):
                robot_cond_window = torch.cat([robot_history_norm, phase_b_robot_cond], dim=1)
                block_window = torch.cat([target_history_norm, block_future], dim=1)
                with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                    block_eps_full = model.forward_phase(
                        block_window, t_batch, kp_disp_norm, block_kp_norm, dist_norm, phase="B",
                        robot_window=robot_cond_window,
                        robot_gate=self.robot_gate(t_batch),
                    )
                block_eps = block_eps_full[:, To:].float()
                block_x0_hat = self.tweedie_x0(block_future, block_eps, alpha_bar_t) if guide_now else None

            apply_robot = False
            step = None  # correction tensor, populated when guide_now fires

            if guide_now:
                # decode both predictions -> WORLD frame for the cost
                unnorm = self.normalizer.unnormalize
                block_x0_world = self._to_world(
                    unnorm({'target_traj': block_x0_hat})['target_traj'], robot_pose)
                robot_x0_world = self._to_world(
                    unnorm({'robot_traj': robot_for_cost})['robot_traj'], robot_pose)

                cost, term_costs = guidance_cost(
                    target_traj_unnorm=block_x0_world,
                    robot_traj_world_xy=robot_x0_world,
                    goal_unnorm=goal_pose,
                    target_current_unnorm=target_pose,
                    m_retreat=m_retreat,
                    r_g=ec.r_g,
                    alpha=ec.alpha,
                    w_under=ec.w_under,
                    delta=ec.delta,
                    r_clear=ec.r_clear,
                    d_hat_override=fixed_d_hat,
                    # ! per sample (B,) so the caller can rank plans for best-of-N.
                    # .sum() below recovers exactly what reduce=True gave, so the
                    # gradients are unchanged
                    reduce=False,
                    debug=self.debug,
                )

                # filter any terms below a tol and assume its noise
                # -> seems to improve traj smoothness
                active_terms = []
                for name, c in (('place', c_place), ('pred', c_pred), ('retreat', c_retreat)):
                    if term_costs[name].sum().item() >= ec.cost_tol:
                        active_terms.append((name, term_costs[name], c))

                step = torch.zeros_like(grad_wrt)
                gn_pre = {n: 0.0 for n in ('place', 'pred', 'retreat')}

                # per-term grads, each normalized to a unit direction then scaled by c
                for i, (name, tc, c) in enumerate(active_terms):
                    more = (i < len(active_terms) - 1)
                    # tc is (B,) -> sum to a scalar for autograd. Batch entries are
                    # independent, so this is the same grad reduce=True produced
                    g = torch.autograd.grad(tc.sum(), grad_wrt, retain_graph=(more or self.debug))[0]
                    gn = g.reshape(B, -1).norm(dim=-1).reshape(B, 1, 1)
                    gn_pre[name] = gn.max().item()
                    step = step + c * (g / (gn + 1e-8))

                apply_robot = bool(active_terms)

                if self.debug:
                    active_names = {n for n, _, _ in active_terms}
                    print(f"  [guide-diag] t={timestep} " + " ".join(
                        f"{nm}:|g|={gn_pre[nm]:.5f},on={nm in active_names}"
                        for nm in ('place', 'pred', 'retreat')))

            # robot DDIM step
            #   mpgd + correction: MPGD Eq.8 rescale of corrected x_0
            #   dps + correction: standard scheduler.step, then subtract the per-term grad sum
            if apply_robot and guidance_method == 'mpgd':
                alpha_bar_prev = self._alpha_bar_prev(scheduler, timestep, step_size, device)
                robot_x0_corr = grad_wrt.detach() - step
                robot_future = self._mpgd_rescale(
                    robot_x0_corr, robot_eps.detach(), alpha_bar_t, alpha_bar_prev,
                    eta=self.ddim_eta, generator=generator,
                )
            elif apply_robot and guidance_method == 'dps':
                robot_future_uncond = scheduler.step(
                    robot_eps.detach(), timestep, robot_future.detach(), eta=self.ddim_eta,
                ).prev_sample
                robot_future = robot_future_uncond - step
            else:
                robot_future = scheduler.step(
                    robot_eps.detach(), timestep, robot_future.detach(), eta=self.ddim_eta,
                ).prev_sample

            # object DDIM step. detach in case block_eps came from the grad-enabled Phase B
            block_future = scheduler.step(
                block_eps.detach(), timestep, block_future.detach(), eta=self.ddim_eta,
            ).prev_sample

        return robot_future.detach(), block_future.detach(), None if cost is None else cost.detach()
