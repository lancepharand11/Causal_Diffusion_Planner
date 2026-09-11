import math
from dataclasses import dataclass
from typing import Optional

import torch

from trajectory_planner.eval_config import InterleaveEvalConfig
from trajectory_planner.energy_functions import (
    guidance_cost, bad_approach_indicator, already_placed_indicator,
    retreat_gate, build_sdf_robot_frame,
)
from trajectory_planner.interleave_diffusion import InterleaveDiffusionPlanner
from trajectory_planner.planner_components.trajectory_decoder import CausalTrajDecoder

__all__ = [
    "InterleaveMCGuide",
    "InterleaveMCGuideEvalConfig",
]

TERM_NAMES = ('place', 'pred', 'coll_b', 'coll_r', 'retreat')


@dataclass
class InterleaveMCGuideEvalConfig(InterleaveEvalConfig):
    # K: re-noised object evaluations per guided step
    n_cost_samples: int = 8

    # Boltzmann temperature on C
    #  'fixed' -> lambda is used as-is, so grad F is literally the log-partition gradient
    #  'adaptive' -> lambda_eff = lambda * (C_max - C_min) per sample (seems to be better)
    boltzmann_lambda_mode: str = 'adaptive'
    boltzmann_lambda: float = 0.4
    # use the tuned per-term c_* as relative weights inside the C
    boltzmann_use_term_weights: bool = True

    # object renoise fixed lvl. To renoise the object to current diffusion t, set this to 0
    obj_eval_t_frac: Optional[float] = 0.4


class InterleaveMCGuide(InterleaveDiffusionPlanner):
    """
    Interleave planner where guidance descends a Boltzmann average over K object draws
    """
    EVAL_CONFIG_CLS = InterleaveMCGuideEvalConfig
    USES_ROBOT_GATE = True  # NOTE: dont change this, just a general flag whether the model uses this


    # *** helpers ***
    def _obj_to_world(self, obj_x0_norm, robot_pose):
        """Normalized robot-frame object trajectory -> unnormalized world xy."""
        return CausalTrajDecoder.from_robot_frame(
            self.normalizer.unnormalize({'target_traj': obj_x0_norm})['target_traj'],
            robot_pose[:, None, :2], robot_pose[:, None, 2],
        )


    @staticmethod
    def _boltzmann_weights(cost_bk: torch.Tensor, mode: str, lam: float):
        """
        (B, K) costs
        
        returns:
            - (B, K) weights 
            - (B,) energy
        """
        # shift so min is 0, translation invariant so doesnt matter
        c_min = cost_bk.min(dim=1, keepdim=True).values
        c = cost_bk - c_min
        
        if mode == 'adaptive':
            scale = lam * c.max(dim=1, keepdim=True).values
            lam_eff = torch.where(scale > 1e-12, scale, torch.ones_like(scale))
        elif mode == 'fixed':
            lam_eff = torch.full_like(c, float(lam))
        else:
            raise ValueError(f"boltzmann_lambda_mode must be 'fixed' or 'adaptive', got {mode!r}")

        logits = -c / lam_eff
        w = torch.softmax(logits, dim=1)
        # NOTE: scale by lambda so grad becomes a softmax 
        # means if theres a very bad sample, softmax weighting doesnt shrink it whereas a mean would  
        F = c_min[:, 0] - lam_eff[:, 0] * (torch.logsumexp(logits, dim=1) - math.log(cost_bk.shape[1]))
        return w, F


    # *** inference ***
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
                            apply_guidance: bool = True,
                            guidance_method: str = None,
                            best_of_n: bool = False,
                            n_object_samples: int = 1,
                            ):
        if best_of_n and apply_guidance:
            raise ValueError("best_of_n is the unguided path -> pass apply_guidance=False")
        
        if int(n_object_samples) != 1:
            raise NotImplementedError(
                "K here is the guidance ensemble (eval_cfg.n_cost_samples); the risk-aware "
                "best-of-N object axis is not wired in this variant")

        device = self.device
        model = self.ema_model if use_ema else self.model
        B = robot_history_norm.shape[0]
        To, Tp = self.n_obs_steps, self.n_future_steps
        ec = self.eval_cfg

        scheduler = self.noise_scheduler
        scheduler.set_timesteps(self.num_inference_steps, device=device)
        step_size = scheduler.config.num_train_timesteps // self.num_inference_steps
        T_train = scheduler.config.num_train_timesteps

        # similar to DF-style training -> phase B was trained with phase A's timestep in adaLN
        indep_t = self.model_cfg.indep_phase_t

        scene_dict = model.encoder_scene(movable_positions, static_map, movable_map, box_mask)

        robot_future = torch.randn((B, Tp, self.robot_pose_dim), device=device, generator=generator)
        object_future = torch.randn((B, Tp, self.box_pose_dim), device=device, generator=generator)

        is_push = (skill_token != 0)
        needs_cost = apply_guidance or best_of_n

        # dont need the K renoising if its not a push
        K = int(ec.n_cost_samples) if (apply_guidance and is_push.any()) else 1

        if needs_cost:
            if apply_guidance:
                if guidance_method is None:
                    guidance_method = getattr(ec, 'guidance_method', 'dps')
                assert guidance_method in ('mpgd', 'dps'), \
                    f"guidance_method must be 'mpgd' or 'dps', got {guidance_method!r}"

                guidance_start_t = int(T_train * self.guidance_start_frac)
                # MPGD-only: stop early so eps_theta can clean up off-manifold drift
                guidance_end_t = (int(T_train * getattr(ec, 'guidance_end_frac', 0.0))
                                  if guidance_method == 'mpgd' else 0)
                
                _pin_frac = ec.obj_eval_t_frac
                t_eval_pin = (None if (_pin_frac is None or float(_pin_frac) <= 0.0)
                              else int(T_train * float(_pin_frac)))
                
                if not indep_t and t_eval_pin is not None:
                    print("[warn] the object eval level is pinned away from the robot's but "
                          "model_cfg.indep_phase_t=False -> phase B is queried off its training "
                          "distribution. Retrain with independent phase timesteps, or set "
                          "obj_eval_t_frac<=0 to track the chain.")

                c_step = {n: (getattr(ec, f'c_{n}') if getattr(ec, f'c_{n}') is not None
                              else self.guidance_scale) for n in TERM_NAMES}

            # ! lock push axis + mode indicators + SDF ONCE per plan from the current obs
            geom_delta = goal_pose[..., :2] - target_pose[..., :2]
            fixed_d_hat = (geom_delta / geom_delta.norm(dim=-1, keepdim=True).clamp(min=1e-7)).detach()

            b_bad = bad_approach_indicator(
                robot_pose, target_pose, goal_pose,
                c_align=ec.c_align, c_head=ec.c_head, r_g=ec.r_g, r_contact=ec.r_contact,
            )
            b_placed = already_placed_indicator(target_pose, goal_pose, r_placed=ec.r_placed)
            m_retreat = retreat_gate(b_bad, b_placed)

            sdf_field = build_sdf_robot_frame(
                static_occ=static_map[:, 0], goal_world=goal_pose, robot_pose=robot_pose,
                occ_size=self.model_cfg.map_size, local_map_width=ec.local_map_width,
                goal_exclusion_radius=ec.goal_exclusion_radius,
            )

            # K repeats for Phase B pass
            rep = (lambda x: x.repeat_interleave(K, dim=0)) if K > 1 else (lambda x: x)
            robot_hist_k, target_hist_k = rep(robot_history_norm), rep(target_history_norm)
            skill_k, goal_k = rep(skill_token), rep(goal_pose)
            target_k, robot_pose_k = rep(target_pose), rep(robot_pose)
            is_push_k, m_retreat_k = rep(is_push), rep(m_retreat)
            sdf_k, d_hat_k = rep(sdf_field), rep(fixed_d_hat)
            scene_k = ({k: (rep(v) if torch.is_tensor(v) else v) for k, v in scene_dict.items()}
                       if K > 1 else scene_dict)

            if self.debug:
                print(f"  [mode-diag] b_bad={b_bad[0].item():.3f} "
                      f"b_placed={b_placed[0].item():.3f} m_retreat={m_retreat[0].item():.3f}")

        for t in scheduler.timesteps:
            timestep = int(t.item())
            t_batch = torch.full((B,), timestep, device=device, dtype=torch.long)
            alpha_bar_t = scheduler.alphas_cumprod[timestep].to(device)

            guide_now = (apply_guidance
                         and (timestep < guidance_start_t)
                         and (timestep >= guidance_end_t))

            phase_a_with_grad = guide_now and guidance_method == 'dps'
            if phase_a_with_grad:
                robot_future = robot_future.detach().requires_grad_(True)
            with torch.enable_grad() if phase_a_with_grad else torch.no_grad():
                robot_out = self._phase_forward(
                    model, "A", torch.cat([robot_history_norm, robot_future], dim=1),
                    t_batch, skill_token, goal_pose, target_pose, robot_pose, scene_dict,
                )[:, To:].float()
                # NOTE: method knows which pred type is being used so just pass both
                robot_x0_hat = self.tweedie_x0(robot_future, robot_out, alpha_bar_t,
                                               v_pred=robot_out)

            if guide_now and guidance_method == 'mpgd':
                robot_x0_var = robot_x0_hat.detach().requires_grad_(True)
                grad_wrt, robot_for_cost = robot_x0_var, robot_x0_var
            elif guide_now:  # dps
                grad_wrt, robot_for_cost = robot_future, robot_x0_hat
            else:
                grad_wrt, robot_for_cost = None, robot_x0_hat

            obj_out, obj_x0_chain = None, None
            if needs_cost and is_push.any():
                with torch.no_grad():
                    obj_out = self._phase_forward(
                        model, "B", torch.cat([target_history_norm, object_future], dim=1),
                        t_batch, skill_token, goal_pose, target_pose, robot_pose, scene_dict,
                        robot_window=torch.cat([robot_history_norm, robot_for_cost.detach()], dim=1),
                        robot_gate=self.robot_gate(t_batch),
                        robot_t=t_batch if indep_t else None,
                    )[:, To:].float()
                    obj_x0_chain = self.tweedie_x0(object_future, obj_out, alpha_bar_t,
                                                   v_pred=obj_out)


            # new: renoise the obj to a timestep
            step, apply_robot = None, False
            if guide_now:
                t_eval = timestep if t_eval_pin is None else t_eval_pin
                
                # clamp: just in case
                t_eval = min(t_eval, T_train - 1)
                abar_eval = scheduler.alphas_cumprod[t_eval].to(device)

                if is_push.any():
                    # re-noise the chain's clean estimate -> K draws around it at t_eval
                    x0_rep = rep(obj_x0_chain).detach()
                    z = torch.randn(x0_rep.shape, device=device, dtype=x0_rep.dtype,
                                    generator=generator)
                    obj_eval_state = abar_eval.sqrt() * x0_rep + (1.0 - abar_eval).sqrt() * z

                    t_eval_k = torch.full((B * K,), t_eval, device=device, dtype=torch.long)
                    t_batch_k = torch.full((B * K,), timestep, device=device, dtype=torch.long)
                    obj_out_k = self._phase_forward(
                        model, "B", torch.cat([target_hist_k, obj_eval_state], dim=1),
                        t_eval_k, skill_k, goal_k, target_k, robot_pose_k, scene_k,
                        robot_window=torch.cat([robot_hist_k, rep(robot_for_cost)], dim=1),
                        robot_gate=self.robot_gate(t_batch_k),
                        robot_t=t_batch_k if indep_t else None,
                    )[:, To:].float()
                    obj_x0_k = self.tweedie_x0(obj_eval_state, obj_out_k, abar_eval,
                                               v_pred=obj_out_k)

                    obj_world_k = self._obj_to_world(obj_x0_k, robot_pose_k)
                else:
                    # navigateTo so box doesn't move
                    obj_world_k = (target_k[:, None, :self.box_pose_dim]
                                   .expand(B * K, Tp, self.box_pose_dim))

                robot_x0_world = CausalTrajDecoder.from_robot_frame_4d(
                    self.normalizer.unnormalize({'robot_traj': rep(robot_for_cost)})['robot_traj'],
                    robot_pose_k[:, None, :2], robot_pose_k[:, None, 2],
                )

                cost_k, term_k = guidance_cost(
                    target_traj_unnorm=obj_world_k,
                    robot_traj_world_xy=robot_x0_world[..., :2],
                    goal_unnorm=goal_k, target_current_unnorm=target_k, robot_pose=robot_pose_k,
                    m_retreat=m_retreat_k, is_push=is_push_k,
                    occ_size=self.model_cfg.map_size, local_map_width=ec.local_map_width,
                    d_margin=ec.d_margin, r_g=ec.r_g, alpha=ec.alpha, w_under=ec.w_under,
                    delta=ec.delta, omega_c=ec.omega_c, r_clear=ec.r_clear,
                    sdf_field=sdf_k, d_hat_override=d_hat_k, reduce=False, debug=False,
                )

                # likelihood for the K samples
                if ec.boltzmann_use_term_weights:
                    # uses tuned c_i from config
                    total_k = sum(c_step[n] * term_k[n] for n in TERM_NAMES)
                else:
                    total_k = cost_k
                
                with torch.no_grad():
                    w, F = self._boltzmann_weights(total_k.view(B, K), ec.boltzmann_lambda_mode, ec.boltzmann_lambda)

                # E_w[C_term] per term. NOTE: sum_n c_n * grad(exp_terms[n]) would be exactly
                # grad F, but each gradient is unit-normalized below (Eq. 3), so the applied
                # step is NOT grad F -- it is the per-term scheme evaluated on expected costs.
                # Each piece is still in cost units so the shared cost_tol gate keeps meaning.
                # coll_r / retreat are constant across k -> their average is themselves
                exp_terms = {n: (w * term_k[n].view(B, K)).sum(dim=1) for n in TERM_NAMES}

                active_terms = []
                if is_push.any():
                    for n in ('place', 'pred', 'coll_b'):
                        if exp_terms[n].mean().item() >= ec.cost_tol:
                            active_terms.append((n, exp_terms[n].mean(), c_step[n]))
                for n in ('coll_r', 'retreat'):
                    if exp_terms[n].mean().item() >= ec.cost_tol:
                        active_terms.append((n, exp_terms[n].mean(), c_step[n]))

                step = torch.zeros_like(grad_wrt)
                gn_pre = {n: 0.0 for n in TERM_NAMES}
                for i, (name, tc, c) in enumerate(active_terms):
                    g = torch.autograd.grad(
                        tc, grad_wrt, retain_graph=(i < len(active_terms) - 1))[0]
                    gn = g.reshape(B, -1).norm(dim=-1).reshape(B, 1, 1)
                    gn_pre[name] = gn.max().item()
                    step = step + c * (g / (gn + 1e-8))

                apply_robot = bool(active_terms)

                if self.debug:
                    # claude
                    cost_bk = total_k.view(B, K).detach()
                    ess = 1.0 / (w ** 2).sum(dim=1).clamp(min=1e-12)
                    spread = (cost_bk.max(dim=1).values - cost_bk.min(dim=1).values)
                    # ! the ESS flags only bite under 'fixed'. adaptive pins the max logit at
                    #   -1/lam, so its ESS barely moves whatever the costs do -> spread is the
                    #   only informative number there
                    flag = ''
                    if spread.mean().item() < 1e-9:
                        flag = '  <-- DEGENERATE: draws identical, raise obj_eval_t_frac'
                    elif ec.boltzmann_lambda_mode == 'fixed':
                        if ess.mean().item() > 0.9 * K:
                            flag = '  <-- weights ~uniform, F==mean, lower boltzmann_lambda'
                        elif ess.mean().item() < 1.5:
                            flag = '  <-- one draw dominates, F==min, raise boltzmann_lambda'
                    print(f"  [ens] t={timestep} t_eval={t_eval} K={K} "
                          f"C_min={cost_bk.min().item():.6f} C_max={cost_bk.max().item():.6f} "
                          f"spread={spread.mean().item():.3e} "
                          f"F={F.mean().item():.6f} ESS={ess.mean().item():.2f}/{K}{flag}")
                    active_names = {n for n, _, _ in active_terms}
                    for n in TERM_NAMES:
                        print(f"  [guide-diag-{n:<7}] t={timestep} "
                              f"E[C]={exp_terms[n].mean().item():.5f} "
                              f"|g|_pre={gn_pre[n]:.5f} applied={n in active_names} c={c_step[n]}")

                    # ! place is NON-MONOTONE in the miss distance (phi zeroes it past r_g and
                    #   the product humps at r_g/2), so E[C] cannot show progress. the miss is
                    #   the readable metric. miss_ens >> miss_chain means the re-noise level is
                    #   under-committing box motion -> the miss is an artifact of the pin
                    if is_push.any():
                        with torch.no_grad():
                            chain_world = self._obj_to_world(obj_x0_chain, robot_pose)
                            e_chain = chain_world[:, -1] - goal_pose
                            miss_chain = e_chain.norm(dim=-1)
                            e_par = (e_chain * fixed_d_hat).sum(dim=-1)
                            phi_chain = (1.0 - miss_chain / ec.r_g).clamp(min=0.0)
                            miss_k = (obj_world_k[:, -1] - goal_k).norm(dim=-1).view(B, K)
                        print(f"  [push-diag] t={timestep} "
                              f"miss_chain={miss_chain.mean().item():.4f} "
                              f"miss_ens={miss_k.mean().item():.4f}"
                              f"(min {miss_k.min().item():.4f} max {miss_k.max().item():.4f}) "
                              f"e_par={e_par.mean().item():+.4f} (>0=overshoot) "
                              f"phi={phi_chain.mean().item():.3f}"
                              f"{'  <-- place DEAD (phi=0)' if phi_chain.max().item() <= 0 else ''}")

            # robot step
            if apply_robot and guidance_method == 'mpgd':
                if self.prediction_type != "epsilon":
                    raise NotImplementedError(
                        "mpgd needs _mpgd_rescale, which assumes prediction_type='epsilon'. "
                        "Use guidance_method='dps'.")
                alpha_bar_prev = self._alpha_bar_prev(scheduler, timestep, step_size, device)
                robot_future = self._mpgd_rescale(
                    grad_wrt.detach() - step, robot_out, alpha_bar_t, alpha_bar_prev,
                    eta=self.ddim_eta, generator=generator,
                )
            else:
                robot_prev = robot_future.detach()
                robot_uncond = scheduler.step(
                    robot_out.detach(), timestep, robot_prev, eta=self.ddim_eta,
                ).prev_sample
                if apply_robot:  # dps
                    robot_future = robot_uncond - step
                    if self.debug:
                        # per-term unit-norm pins |step| near sum(c_*) whatever the costs are.
                        # >> 1 means guidance is dragging the plan off-manifold every step,
                        # << 1 means it is a rounding error on the denoising update
                        d_ddim = (robot_uncond - robot_prev).reshape(B, -1).norm(dim=-1)
                        d_step = step.detach().reshape(B, -1).norm(dim=-1)
                        print(f"  [step-diag] t={timestep} "
                              f"|step|={d_step.mean().item():.4f} "
                              f"|ddim|={d_ddim.mean().item():.4f} "
                              f"ratio={(d_step / d_ddim.clamp(min=1e-9)).mean().item():.2f}")
                else:
                    robot_future = robot_uncond

            # object step, unchanged. K sample doesnt affect it and is for guidance only
            if obj_out is not None:
                object_future = scheduler.step(
                    obj_out, timestep, object_future, eta=self.ddim_eta,
                ).prev_sample

        if needs_cost:
            # ! NavigateTo: box is stationary so clamp obj prediction to last observed pose
            nav_mask = (skill_token == 0)
            
            if nav_mask.any():
                last_obj = target_history_norm[:, -1:].expand(B, Tp, self.box_pose_dim).contiguous()
                object_future = torch.where(nav_mask[:, None, None], last_obj, object_future)
            
            if best_of_n:
                plan_cost = self.score_plans(
                    robot_future, object_future,
                    target_pose=target_pose, goal_pose=goal_pose, robot_pose=robot_pose,
                    skill_token=skill_token, static_map=static_map,
                    sdf_field=sdf_field, m_retreat=m_retreat, fixed_d_hat=fixed_d_hat,
                )
                return robot_future, object_future, plan_cost
            
            return robot_future, object_future

        return robot_future, None
