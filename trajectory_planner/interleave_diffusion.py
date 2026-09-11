import math

import torch

from trajectory_planner.diffusion_core import (
    DiffusionPlannerBase,
    ModelConfig,
    TrainConfig,
    DiffusionTrainConfig,  # back-compat alias
)
from trajectory_planner.energy_functions import (
    guidance_cost, push_direction,
    bad_approach_indicator, already_placed_indicator, retreat_gate,
    build_sdf_robot_frame, dps_normalize_grad,
)
from trajectory_planner.eval_config import InterleaveEvalConfig
from trajectory_planner.planner_components.trajectory_decoder import CausalTrajDecoder

__all__ = [
    "InterleaveDiffusionPlanner",
    "InterleaveEvalConfig",
    "TrainConfig",
    "DiffusionTrainConfig"
]


class InterleaveDiffusionPlanner(DiffusionPlannerBase):
    """
    Interleaved two-phase causal diffusion planner.

    At each DDIM step, denoise the robot trajectory first (Phase A), then denoise the object
    trajectory (Phase B) conditioned on the robot's already-denoised state at this step.
    """
    EVAL_CONFIG_CLS = InterleaveEvalConfig
    USES_ROBOT_GATE = True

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

    @staticmethod
    def _alpha_bar_prev(scheduler, timestep, step_size, device):
        prev_t = timestep - step_size
        if prev_t >= 0:
            return scheduler.alphas_cumprod[prev_t].to(device)
        return scheduler.final_alpha_cumprod.to(device)

    @staticmethod
    def _reduce_object_risk(cost_nk: torch.Tensor,
                            mode: str = 'mean',
                            beta: float = 0.75) -> torch.Tensor:
        """
        Reduce a (N, K) cost matrix -> (N,) score per robot plan.
            mean: expected outcome under p(tau_O | tau_R_n)
            cvar: mean of the worst (1 - beta) fraction of the K samples
        """
        if mode == 'mean':
            return cost_nk.mean(dim=1)
        if mode == 'cvar':
            # k_tail clamps to >= 1 -> beta near 1 at small K degenerates to the max
            k_tail = max(1, math.ceil((1.0 - beta) * cost_nk.shape[1]))
            return cost_nk.topk(k_tail, dim=1).values.mean(dim=1)
        raise ValueError(f"risk_reduce must be 'mean' or 'cvar', got {mode!r}")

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
                            apply_guidance: bool = True,
                            guidance_method: str = None,
                            best_of_n: bool = False,
                            n_object_samples: int = 1,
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
            apply_guidance: if True, run goal-conditioned guidance through Phase B.
                            ! runs for every skill -> only the push terms are masked by
                            skill_token != 0, per-sample inside guidance_cost
            best_of_n: rank the B samples in this batch by guidance_cost and also return
                       the per-sample (B,) cost. Denoising stays UNGUIDED -> the cost only
                       scores the finished plan, it never steers it. Mutually exclusive
                       with apply_guidance. Phase B still runs (unguided) so the object
                       rollout the cost needs exists.
            n_object_samples: K. risk-aware best-of-N -> draw K object chains per robot plan
                       from p(tau_O | tau_R_n) and reduce their K costs with
                       eval_cfg.risk_reduce ('mean' or 'cvar'). The robot chain stays at
                       batch N, Phase B runs at N*K. K=1 is plain best-of-N, bit-exact.

        Returns: normalized -> robot_future (N, Tp, robot_pose_dim),
                 object_future (N*K, Tp, box_pose_dim) [row n*K + k]
                 plus the reduced per-plan cost (N,) when best_of_n.
                 K > 1 also leaves the raw (N, K) matrix on self.last_cost_matrix.
        """

        if best_of_n and apply_guidance:
            raise ValueError("best_of_n is the unguided path -> pass apply_guidance=False")

        device = self.device
        model = self.ema_model if use_ema else self.model
        B = robot_history_norm.shape[0]
        To, Tp = self.n_obs_steps, self.n_future_steps

        scheduler = self.noise_scheduler
        scheduler.set_timesteps(self.num_inference_steps, device=device)

        indep_t = self.model_cfg.indep_phase_t

        scene_dict = model.encoder_scene(movable_positions, static_map, movable_map, box_mask)

        # "risk-aware" best-of-N: N robot plans x K object chains
        N = B
        K = int(n_object_samples) if (skill_token != 0).any() else 1
        if K > 1 and not best_of_n:
            raise ValueError("n_object_samples > 1 is the best_of_n path -> pass best_of_n=True")

        robot_future = torch.randn((N, Tp, self.robot_pose_dim), device=device, generator=generator)
        # N*K independent object seeds -> the K chains of one plan diverge from their init noise
        object_future = torch.randn((N * K, Tp, self.box_pose_dim), device=device, generator=generator)

        # Phase B conditioning at N*K, built once. K = 1 is the og
        rep_k = (lambda x: x.repeat_interleave(K, dim=0)) if K > 1 else (lambda x: x)
        robot_hist_b = rep_k(robot_history_norm)
        target_hist_b = rep_k(target_history_norm)
        skill_token_b, goal_b = rep_k(skill_token), rep_k(goal_pose)
        target_b, robot_pose_b = rep_k(target_pose), rep_k(robot_pose)
        scene_dict_b = ({k: (rep_k(v) if torch.is_tensor(v) else v)
                         for k, v in scene_dict.items()} if K > 1 else scene_dict)

        # cost setup
        needs_cost = apply_guidance or best_of_n
        if needs_cost:
            ec = self.eval_cfg
            is_push = (skill_token != 0)

            if apply_guidance:
                if guidance_method is None:
                    guidance_method = getattr(ec, 'guidance_method', 'mpgd')
                assert guidance_method in ('mpgd', 'dps'), \
                    f"guidance_method must be 'mpgd' or 'dps', got {guidance_method!r}"

                T_train = scheduler.config.num_train_timesteps
                guidance_start_t = int(T_train * self.guidance_start_frac)

                if guidance_method == 'mpgd':
                    guidance_end_t = int(T_train * getattr(ec, 'guidance_end_frac', 0.0))
                else:
                    guidance_end_t = 0

                # step sizes (per-term)
                c_place = (ec.c_place if ec.c_place is not None else self.guidance_scale)
                c_pred = (ec.c_pred if ec.c_pred is not None else self.guidance_scale)
                c_coll_b = (ec.c_coll_b if ec.c_coll_b is not None else self.guidance_scale)
                c_coll_r = (ec.c_coll_r if ec.c_coll_r is not None else self.guidance_scale)
                c_retreat = (ec.c_retreat if ec.c_retreat is not None else self.guidance_scale)

            # ! lock push axis from current obs before the loop
            geom_delta = goal_pose[..., :2] - target_pose[..., :2]
            fixed_d_hat = (geom_delta / geom_delta.norm(dim=-1, keepdim=True).clamp(min=1e-7)).detach()

            # ! IMP: mode indicators + SDF computed ONCE per plan from current obs
            # robot_pose is (B, 3) [x, y, theta] in world frame
            b_bad = bad_approach_indicator(
                robot_pose, target_pose, goal_pose,
                c_align=ec.c_align, c_head=ec.c_head,
                r_g=ec.r_g, r_contact=ec.r_contact,
            )
            b_placed = already_placed_indicator(target_pose, goal_pose, r_placed=ec.r_placed)
            m_retreat = retreat_gate(b_bad, b_placed)

            # SDF over walls + previously-placed boxes (already baked into static_map[:, 0])
            sdf_field = build_sdf_robot_frame(
                static_occ=static_map[:, 0],
                goal_world=goal_pose,
                robot_pose=robot_pose,
                occ_size=self.model_cfg.map_size,
                local_map_width=ec.local_map_width,
                goal_exclusion_radius=ec.goal_exclusion_radius,
            )

            if self.debug:
                print(f"  [mode-diag] b_bad={b_bad[0].item():.3f} "
                      f"b_placed={b_placed[0].item():.3f} "
                      f"m_retreat={m_retreat[0].item():.3f}")

        step_size = scheduler.config.num_train_timesteps // self.num_inference_steps

        cost = None  # (B,)

        for t in scheduler.timesteps:
            timestep = int(t.item())
            t_batch = torch.full((B,), timestep, device=device, dtype=torch.long)

            # guidance window: active for t in [guidance_end_t, guidance_start_t)
            guide_now = (apply_guidance
                         and (timestep < guidance_start_t)
                         and (timestep >= guidance_end_t))

            alpha_bar_t = scheduler.alphas_cumprod[timestep].to(device)

            # method dictates Phase A grad mode and what we diff w.r.t
            #   -> mpgd: grad_wrt is detached robot_x0_var so Phase A no grad
            #   -> dps: grad_wrt is robot_future itself so Phase A WITH grad
            phase_a_with_grad = guide_now and apply_guidance and guidance_method == 'dps'

            if phase_a_with_grad:
                robot_future = robot_future.detach().requires_grad_(True)
                robot_window = torch.cat([robot_history_norm, robot_future], dim=1)
                robot_out_full = self._phase_forward(
                    model, "A", robot_window, t_batch, skill_token, goal_pose,
                    target_pose, robot_pose, scene_dict,
                )
                robot_out = robot_out_full[:, To:].float()
                if self.prediction_type == "epsilon":
                    robot_x0_hat = self.tweedie_x0(robot_future, robot_out, alpha_bar_t)
                elif self.prediction_type == "v_prediction":
                    robot_x0_hat = self.tweedie_x0(robot_future, None, alpha_bar_t, v_pred=robot_out)
            else:
                with torch.no_grad():
                    robot_window = torch.cat([robot_history_norm, robot_future], dim=1)
                    robot_out_full = self._phase_forward(
                        model, "A", robot_window, t_batch, skill_token, goal_pose,
                        target_pose, robot_pose, scene_dict,
                    )
                    robot_out = robot_out_full[:, To:].float()
                    if self.prediction_type == "epsilon":
                        robot_x0_hat = self.tweedie_x0(robot_future, robot_out, alpha_bar_t)
                    elif self.prediction_type == "v_prediction":
                        robot_x0_hat = self.tweedie_x0(robot_future, None, alpha_bar_t, v_pred=robot_out)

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

            # Phase B: with grad when guiding (both methods need it for obj -> robot backprop)
            # ! skip entirely for NavigateTo -> box is stationary so obj_eps is unused.
            # guidance still runs there, just with coll_r as the only live term
            obj_out = None
            obj_x0_hat = None
            if guide_now and is_push.any():
                robot_cond_window = torch.cat([robot_history_norm, phase_b_robot_cond], dim=1)
                obj_window = torch.cat([target_history_norm, object_future], dim=1)
                obj_out_full = self._phase_forward(
                    model, "B", obj_window, t_batch, skill_token, goal_pose,
                    target_pose, robot_pose, scene_dict,
                    robot_window=robot_cond_window,
                    robot_gate=self.robot_gate(t_batch),
                    robot_t=t_batch if indep_t else None,
                )
                obj_out = obj_out_full[:, To:].float()
                if self.prediction_type == "epsilon":
                    obj_x0_hat = self.tweedie_x0(object_future, obj_out, alpha_bar_t)
                elif self.prediction_type == "v_prediction":
                    obj_x0_hat = self.tweedie_x0(object_future, None, alpha_bar_t, v_pred=obj_out)
            elif needs_cost and is_push.any():
                # outside the guidance window -> keep denoising the object so the first
                # guided step sees a formed obj_x0_hat instead of noise.
                # under best_of_n this is the ONLY object path -> it runs every step and
                # produces the rollout the ranking cost scores
                with torch.no_grad():
                    # the K rows of plan n share its robot x0 and keep their own object chain
                    t_batch_b = torch.full((N * K,), timestep, device=device, dtype=torch.long)
                    robot_cond_window = torch.cat([robot_hist_b, rep_k(robot_x0_hat)], dim=1)
                    obj_window = torch.cat([target_hist_b, object_future], dim=1)
                    obj_out_full = self._phase_forward(
                        model, "B", obj_window, t_batch_b, skill_token_b, goal_b,
                        target_b, robot_pose_b, scene_dict_b,
                        robot_window=robot_cond_window,
                        robot_gate=self.robot_gate(t_batch_b),
                        robot_t=t_batch_b if indep_t else None,
                    )
                    obj_out = obj_out_full[:, To:].float()

            apply_robot = False
            step = None  # correction tensor, populated when guide_now fires

            if guide_now:
                # decode obj prediction -> world frame for cost
                if is_push.any():
                    obj_x0_unnorm = self.normalizer.unnormalize(
                        {'target_traj': obj_x0_hat})['target_traj']
                    obj_x0_world = CausalTrajDecoder.from_robot_frame(
                        obj_x0_unnorm,
                        robot_pose[:, None, :2],
                        robot_pose[:, None, 2],
                    )
                else:
                    # navigateTo so box doesn't move
                    obj_x0_world = target_pose[:, None, :].expand(B, Tp, self.box_pose_dim)

                # robot_for_cost depends on method (mpgd: x0_var, dps: x0_hat)
                robot_x0_unnorm = self.normalizer.unnormalize(
                    {'robot_traj': robot_for_cost})['robot_traj']
                robot_x0_world = CausalTrajDecoder.from_robot_frame_4d(
                    robot_x0_unnorm,
                    robot_pose[:, None, :2],
                    robot_pose[:, None, 2],
                )
                robot_x0_world_xy = robot_x0_world[..., :2]

                cost, term_costs = guidance_cost(
                    target_traj_unnorm=obj_x0_world,
                    robot_traj_world_xy=robot_x0_world_xy,
                    goal_unnorm=goal_pose,
                    target_current_unnorm=target_pose,
                    robot_pose=robot_pose,
                    m_retreat=m_retreat,
                    is_push=is_push,
                    occ_size=self.model_cfg.map_size,
                    local_map_width=ec.local_map_width,
                    d_margin=ec.d_margin,
                    r_g=ec.r_g,
                    alpha=ec.alpha,
                    w_under=ec.w_under,
                    delta=ec.delta,
                    omega_c=ec.omega_c,
                    r_clear=ec.r_clear,
                    sdf_field=sdf_field,
                    d_hat_override=fixed_d_hat,
                    reduce=False,  # (B,) per sample so the caller can rank plans
                    debug=self.debug,
                )

                # filter any terms below a tol and assume its noise
                # -> seems to improve traj smoothness
                # terms are (B,) now -> .mean() is B-invariant and matches .item() at B=1.
                # the constant cancels in the per-sample unit-norm below, so step is unchanged
                active_terms = []
                if is_push.any():
                    if term_costs['place'].mean().item() >= ec.cost_tol: active_terms.append(('place', term_costs['place'].mean(), c_place))
                    if term_costs['pred'].mean().item() >= ec.cost_tol: active_terms.append(('pred', term_costs['pred'].mean(), c_pred))
                    if term_costs['coll_b'].mean().item() >= ec.cost_tol: active_terms.append(('coll_b', term_costs['coll_b'].mean(), c_coll_b))
                if term_costs['coll_r'].mean().item() >= ec.cost_tol: active_terms.append(('coll_r', term_costs['coll_r'].mean(), c_coll_r))
                if term_costs['retreat'].mean().item() >= ec.cost_tol: active_terms.append(('retreat', term_costs['retreat'].mean(), c_retreat))

                step = torch.zeros_like(grad_wrt)
                gn_pre = {n: 0.0 for n in ('place', 'pred', 'coll_b', 'coll_r', 'retreat')}

                # per-term grads
                for i, (name, tc, c) in enumerate(active_terms):
                    more = (i < len(active_terms) - 1)
                    g = torch.autograd.grad(
                        tc, grad_wrt,
                        retain_graph=(more or self.debug),
                    )[0]
                    gn = g.reshape(B, -1).norm(dim=-1).reshape(B, 1, 1)
                    gn_pre[name] = gn.max().item()
                    step = step + c * (g / (gn + 1e-8))

                apply_robot = bool(active_terms)

                if self.debug:
                    self._print_per_term_grads(term_costs, grad_wrt,
                                               tag=f" t={timestep}")
                    with torch.no_grad():
                        e = obj_x0_world[:, -1] - goal_pose
                        e_par = (e * fixed_d_hat).sum(dim=-1)
                        e_norm = e.norm(dim=-1)
                        v_term = obj_x0_world[:, -1] - obj_x0_world[:, -2]
                        v_par = (v_term * fixed_d_hat).sum(dim=-1)
                        active_names = {n for n, _, _ in active_terms}
                        print(f"  [push-diag] t={timestep} "
                              f"e_par={e_par[0].item():+.4f} (>0=overshoot) "
                              f"e_norm={e_norm[0].item():.4f} "
                              f"v_par={v_par[0].item():+.4f} (>0=fwd vel) "
                              f"d_hat=[{fixed_d_hat[0, 0].item():+.3f}, {fixed_d_hat[0, 1].item():+.3f}]")
                        for nm, c in (('place',   c_place),
                                       ('pred',    c_pred),
                                       ('coll_b',  c_coll_b),
                                       ('coll_r',  c_coll_r),
                                       ('retreat', c_retreat)):
                            print(f"  [guide-diag-{nm:<7}] t={timestep} "
                                  f"|g|_pre={gn_pre[nm]:.5f} "
                                  f"applied={nm in active_names} c={c}")

            # robot DDIM step
            #   mpgd + correction: MPGD Eq.8 rescale of corrected x_0
            #   dps + correction: standard scheduler.step on x_t, then subtract the per-term grad sum from x_{t-1}
            # ! mpgd is unavailable under v_prediction -> _mpgd_rescale assumes an eps model
            if apply_robot and guidance_method == 'mpgd':
                if self.prediction_type != "epsilon":
                    raise NotImplementedError(
                        "mpgd needs _mpgd_rescale, which assumes prediction_type='epsilon'. "
                        "Use guidance_method='dps'.")
                alpha_bar_prev = self._alpha_bar_prev(scheduler, timestep, step_size, device)
                robot_x0_corr = grad_wrt.detach() - step
                robot_future = self._mpgd_rescale(
                    robot_x0_corr, robot_out, alpha_bar_t, alpha_bar_prev,
                    eta=self.ddim_eta, generator=generator,
                )
            elif apply_robot and guidance_method == 'dps':
                robot_future_uncond = scheduler.step(
                    robot_out.detach(), timestep, robot_future.detach(), eta=self.ddim_eta,
                ).prev_sample
                robot_future = robot_future_uncond - step
            else:
                robot_future = scheduler.step(
                    robot_out, timestep, robot_future, eta=self.ddim_eta,
                ).prev_sample

            # object DDIM step
            # detach in case obj_out came from the grad-enabled Phase B
            # obj_out is None when Phase B was skipped (NavigateTo) -> no DDIM step
            if needs_cost and obj_out is not None:
                object_future = scheduler.step(
                    obj_out.detach(), timestep, object_future, eta=self.ddim_eta,
                ).prev_sample

        if needs_cost:
            # ! NavigateTo: box is stationary so clamp obj prediction to last observed pose
            nav_mask = (skill_token == 0)
            if nav_mask.any():
                last_obj = target_hist_b[:, -1:].expand(N * K, Tp, self.box_pose_dim).contiguous()
                object_future = torch.where(rep_k(nav_mask)[:, None, None], last_obj, object_future)
            
            if best_of_n:
                plan_cost = self.score_plans(
                    rep_k(robot_future), object_future,
                    target_pose=target_b, goal_pose=goal_b, robot_pose=robot_pose_b,
                    skill_token=skill_token_b, static_map=rep_k(static_map),
                    sdf_field=rep_k(sdf_field), m_retreat=rep_k(m_retreat),
                    fixed_d_hat=rep_k(fixed_d_hat),
                )
                if K > 1:
                    self.last_cost_matrix = plan_cost.view(N, K)
                    plan_cost = self._reduce_object_risk(
                        self.last_cost_matrix,
                        mode=getattr(self.eval_cfg, 'risk_reduce', 'mean'),
                        beta=getattr(self.eval_cfg, 'cvar_beta', 0.75),
                    )
                else:
                    self.last_cost_matrix = None
                return robot_future, object_future, plan_cost
            
            return robot_future, object_future

        return robot_future, None
