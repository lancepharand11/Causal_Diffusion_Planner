import torch

from trajectory_planner.diffusion_core import (
    DiffusionPlannerBase,
    ModelConfig,
    TrainConfig,
    DiffusionTrainConfig,  # back-compat alias
)
from trajectory_planner.energy_functions import (
    tweedie_x0, guidance_cost, push_direction,
    bad_approach_indicator, already_placed_indicator, retreat_gate,
    build_sdf_robot_frame,
)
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
                            image = None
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

        scene_dict = model.encoder_scene(movable_positions, static_map, movable_map, box_mask)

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
                    target_pose, robot_pose, scene_dict,
                )

            robot_eps = robot_eps_full[:, To:]  # (B, Tp, robot_pose_dim)
            robot_future = scheduler.step(robot_eps, timestep, robot_future, eta=self.ddim_eta).prev_sample

        # # final clamp -> plant the exact anchor
        # robot_future = robot_future.clone()
        # robot_future[:, :1] = a_prev

        # update robot traj by guidance cost through Phase B -> post refinement
        if apply_guidance:
            is_push = (skill_token != 0)

            if is_push.any():
                robot_clean_window = torch.cat([robot_history_norm, robot_future], dim=1)
                object_future = self._denoise_object_full(
                    model, target_history_norm, robot_clean_window, skill_token,
                    goal_pose, target_pose, robot_pose, scene_dict, generator=generator,
                )
            else:
                # navigate only so skip Phase B entirely
                object_future = target_history_norm[:, -1:].expand(B, Tp, self.box_pose_dim).contiguous()

            ec = self.eval_cfg
            T_train = scheduler.config.num_train_timesteps
            refine_t = max(1, int(T_train * self.refine_t_frac))

            if is_push.any():
                # per-term step budgets
                # each term gets its own unit-norm step so a satisfied term can't drown an active one
                c_place = (ec.c_place if ec.c_place is not None else self.guidance_scale)
                c_pred = (ec.c_pred if ec.c_pred is not None else self.guidance_scale)
                c_coll_b = (ec.c_coll_b if ec.c_coll_b is not None else self.guidance_scale)
                c_coll_r = (ec.c_coll_r if ec.c_coll_r is not None else self.guidance_scale)
                c_retreat = (ec.c_retreat if ec.c_retreat is not None else self.guidance_scale)

                # ! lock push axis from geometry once per plan
                geom_delta = goal_pose[..., :2] - target_pose[..., :2]
                fixed_d_hat = (geom_delta / geom_delta.norm(dim=-1, keepdim=True).clamp(min=1e-7)).detach()

                # ! IMP: mode indicators + SDF computed ONCE per plan from observed state
                b_bad = bad_approach_indicator(
                    robot_pose, target_pose, goal_pose,
                    c_align=ec.c_align, c_head=ec.c_head,
                    r_g=ec.r_g, r_contact=ec.r_contact,
                )
                b_placed = already_placed_indicator(target_pose, goal_pose, r_placed=ec.r_placed)
                m_retreat = retreat_gate(b_bad, b_placed)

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

                for k in range(self.n_refine_steps):
                    robot_future = robot_future.detach().requires_grad_(True)
                    robot_clean_window = torch.cat([robot_history_norm, robot_future], dim=1)

                    # noise current obj estimate to moderate t
                    t_refine = torch.full((B,), refine_t, device=device, dtype=torch.long)
                    refine_noise = torch.randn_like(object_future)
                    obj_noised = scheduler.add_noise(object_future.detach(), refine_noise, t_refine)
                    obj_window = torch.cat([target_history_norm, obj_noised], dim=1)

                    # ! forward Phase B with grad -> gradient flows through robot_window conditioning
                    obj_eps_full = self._phase_forward(
                        model, "B", obj_window, t_refine, skill_token, goal_pose,
                        target_pose, robot_pose, scene_dict,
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

                    # robot is fully denoised at this point -> just unnorm + to world
                    robot_unnorm = self.normalizer.unnormalize(
                        {'robot_traj': robot_future})['robot_traj']
                    robot_world = CausalTrajDecoder.from_robot_frame_4d(
                        robot_unnorm,
                        robot_pose[:, None, :2],
                        robot_pose[:, None, 2],
                    )
                    robot_world_xy = robot_world[..., :2]

                    _, term_costs = guidance_cost(
                        target_traj_unnorm=obj_x0_world,
                        robot_traj_world_xy=robot_world_xy,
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
                        debug=self.debug,
                    )

                    # ! IMP: per-term active filtering
                    # each term checked individually against cost_tol. unit-norm grads normalized
                    # per-term would otherwise amplify a satisfied term's
                    # small noise into a grad step
                    active_terms = []
                    if is_push.any():
                        if term_costs['place'].item() >= ec.cost_tol:
                            active_terms.append(('place', term_costs['place'], c_place))
                        if term_costs['pred'].item() >= ec.cost_tol:
                            active_terms.append(('pred', term_costs['pred'], c_pred))
                        if term_costs['coll_b'].item() >= ec.cost_tol:
                            active_terms.append(('coll_b', term_costs['coll_b'], c_coll_b))
                    if term_costs['coll_r'].item() >= ec.cost_tol:
                        active_terms.append(('coll_r', term_costs['coll_r'], c_coll_r))
                    if term_costs['retreat'].item() >= ec.cost_tol:
                        active_terms.append(('retreat', term_costs['retreat'], c_retreat))

                    if not active_terms:
                        if self.debug:
                            print(f"  [guide-skip] iter={k} t={refine_t} "
                                  f"no term above cost_tol={ec.cost_tol} -> skip update")
                        robot_future = robot_future.detach()
                        continue

                    if self.debug:
                        self._print_per_term_grads(term_costs, robot_future, tag=f" iter={k}")

                        # debug stuff: where is the predicted endpoint along the push axis, and how fast is it moving?
                        with torch.no_grad():
                            e = obj_x0_world[:, -1] - goal_pose
                            diag_d_hat = fixed_d_hat
                            e_par = (e * diag_d_hat).sum(dim=-1)
                            e_norm = e.norm(dim=-1)
                            v_term = obj_x0_world[:, -1] - obj_x0_world[:, -2]
                            v_par = (v_term * diag_d_hat).sum(dim=-1)
                            print(f"  [push-diag] iter={k} t={refine_t} "
                                f"e_par={e_par[0].item():+.4f} (>0=overshoot) "
                                f"e_norm={e_norm[0].item():.4f} "
                                f"v_par={v_par[0].item():+.4f} (>0=fwd vel) "
                                f"d_hat=[{diag_d_hat[0, 0].item():+.3f}, {diag_d_hat[0, 1].item():+.3f}]")

                    # per-term unit-norm grad accumulation
                    # each term backprops separately so its contribution to the step is exactly its
                    # own budget c
                    step = torch.zeros_like(robot_future)
                    gn_pre = {}
                    for i, (name, tc, c) in enumerate(active_terms):
                        more = (i < len(active_terms) - 1)
                        g = torch.autograd.grad(
                            tc, robot_future, retain_graph=(more or self.debug),
                        )[0]
                        gn = g.reshape(B, -1).norm(dim=-1).reshape(B, 1, 1)
                        gn_pre[name] = gn.max().item()
                        step = step + c * (g / (gn + 1e-8))

                    if self.debug:
                        active_names = {n for n, _, _ in active_terms}
                        for nm, c in (('place', c_place),
                                      ('pred', c_pred),
                                      ('coll_b', c_coll_b),
                                      ('coll_r', c_coll_r),
                                      ('retreat', c_retreat)):
                            print(f"  [guide-diag-{nm}] iter={k} t={refine_t} "
                                  f"|g|_pre={gn_pre.get(nm, 0.0):.5f} "
                                  f"applied={nm in active_names} c={c}")

                    robot_future = robot_future.detach() - step

                # re-run Phase B with the refined robot trajectory
                robot_clean_window = torch.cat([robot_history_norm, robot_future.detach()], dim=1)
                object_future = self._denoise_object_full(
                    model, target_history_norm, robot_clean_window, skill_token,
                    goal_pose, target_pose, robot_pose, scene_dict, generator=generator,
                )

            return robot_future, object_future
        
        return robot_future, None
