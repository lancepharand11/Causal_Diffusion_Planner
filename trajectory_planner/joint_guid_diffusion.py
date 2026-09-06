import torch
from dataclasses import dataclass
from typing import Optional

from trajectory_planner.diffusion_core import (
    ModelConfig,
    TrainConfig,
    DiffusionTrainConfig,  # back-compat alias
)
from trajectory_planner.joint_diffusion import JointDiffusionPlanner
from trajectory_planner.eval_config import EvalConfig
from trajectory_planner.energy_functions import (
    guidance_cost,
    bad_approach_indicator, already_placed_indicator, retreat_gate,
    build_sdf_robot_frame,
)
from trajectory_planner.planner_components.trajectory_decoder import CausalTrajDecoder

__all__ = [
    "JointGuidedDiffusionPlanner",
    "JointGuidedEvalConfig",
    "EvalConfig",
    "TrainConfig",
    "DiffusionTrainConfig",
]


@dataclass
class JointGuidedEvalConfig(EvalConfig):
    """
    Inference knobs for the Joint + guidance ablation.

    Mirrors InterleaveEvalConfig's per-term weights and the low-t guidance
    window. DPS-only: in the joint model x_hat^R_0 is not a model input to the
    box head, so MPGD's "treat x_hat_0 as a free variable" trick gives a zero
    gradient through the network. DPS (grad w.r.t. tau^R_t through
    forward_joint) is the analog and is exactly the cross-covariance Jacobian
    analyzed in App. unguide_joint of the paper.
    """
    guidance_start_frac: float = 0.14

    c_place: Optional[float] = 0.1
    c_pred: Optional[float] = 0.05
    c_coll_b: Optional[float] = 0.2
    c_coll_r: Optional[float] = 0.2
    c_retreat: Optional[float] = 0.2

    local_map_width: float = 1.0
    goal_exclusion_radius: float = 0.1
    d_margin: float = 0.0
    omega_c: float = 3.0

    r_g: float = 0.2
    alpha: float = 10.0
    w_under: float = 0.2
    delta: float = 0.1

    c_align: float = 0.866
    c_head: float = 0.866
    r_contact: float = 0.2
    r_placed: float = 0.02 + 0.01

    r_clear: float = 0.2


class JointGuidedDiffusionPlanner(JointDiffusionPlanner):
    """
    Joint diffusion planner with DPS-style guidance
    """
    EVAL_CONFIG_CLS = JointGuidedEvalConfig

    def __init__(self,
                 model_cfg: ModelConfig,
                 eval_cfg: JointGuidedEvalConfig,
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

    def _forward_joint(self, model, robot_window, obj_window, t_batch, skill_token,
                       goal_pose, target_pose, robot_pose, movable_positions,
                       static_map, movable_map, box_mask):
        """Thin wrapper that routes through model(joint=True, ...) under autocast."""
        with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype):
            return model(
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
                            ):
        """
        Joint DDIM with DPS-style guidance

        returns: normalized robot_future (B, Tp, robot_pose_dim),
                 normalized object_future (B, Tp, box_pose_dim)
        """
        device = self.device
        model = self.ema_model if use_ema else self.model
        B = robot_history_norm.shape[0]
        To, Tp = self.n_obs_steps, self.n_future_steps

        scheduler = self.noise_scheduler
        scheduler.set_timesteps(self.num_inference_steps, device=device)

        robot_future = torch.randn((B, Tp, self.robot_pose_dim), device=device, generator=generator)
        obj_future = torch.randn((B, Tp, self.box_pose_dim), device=device, generator=generator)

        # guidance setup
        if apply_guidance:
            ec = self.eval_cfg
            T_train = scheduler.config.num_train_timesteps
            guidance_start_t = int(T_train * self.guidance_start_frac)

            is_push = (skill_token != 0)

            c_place = (ec.c_place if ec.c_place is not None else self.guidance_scale)
            c_pred = (ec.c_pred if ec.c_pred is not None else self.guidance_scale)
            c_coll_b = (ec.c_coll_b if ec.c_coll_b is not None else self.guidance_scale)
            c_coll_r = (ec.c_coll_r if ec.c_coll_r is not None else self.guidance_scale)
            c_retreat = (ec.c_retreat if ec.c_retreat is not None else self.guidance_scale)

            # ! lock push axis from current obs before the loop
            geom_delta = goal_pose[..., :2] - target_pose[..., :2]
            fixed_d_hat = (geom_delta / geom_delta.norm(dim=-1, keepdim=True).clamp(min=1e-7)).detach()

            # ! IMP: mode indicators + SDF computed ONCE per plan from current obs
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

        for t in scheduler.timesteps:
            timestep = int(t.item())
            t_batch = torch.full((B,), timestep, device=device, dtype=torch.long)

            guide_now = apply_guidance and (timestep < guidance_start_t)

            alpha_bar_t = scheduler.alphas_cumprod[timestep].to(device)

            if guide_now:
                # grad-enabled joint forward -> single pass producing both eps
                # differentiate w.r.t robot future
                # obj_future is detached
                robot_future = robot_future.detach().requires_grad_(True)
                obj_future_detached = obj_future.detach()

                robot_window = torch.cat([robot_history_norm, robot_future], dim=1)
                obj_window = torch.cat([target_history_norm, obj_future_detached], dim=1)

                robot_eps_full, obj_eps_full = self._forward_joint(
                    model, robot_window, obj_window, t_batch, skill_token,
                    goal_pose, target_pose, robot_pose, movable_positions,
                    static_map, movable_map, box_mask,
                )
                robot_out = robot_eps_full[:, To:].float()
                obj_out = obj_eps_full[:, To:].float()

                # tweedie estimates for both
                if self.prediction_type == "epsilon":
                    robot_x0_hat = self.tweedie_x0(robot_future, robot_out, alpha_bar_t)
                    obj_x0_hat = self.tweedie_x0(obj_future_detached, obj_out, alpha_bar_t)
                elif self.prediction_type == "v_prediction":
                    robot_x0_hat = self.tweedie_x0(robot_future, None, alpha_bar_t, v_pred=robot_out)
                    obj_x0_hat = self.tweedie_x0(obj_future_detached, None, alpha_bar_t, v_pred=obj_out)
            else:
                with torch.no_grad():
                    robot_window = torch.cat([robot_history_norm, robot_future], dim=1)
                    obj_window = torch.cat([target_history_norm, obj_future], dim=1)

                    robot_eps_full, obj_eps_full = self._forward_joint(
                        model, robot_window, obj_window, t_batch, skill_token,
                        goal_pose, target_pose, robot_pose, movable_positions,
                        static_map, movable_map, box_mask,
                    )
                    robot_out = robot_eps_full[:, To:]
                    obj_out = obj_eps_full[:, To:]

            apply_robot = False
            step = None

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
                    # NavigateTo: stationary box
                    obj_x0_world = target_pose[:, None, :].expand(B, Tp, self.box_pose_dim)

                robot_x0_unnorm = self.normalizer.unnormalize(
                    {'robot_traj': robot_x0_hat})['robot_traj']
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

                # .mean() is B-invariant and matches .item() at B=1
                active_terms = []
                if is_push.any():
                    if term_costs['place'].mean().item() >= ec.cost_tol: active_terms.append(('place', term_costs['place'].mean(), c_place))
                    if term_costs['pred'].mean().item() >= ec.cost_tol: active_terms.append(('pred', term_costs['pred'].mean(), c_pred))
                    if term_costs['coll_b'].mean().item() >= ec.cost_tol: active_terms.append(('coll_b', term_costs['coll_b'].mean(), c_coll_b))
                if term_costs['coll_r'].mean().item() >= ec.cost_tol: active_terms.append(('coll_r', term_costs['coll_r'].mean(), c_coll_r))
                if term_costs['retreat'].mean().item() >= ec.cost_tol: active_terms.append(('retreat', term_costs['retreat'].mean(), c_retreat))

                step = torch.zeros_like(robot_future)
                gn_pre = {n: 0.0 for n in ('place', 'pred', 'coll_b', 'coll_r', 'retreat')}

                # per-term unit-norm grads w.r.t. tau^R_t
                for i, (name, tc, c) in enumerate(active_terms):
                    more = (i < len(active_terms) - 1)
                    g = torch.autograd.grad(
                        tc, robot_future,
                        retain_graph=(more or self.debug),
                    )[0]
                    gn = g.reshape(B, -1).norm(dim=-1).reshape(B, 1, 1)
                    gn_pre[name] = gn.max().item()
                    step = step + c * (g / (gn + 1e-8))

                apply_robot = bool(active_terms)

                if self.debug:
                    self._print_per_term_grads(term_costs, robot_future, tag=f" t={timestep}")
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
            # DPS branch: standard DDIM on x_t then subtract per-term grad sum from x_{t-1}
            if apply_robot:
                robot_future_uncond = scheduler.step(
                    robot_out.detach(), timestep, robot_future.detach(), eta=self.ddim_eta,
                ).prev_sample
                robot_future = robot_future_uncond - step
            else:
                out_for_step = robot_out.detach() if guide_now else robot_out
                sample_for_step = robot_future.detach() if guide_now else robot_future
                robot_future = scheduler.step(
                    out_for_step, timestep, sample_for_step, eta=self.ddim_eta,
                ).prev_sample

            # object DDIM step
            obj_out_for_step = obj_out.detach() if guide_now else obj_out
            obj_sample_for_step = obj_future.detach() if guide_now else obj_future
            obj_future = scheduler.step(
                obj_out_for_step, timestep, obj_sample_for_step, eta=self.ddim_eta,
            ).prev_sample

        # ! NavigateTo: object is stationary so just clamp obj prediction to last observed pose
        nav_mask = (skill_token == 0)
        if nav_mask.any():
            last_obj = target_history_norm[:, -1:].expand(B, Tp, self.box_pose_dim).contiguous()
            obj_future = torch.where(nav_mask[:, None, None], last_obj, obj_future)

        return robot_future, obj_future
