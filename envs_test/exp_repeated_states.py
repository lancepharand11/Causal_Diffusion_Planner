"""
Plan-only sampling experiment: outcome spread at the decisive replan step.

Question: at the one state that decides where the first box lands, how much does
the planner's terminal box prediction move around when only the init noise changes,
and how often does it predict past the goal?

Reported: std dev of signed e_par (outcome spread), and the fraction with
e_par > 0 / 0.04 / 0.02 / 0.01 m (landing past the goal by each margin).

ex:
    python envs_test/exp_repeated_states.py \
        --model_family interleave \
        --ckpt_path multi_box_planner_ckpts/20260512-1130_4_ddim_int_seq/epoch_0080.pt \
        --trained_ddp --assignment tsp \
        --n_episodes 50 --n_samples 50 --goal_tolerance 0.02 \
        --out_dir plan_spread/interleave
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pygame
import torch
import yaml

from envs_common.obs_builder import ObsBuilder
from envs_common.common.controller.position_controller import SimPositionController as PositionController
from envs_test.multi_box_test_env import COL_WALL
from envs_test.cluster_delivery_env import ClusterDeliveryTestEnv
from envs_test.pallet_staging_env import PalletStagingTestEnv
from envs_test.U_shape_env import UShapeTestEnv
from trajectory_planner.planner_components.trajectory_decoder import CausalTrajDecoder


# overshoot margins (m) that e_par is thresholded against
E_PAR_MARGINS = (0.04, 0.02, 0.01)

ENV_CHOICES = {
    "pallet_staging": PalletStagingTestEnv,
    "cluster_delivery": ClusterDeliveryTestEnv,
    "u_shape": UShapeTestEnv,
}


def _box_in_goal_zone(env, box_idx, goal_idx):
    """
    Box center within tolerance of the goal. Same test as check_box_at_goal but
    WITHOUT the robot-disengage requirement -> "has the box settled", not "has the
    placement been confirmed".
    
    NOTE: this is used for pausing the sim before placement and assumes the robot would properly 
    retreat after this state 
    """
    bx, by = env.box_bodies[box_idx].position
    gx, gy = env.goal_positions[goal_idx]
    return abs(bx - gx) < env.goal_tolerance and abs(by - gy) < env.goal_tolerance


def build_policy(model_family, ckpt_path, seed, trained_DDP):
    """
    returns: (policy, sample_kwargs, guided_start_frac)

    Both arms come from ONE policy object -> identical weights, only the guidance
    window differs
    """
    if model_family == "interleave":
        from trajectory_planner.eval_config import InterleaveEvalConfig
        from trajectory_planner.interleave_diffusion import InterleaveDiffusionPlanner
        eval_cfg = InterleaveEvalConfig(seed=seed)
        policy = InterleaveDiffusionPlanner.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_DDP)
        sample_kwargs = {"guidance_method": "dps"}
    elif model_family == "joint":
        from trajectory_planner.joint_guid_diffusion import (
            JointGuidedDiffusionPlanner, JointGuidedEvalConfig,
        )
        eval_cfg = JointGuidedEvalConfig(seed=seed)
        policy = JointGuidedDiffusionPlanner.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_DDP)
        sample_kwargs = {}
    else:
        raise ValueError(f"Unknown model_family: {model_family}")

    policy.model.eval()
    policy.ema_model.eval()
    return policy, sample_kwargs, eval_cfg.guidance_start_frac


def sample_plan(policy, obs, norm, guided, guided_start_frac, sample_kwargs, generator):
    """
    One plan from the cached obs. Returns (robot_future_norm, obj_future_norm).

    guided=False shuts the guidance window instead of passing apply_guidance=False,
    which would skip the box rollout entirely and return obj=None (interleave).
    """
    prev_frac = policy.guidance_start_frac
    policy.guidance_start_frac = guided_start_frac if guided else 0.0
    try:
        with torch.no_grad() if not guided else torch.enable_grad():
            return policy.sample_future_poses(
                robot_history_norm=norm['robot_traj'],
                target_history_norm=norm['target_traj'],
                target_pose=obs['target_pose'],
                goal_pose=obs['goal_pose'],
                robot_pose=obs['robot_pose'],
                movable_positions=norm['movable_positions'],
                static_map=obs['static_map'],
                movable_map=obs['movable_map'],
                box_mask=obs['box_mask'],
                skill_token=obs['skill_token'],
                apply_guidance=True,
                generator=generator,
                **sample_kwargs,
            )
    finally:
        policy.guidance_start_frac = prev_frac


def predicted_e_par(policy, obj_future_norm, obs, d_hat):
    """
    Signed along-axis error of the predicted box at the horizon end (meters).
    Unnormalize -> obs-step robot frame back to world -> project onto d_hat.
    """
    obj_unnorm = policy.normalizer.unnormalize(
        {'target_traj': obj_future_norm.detach()})['target_traj']
    obj_world = CausalTrajDecoder.from_robot_frame(
        obj_unnorm,
        obs['robot_pose'][:, None, :2],
        obs['robot_pose'][:, None, 2],
    )
    e = obj_world[:, -1] - obs['goal_pose']  # (1, 2)
    return float((e * d_hat).sum(dim=-1).item())


def rollout_to_first_placement(env, policy, obs_builder, controller, device,
                               driver_guided, guided_start_frac, sample_kwargs,
                               k_nearest, frames_per_segment, render_on, clock):
    """
    Run one episode until the first box is placed, caching the anchor obs.

    returns: dict with the anchor + outcome, or {'anchor': None, ...} if the first
    box never settled (timeout / placed-box disturbance).
    """
    anchor = None
    placed = False
    plan_step = 0

    current_box_idx, current_goal_idx = env.compute_next_assignment()
    if current_box_idx is None:
        return {"anchor": None, "reason": "no_assignment", "plan_steps": 0}
    env.current_box_idx = current_box_idx
    env.current_goal_idx = current_goal_idx

    # fresh obs buffer for the target
    obs_builder.reset()
    obs_builder.append_to_buffer(
        env.get_robot_pose_4d(),
        env.get_box_pos_2d(current_box_idx),
        env.get_k_nearest_unplaced(current_box_idx, k_nearest)[0],
    )

    ctrl_dt = 1.0 / env.render_fps

    while (env.step_count < env.max_env_steps
           and plan_step < env.max_plan_steps
           and not placed):
        env.replan_now = False
        plan_step += 1

        # skill token: same two-threshold rule as multi_box_test_env.evaluate
        dist_to_box = env.dist_robot_to_box(current_box_idx)
        contact_check = env._in_contact_w_robot(env.box_bodies[current_box_idx])
        if contact_check or dist_to_box < env.skill_switch_threshold:
            skill_token = 1
        elif env.current_skill == "PushBoxToGoal" and dist_to_box < env.disengage_radius:
            skill_token = 1
        else:
            skill_token = 0
        env.current_skill = "PushBoxToGoal" if skill_token == 1 else "NavigateTo"

        goal = np.array(env.goal_positions[current_goal_idx], dtype=np.float32)
        robot_current = env.get_robot_pose_4d()

        _, k_mask = env.get_k_nearest_unplaced(current_box_idx, k_nearest)
        placed_shapes = [env.box_shapes[i] for i in env.placed_boxes]
        unplaced_shapes = [env.box_shapes[i] for i in range(len(env.box_shapes))
                           if i not in env.placed_boxes and i != current_box_idx]
        obs = obs_builder.build(
            space=env.space,
            robot_body=env._robot,
            placed_box_shapes=placed_shapes,
            unplaced_box_shapes=unplaced_shapes,
            goal_pos=goal,
            skill_token_int=skill_token,
            wall_collision_type=COL_WALL,
            target_box_shape=env.box_shapes[current_box_idx],
            box_mask=k_mask,
            device=device,
        )
        norm = policy.normalizer.normalize({
            'robot_traj': obs['robot_history'],
            'target_traj': obs['target_history'],
            'movable_positions': obs['movable_positions'],
        })

        # anchor candidate: still pushing, box not yet in the zone -> this plan can
        # still decide where the box lands. Overwritten until the placement fires,
        # so it holds the LAST pre-settle push plan.
        if skill_token == 1 and not _box_in_goal_zone(env, current_box_idx, current_goal_idx):
            geom_delta = obs['goal_pose'][..., :2] - obs['target_pose'][..., :2]
            anchor = {
                "obs": obs,
                "norm": norm,
                # same fixed push axis the planner locks in before the DDIM loop
                "d_hat": (geom_delta / geom_delta.norm(dim=-1, keepdim=True).clamp(min=1e-7)).detach(),
                "plan_step": plan_step,
                "box_idx": int(current_box_idx),
                "goal_idx": int(current_goal_idx),
                "box_xy": env.get_box_pos_2d(current_box_idx).tolist(),
                "goal_xy": goal.tolist(),
                "robot_xy": robot_current[:2].tolist(),
                "box_to_goal_dist": float(np.linalg.norm(goal - env.get_box_pos_2d(current_box_idx))),
                "robot_to_box_dist": float(dist_to_box),
            }

        # execute the driver's plan
        robot_future, _ = sample_plan(
            policy, obs, norm, driver_guided, guided_start_frac, sample_kwargs,
            generator=None,  # driver uses the global RNG -> matches normal eval
        )
        robot_future_unnorm = policy.normalizer.unnormalize(
            {'robot_traj': robot_future})['robot_traj']
        robot_future_world = CausalTrajDecoder.from_robot_frame_4d(
            robot_future_unnorm, obs['robot_pose'][0, :2], obs['robot_pose'][0, 2])
        future_np = robot_future_world[0].detach().cpu().numpy()

        t_elapsed = 0.0
        controller.reset()
        path, move_signs = controller.convert_waypoints(robot_current, future_np)
        env.planned_path = path

        budget_out = False
        for _ in range(len(future_np)):
            for _ in range(frames_per_segment):
                fwd, ang, _ = controller.compute_control(
                    env.get_robot_pose_4d(), env.planned_path, t_elapsed, move_signs, dt=ctrl_dt)
                env.step((fwd, ang))
                t_elapsed += ctrl_dt

                if render_on:
                    env.render()
                    clock.tick(env.render_fps)

                if env.step_count >= env.max_env_steps:
                    budget_out = True
                    break

            if budget_out:
                break

            obs_builder.append_to_buffer(
                env.get_robot_pose_4d(),
                env.get_box_pos_2d(current_box_idx),
                env.get_k_nearest_unplaced(current_box_idx, k_nearest)[0],
            )

            if env.check_box_at_goal(current_box_idx, current_goal_idx):
                # realized landing recorded BEFORE mark_box_placed clears the target
                realized_xy = env.get_box_pos_2d(current_box_idx).copy()
                env.mark_box_placed(current_box_idx, current_goal_idx)
                placed = True
                break

            if env.episode_discard:
                return {"anchor": None, "reason": "placed_box_knocked", "plan_steps": plan_step}

        if budget_out:
            break

    if not placed:
        return {"anchor": None, "reason": "timeout", "plan_steps": plan_step}
    if anchor is None:
        # box was already in the zone at every push replan -> nothing decided here
        return {"anchor": None, "reason": "no_pre_settle_push_step", "plan_steps": plan_step}

    goal_xy = np.array(anchor["goal_xy"], dtype=np.float32)
    d_hat_np = anchor["d_hat"][0].detach().cpu().numpy()
    anchor["realized_box_xy"] = realized_xy.tolist()
    anchor["realized_e_par"] = float(np.dot(realized_xy - goal_xy, d_hat_np))
    return {"anchor": anchor, "reason": "placed", "plan_steps": plan_step}


def describe(vals):
    """mean / std / min / max over anchors. For showing the anchor states weren't all alike."""
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
    }


def summarize(e_par):
    """Per-arm stats for one 1-D array of signed e_par samples (meters)."""
    a = np.asarray(e_par, dtype=np.float64)
    out = {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "median": float(np.median(a)),
        "min": float(a.min()),
        "max": float(a.max()),
        # undershoot share -> the complement of frac_past_0 (e_par == 0 is measure-zero)
        "frac_under_0": float((a < 0.0).mean()),
        "frac_past_0": float((a > 0.0).mean()),
    }
    for m in E_PAR_MARGINS:
        out[f"frac_past_{m:g}"] = float((a > m).mean())
    return out


def run_experiment(env_cls, model_family, ckpt_path, n_episodes, n_samples,
                   driver_guided, goal_tolerance, seed, assignment_strategy,
                   trained_DDP, render_on, out_dir):
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    base_cfg_path = os.path.join(
        os.path.dirname(__file__),
        "../envs_training/training_offline_methods/config.yaml",
    )
    with open(base_cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    policy, sample_kwargs, guided_start_frac = build_policy(
        model_family, ckpt_path, seed, trained_DDP)
    device = policy.device

    env = env_cls(
        base_cfg_path=base_cfg_path,
        goal_tolerance=goal_tolerance,
        render_on=render_on,
        assignment_strategy=assignment_strategy,
    )

    occ_cfg = cfg["occ"]
    obs_builder = ObsBuilder(
        occ_size=occ_cfg["local_map_pixel_width"],
        local_map_width=occ_cfg["local_map_width"],
        k_nearest=policy.k_nearest,
        n_obs_steps=policy.n_obs_steps,
        dilate_static=occ_cfg.get("dilate_static", False),
        robot_radius=cfg["robot"]["bumper_width"] / 2,
        goal_half_extent=cfg["box"]["length"] / 2.0,
        to_robot_frame=True,
    )
    controller = PositionController(
        map_width=cfg["arena"]["width"],
        map_height=cfg["arena"]["height"],
        obs_dt=cfg["sim"]["obs_dt"],
    )
    frames_per_segment = int(round(cfg["sim"]["obs_dt"] / (1.0 / cfg.get("render_fps", 30))))
    clock = pygame.time.Clock() if render_on else None

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{model_family}_{'guided' if driver_guided else 'unguided'}driver_tol{env.goal_tolerance:g}"
    rows_path = out_dir / f"plan_spread_{tag}.jsonl"
    summary_path = out_dir / f"plan_spread_{tag}.summary.json"

    rows = []
    skipped = {}
    t_start = time.perf_counter()

    with open(rows_path, "w", buffering=1) as fh:
        for ep in range(n_episodes):
            env.reset(seed=seed + ep)
            obs_builder.reset()

            res = rollout_to_first_placement(
                env=env, policy=policy, obs_builder=obs_builder, controller=controller,
                device=device, driver_guided=driver_guided,
                guided_start_frac=guided_start_frac, sample_kwargs=sample_kwargs,
                k_nearest=policy.k_nearest, frames_per_segment=frames_per_segment,
                render_on=render_on, clock=clock,
            )

            if res["anchor"] is None:
                skipped[res["reason"]] = skipped.get(res["reason"], 0) + 1
                print(f"  ep {ep + 1}/{n_episodes}: SKIP ({res['reason']}, "
                      f"{res['plan_steps']} plan steps)")
                continue

            anchor = res["anchor"]
            e_par = {"guided": [], "unguided": []}

            # paired seeds -> both exps start from same init noise, so any difference is guidance
            for i in range(n_samples):
                s = 1_000_000 * ep + i
                for arm, is_guided in (("guided", True), ("unguided", False)):
                    gen = torch.Generator(device=device).manual_seed(s)
                    _, obj_future = sample_plan(
                        policy, anchor["obs"], anchor["norm"], is_guided,
                        guided_start_frac, sample_kwargs, generator=gen,
                    )
                    e_par[arm].append(
                        predicted_e_par(policy, obj_future, anchor["obs"], anchor["d_hat"]))

            row = {
                "episode": ep,
                "seed": seed + ep,
                "n_samples": n_samples,
                "anchor_plan_step": anchor["plan_step"],
                "box_idx": anchor["box_idx"],
                "goal_idx": anchor["goal_idx"],
                "box_xy": anchor["box_xy"],
                "goal_xy": anchor["goal_xy"],
                "robot_xy": anchor["robot_xy"],
                "box_to_goal_dist": anchor["box_to_goal_dist"],
                "robot_to_box_dist": anchor["robot_to_box_dist"],
                "realized_box_xy": anchor["realized_box_xy"],
                "realized_e_par": anchor["realized_e_par"],
                "e_par_guided": e_par["guided"],
                "e_par_unguided": e_par["unguided"],
                "stats_guided": summarize(e_par["guided"]),
                "stats_unguided": summarize(e_par["unguided"]),
            }
            rows.append(row)
            fh.write(json.dumps(row) + "\n")

            print(f"  ep {ep + 1}/{n_episodes}: anchor @ plan_step {anchor['plan_step']}, "
                  f"d(box,goal)={anchor['box_to_goal_dist']:.3f}m  |  "
                  f"guided std={row['stats_guided']['std'] * 100:.2f}cm "
                  f"unguided std={row['stats_unguided']['std'] * 100:.2f}cm")

    summary = {
        "model_family": model_family,
        "ckpt_path": ckpt_path,
        "env_label": env_cls.ENV_LABEL,
        "driver": "guided" if driver_guided else "unguided",
        "tolerance": float(env.goal_tolerance),
        "assignment_strategy": assignment_strategy,
        "seed": seed,
        "n_episodes_requested": n_episodes,
        "n_episodes_with_anchor": len(rows),
        "skipped": skipped,
        "n_samples_per_anchor": n_samples,
        "margins_m": list(E_PAR_MARGINS),
        "guidance_start_frac": guided_start_frac,
        "wall_time_s": time.perf_counter() - t_start,
        # spread of the anchor STATES themselves -> evidence that the 50 pause
        # points are genuinely different situations, not 50 replays of one
        "anchor_states": {
            "box_to_goal_dist": describe([r["box_to_goal_dist"] for r in rows]),
            "robot_to_box_dist": describe([r["robot_to_box_dist"] for r in rows]),
            "anchor_plan_step": describe([r["anchor_plan_step"] for r in rows]),
            "n_unique_goal_slots": len({r["goal_idx"] for r in rows}),
            "n_unique_boxes": len({r["box_idx"] for r in rows}),
        } if rows else {},
        "arms": {},
    }

    for arm in ("guided", "unguided"):
        if not rows:
            break
        pooled = np.concatenate([r[f"e_par_{arm}"] for r in rows])
        per_ep_std = np.array([r[f"stats_{arm}"]["std"] for r in rows])
        per_ep_mean = np.array([r[f"stats_{arm}"]["mean"] for r in rows])
        arm_out = {
            # headline spread: within-state sampling spread, averaged over anchors
            "mean_within_state_std": float(per_ep_std.mean()),
            "median_within_state_std": float(np.median(per_ep_std)),
            "max_within_state_std": float(per_ep_std.max()),
            # spread of the per-anchor means -> the between-state half of the
            # decomposition. pooled_var ~= mean(within var) + between var
            "between_anchor_std": float(per_ep_mean.std(ddof=1)) if len(rows) > 1 else 0.0,
            # pooled across anchors -> also carries the anchor-to-anchor bias spread
            "pooled_std": float(pooled.std(ddof=1)),
            "pooled_mean": float(pooled.mean()),
            "frac_under_0": float((pooled < 0.0).mean()),
            "frac_past_0": float((pooled > 0.0).mean()),
        }
        for m in E_PAR_MARGINS:
            arm_out[f"frac_past_{m:g}"] = float((pooled > m).mean())
        summary["arms"][arm] = arm_out

    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"\n{'=' * 78}")
    print(f"  Env: {env_cls.ENV_LABEL}  |  Family: {model_family}  |  "
          f"Driver: {summary['driver']}  |  Tol: {env.goal_tolerance:.3f}m")
    print(f"  Anchors: {len(rows)}/{n_episodes}   samples/anchor: {n_samples}"
          + (f"   skipped: {skipped}" if skipped else ""))
    if rows:
        st = summary["anchor_states"]
        b, rb, ps = st["box_to_goal_dist"], st["robot_to_box_dist"], st["anchor_plan_step"]
        print(f"  Anchor states: box->goal {b['mean'] * 100:.1f}+-{b['std'] * 100:.1f}cm "
              f"[{b['min'] * 100:.1f}, {b['max'] * 100:.1f}]   "
              f"robot->box {rb['mean'] * 100:.1f}+-{rb['std'] * 100:.1f}cm "
              f"[{rb['min'] * 100:.1f}, {rb['max'] * 100:.1f}]   "
              f"plan_step {ps['mean']:.1f} [{ps['min']:.0f}, {ps['max']:.0f}]   "
              f"goals {st['n_unique_goal_slots']}")
    if rows:
        # btwn_anchor_std / pooled_std stay in the JSON but off the table -> both mix
        # state heterogeneity into what reads as a sampler-spread number
        print(f"\n  {'arm':<10}{'mean(e_par)':>13}{'std(e_par)':>12}"
              f"{'<0':>9}{'>0':>9}" + "".join(f"{'>' + f'{m * 100:g}cm':>9}" for m in E_PAR_MARGINS))
        print(f"  {'':<10}{'[all]':>13}{'[within]':>12}{'[under]':>9}")
        for arm in ("guided", "unguided"):
            a = summary["arms"][arm]
            print(f"  {arm:<10}{a['pooled_mean'] * 100:>+11.2f}cm"
                  f"{a['mean_within_state_std'] * 100:>10.2f}cm"
                  f"{a['frac_under_0']:>9.2%}{a['frac_past_0']:>9.2%}"
                  + "".join(f"{a[f'frac_past_{m:g}']:>9.2%}" for m in E_PAR_MARGINS))
    print(f"\n  rows:    {rows_path}")
    print(f"  summary: {summary_path}")
    print(f"{'=' * 78}")

    env.close()
    return summary


def main():
    p = argparse.ArgumentParser(description="Plan-only sampling spread at the decisive replan step")
    p.add_argument("--model_family", type=str, choices=["interleave", "joint"], default="interleave",
                   help="interleave -> DPS guidance; joint -> JointGuided (same ckpt as 'joint')")
    p.add_argument("--ckpt_path", type=str, required=True)
    p.add_argument("--env", type=str, choices=list(ENV_CHOICES), default="pallet_staging")
    p.add_argument("--n_episodes", type=int, default=50)
    p.add_argument("--n_samples", type=int, default=50,
                   help="plans sampled per arm at each anchor (executed: none)")
    p.add_argument("--driver", type=str, choices=["guided", "unguided"], default="guided",
                   help="which arm rolls the episode out -> sets the anchor state distribution. "
                        "Both arms are always sampled AT that anchor. Run both to get the 2x2.")
    p.add_argument("--goal_tolerance", type=float, default=None)
    p.add_argument("--assignment", type=str, choices=["greedy", "tsp"], default="tsp")
    p.add_argument("--trained_ddp", action="store_true", default=True)
    p.add_argument("--render", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="plan_spread")
    args = p.parse_args()

    run_experiment(
        env_cls=ENV_CHOICES[args.env],
        model_family=args.model_family,
        ckpt_path=args.ckpt_path,
        n_episodes=args.n_episodes,
        n_samples=args.n_samples,
        driver_guided=(args.driver == "guided"),
        goal_tolerance=args.goal_tolerance,
        seed=args.seed,
        assignment_strategy=args.assignment,
        trained_DDP=args.trained_ddp,
        render_on=args.render,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
