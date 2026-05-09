#!/usr/bin/env python
"""
Real-time SDF field debugger for multi_box_test_env.

Renders, every obs step, the exact signed-distance field that
build_sdf_robot_frame produces from the current static_map -> the same field
the planner uses for collision-avoidance guidance. Robot is at the center of
the image facing UP, since the SDF lives in the obs-step robot frame.

Overlays:
    - heatmap of SDF in meters (positive = free, negative = inside obstacle)
    - black contour at d=0 (obstacle boundary)
    - red contour at d=d_margin (collision-cost cutoff)
    - blue dot at robot center
    - green dot at goal (mapped into robot frame)
    - magenta dot at current target box (mapped into robot frame)
    - white dot at goal-exclusion-disk center (sanity check)
    - cyan polyline of the planned path (mapped into robot frame), if available

Usage:
    python trajectory_planner/utils/sdf_viewer.py \
        --env cluster_delivery \
        --model_type interleave \
        --ckpt_path multi_box_planner_ckpts/20260505-2327_4_ddim/epoch_0100.pt \
        --debug_plot_no_guidance \
        --apply_guidance \
        --render \
        --seed 0
"""

import argparse
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pygame
import torch
import yaml

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from envs_common.obs_builder import ObsBuilder
from envs_common.common.controller.position_controller import PositionController
from envs_test.multi_box_test_env import COL_WALL
from trajectory_planner.energy_functions import build_sdf_robot_frame
from trajectory_planner.planner_components.trajectory_decoder import CausalTrajDecoder


# env registry: --env <name> -> class import path
ENV_REGISTRY = {
    "cluster_delivery": ("envs_test.cluster_delivery_env", "ClusterDeliveryTestEnv"),
    "u_shape":          ("envs_test.U_shape_env",          "UShapeTestEnv"),
    "compact_rect":     ("envs_test.compact_rect_env",     "CompactRectTestEnv"),
}


def _import_env_cls(name):
    if name not in ENV_REGISTRY:
        raise ValueError(f"Unknown env '{name}'. Choices: {list(ENV_REGISTRY)}")
    mod_name, cls_name = ENV_REGISTRY[name]
    mod = __import__(mod_name, fromlist=[cls_name])
    return getattr(mod, cls_name)


def _world_to_robot_frame_xy(world_xy, robot_xy, robot_theta):
    """
    Same convention as build_sdf_robot_frame's _to_robot_frame_xy:
    rotate (world_xy - robot_xy) by R(pi/2 - theta).
    Returns numpy (..., 2).
    """
    world_xy = np.asarray(world_xy, dtype=np.float32)
    robot_xy = np.asarray(robot_xy, dtype=np.float32)
    dx = world_xy[..., 0] - robot_xy[0]
    dy = world_xy[..., 1] - robot_xy[1]
    phi = math.pi / 2.0 - float(robot_theta)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    x_rf = cos_p * dx - sin_p * dy
    y_rf = sin_p * dx + cos_p * dy
    return np.stack([x_rf, y_rf], axis=-1).astype(np.float32)


def _rf_xy_to_pixel(rf_xy, occ_size, local_map_width):
    """
    Robot-frame meters -> image pixel (col, row). Matches the convention used by
    ObsBuilder._world_to_local_px (after the world->rf step) and
    build_sdf_robot_frame: col = half + x*ppm, row = half - y*ppm.
    """
    ppm = occ_size / local_map_width
    half = occ_size / 2.0
    x = rf_xy[..., 0]
    y = rf_xy[..., 1]
    col = half + x * ppm
    row = half - y * ppm
    return np.stack([col, row], axis=-1)


class SDFViewer:
    """Persistent matplotlib window that gets updated in place each obs step."""
    def __init__(self, occ_size, local_map_width,
                 d_margin=0.05, goal_exclusion_radius=0.03,
                 vlim=None):
        self.occ_size = int(occ_size)
        self.local_map_width = float(local_map_width)
        self.d_margin = float(d_margin)
        self.goal_exclusion_radius = float(goal_exclusion_radius)
        # symmetric color limits in meters; ~half the map width is plenty
        self.vlim = float(vlim) if vlim is not None else 0.5 * self.local_map_width

        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(7, 7))
        self.fig.canvas.manager.set_window_title("SDF viewer (robot frame, robot facing up)")

        self._im = self.ax.imshow(
            np.zeros((self.occ_size, self.occ_size), dtype=np.float32),
            origin="upper",
            cmap="RdBu",  # blue = positive (free), red = negative (inside)
            vmin=-self.vlim, vmax=self.vlim,
            interpolation="nearest",
        )
        self.ax.set_xlim(0, self.occ_size - 1)
        self.ax.set_ylim(self.occ_size - 1, 0)
        self.ax.set_aspect("equal")
        self.ax.set_xlabel("col (px)")
        self.ax.set_ylabel("row (px)")
        self.cb = self.fig.colorbar(self._im, ax=self.ax, fraction=0.046, pad=0.04)
        self.cb.set_label("SDF [m]   (+ free, - inside obstacle)")

        # overlays — keep handles so we can update without re-creating
        self._zero_contour = None
        self._margin_contour = None
        self._robot_pt, = self.ax.plot([self.occ_size / 2.0], [self.occ_size / 2.0],
                                       marker="o", color="dodgerblue", ms=8, mec="white", mew=1.5,
                                       linestyle="none", label="robot")
        self._goal_pt,    = self.ax.plot([], [], marker="*", color="lime",      ms=14, mec="black", mew=1.0,
                                         linestyle="none", label="goal")
        self._target_pt,  = self.ax.plot([], [], marker="s", color="magenta",   ms=8,  mec="black", mew=1.0,
                                         linestyle="none", label="target box")
        self._goal_disk_pt,= self.ax.plot([], [], marker="x", color="white",    ms=10, mew=2.0,
                                          linestyle="none", label="exclusion-disk center")
        self._path_line,  = self.ax.plot([], [], color="cyan", lw=1.5, alpha=0.9,
                                         label="planned path")
        self.ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
        self._title = self.ax.set_title("(waiting for first obs)")
        self.fig.tight_layout()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def update(self,
               static_occ_2d,
               goal_world,
               robot_pose_world,
               target_world=None,
               planned_path_world=None,
               title=""):
        """
        Recompute SDF from static_occ + render all overlays in robot frame.

        args:
            static_occ_2d: (H, W) numpy or torch, robot frame, 1=obstacle, 0=free
            goal_world: (2,) world-frame goal xy
            robot_pose_world: (3,) [x, y, theta] world frame at this obs step
            target_world: (2,) world-frame target box xy, optional
            planned_path_world: (N, 2+) world-frame path, optional. Only the first
                                two columns (xy) are used.
            title: extra text shown above the plot
        """
        if isinstance(static_occ_2d, np.ndarray):
            occ = torch.from_numpy(static_occ_2d).float()
        else:
            occ = static_occ_2d.detach().float().cpu()
        H, W = occ.shape
        if H != self.occ_size or W != self.occ_size:
            raise ValueError(
                f"static_occ shape ({H},{W}) doesn't match viewer occ_size ({self.occ_size}). "
                "Construct the viewer with the same occ_size as the planner."
            )

        rp = np.asarray(robot_pose_world, dtype=np.float32).reshape(3)
        gw = np.asarray(goal_world,       dtype=np.float32).reshape(2)

        # exact same call the planner makes
        sdf = build_sdf_robot_frame(
            static_occ=occ.unsqueeze(0),                           # (1, H, W)
            goal_world=torch.from_numpy(gw).unsqueeze(0),          # (1, 2)
            robot_pose=torch.from_numpy(rp).unsqueeze(0),          # (1, 3)
            occ_size=self.occ_size,
            local_map_width=self.local_map_width,
            goal_exclusion_radius=self.goal_exclusion_radius,
        )
        sdf_np = sdf[0, 0].cpu().numpy()  # (H, W) in meters

        # heatmap
        self._im.set_data(sdf_np)

        # contours (drop and redraw -- contour collections don't update in place)
        if self._zero_contour is not None:
            for coll in self._zero_contour.collections:
                coll.remove()
            self._zero_contour = None
        if self._margin_contour is not None:
            for coll in self._margin_contour.collections:
                coll.remove()
            self._margin_contour = None
        try:
            self._zero_contour = self.ax.contour(
                sdf_np, levels=[0.0], colors="black", linewidths=1.4)
        except Exception:
            pass
        try:
            self._margin_contour = self.ax.contour(
                sdf_np, levels=[self.d_margin], colors="red",
                linewidths=1.0, linestyles="--")
        except Exception:
            pass

        # overlays in pixel coords
        goal_rf  = _world_to_robot_frame_xy(gw, rp[:2], rp[2])
        goal_px  = _rf_xy_to_pixel(goal_rf, self.occ_size, self.local_map_width)
        self._goal_pt.set_data([goal_px[0]], [goal_px[1]])
        self._goal_disk_pt.set_data([goal_px[0]], [goal_px[1]])

        if target_world is not None:
            tw = np.asarray(target_world, dtype=np.float32).reshape(2)
            tgt_rf = _world_to_robot_frame_xy(tw, rp[:2], rp[2])
            tgt_px = _rf_xy_to_pixel(tgt_rf, self.occ_size, self.local_map_width)
            self._target_pt.set_data([tgt_px[0]], [tgt_px[1]])
        else:
            self._target_pt.set_data([], [])

        if planned_path_world is not None and len(planned_path_world) >= 2:
            path_xy = np.asarray(planned_path_world, dtype=np.float32)[:, :2]
            path_rf = _world_to_robot_frame_xy(path_xy, rp[:2], rp[2])
            path_px = _rf_xy_to_pixel(path_rf, self.occ_size, self.local_map_width)
            self._path_line.set_data(path_px[:, 0], path_px[:, 1])
        else:
            self._path_line.set_data([], [])

        # quick stats in title
        sdf_min = float(np.nanmin(sdf_np))
        sdf_max = float(np.nanmax(sdf_np))
        sdf_at_goal = float(sdf_np[
            int(np.clip(round(goal_px[1]), 0, self.occ_size - 1)),
            int(np.clip(round(goal_px[0]), 0, self.occ_size - 1)),
        ])
        sdf_at_robot = float(sdf_np[self.occ_size // 2, self.occ_size // 2])
        info = (f"min={sdf_min:+.3f}m  max={sdf_max:+.3f}m  "
                f"@robot={sdf_at_robot:+.3f}m  @goal={sdf_at_goal:+.3f}m")
        self._title.set_text(f"{title}\n{info}" if title else info)

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def close(self):
        plt.close(self.fig)


# ----------------------------------------------------------------------------
# Eval driver: mirrors envs_test/multi_box_test_env.py::evaluate but adds a
# viewer.update call at every obs step (per segment).
# ----------------------------------------------------------------------------
def run_with_viewer(env_cls, model_type, ckpt_path, n_episodes, apply_guidance,
                    render_on, goal_tolerance, trained_DDP, seed,
                    assignment_strategy, debug_plot_no_guidance):
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    base_cfg_path = os.path.join(
        os.path.dirname(__file__),
        "../../envs_training/training_offline_methods/config.yaml",
    )
    with open(base_cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    from trajectory_planner.eval_config import SequentialEvalConfig, InterleaveEvalConfig
    if model_type == "interleave":
        from trajectory_planner.interleave_diffusion import InterleaveDiffusionPlanner
        eval_cfg = InterleaveEvalConfig(seed=seed)
        policy = InterleaveDiffusionPlanner.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_DDP)
    elif model_type == "sequential":
        from trajectory_planner.sequential_diffusion import SequentialDiffusionPlanner
        eval_cfg = SequentialEvalConfig(seed=seed)
        policy = SequentialDiffusionPlanner.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_DDP)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    policy.model.eval()
    policy.ema_model.eval()
    device = policy.device

    env = env_cls(
        base_cfg_path=base_cfg_path,
        goal_tolerance=goal_tolerance,
        render_on=render_on,
        assignment_strategy=assignment_strategy,
        debug_plot_no_guidance=debug_plot_no_guidance,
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
    )

    controller = PositionController(
        map_width=cfg["arena"]["width"],
        map_height=cfg["arena"]["height"],
        obs_dt=cfg["sim"]["obs_dt"],
    )

    obs_dt = cfg["sim"]["obs_dt"]
    render_dt = 1.0 / cfg.get("render_fps", 30)
    frames_per_segment = int(round(obs_dt / render_dt))
    Tp = policy.n_future_steps
    k_nearest = policy.k_nearest
    max_plan_steps = env.max_plan_steps

    clock = pygame.time.Clock() if render_on else None

    # SDF viewer matched to the planner's actual occ size + cfg knobs
    viewer = SDFViewer(
        occ_size=policy.model_cfg.map_size,
        local_map_width=eval_cfg.local_map_width,
        d_margin=eval_cfg.d_margin,
        goal_exclusion_radius=eval_cfg.goal_exclusion_radius,
    )

    def _viewer_update(env, obs_or_static, goal_arr, target_box_idx, planned_path, tag):
        """
        Build/get a static_occ in the obs-step robot frame and refresh the viewer.
        obs_or_static can be either the obs dict (uses obs['static_map'][0,0]) or a
        prebuilt (H,W) tensor/array.
        """
        if isinstance(obs_or_static, dict):
            so = obs_or_static["static_map"][0, 0]
        else:
            so = obs_or_static
        rp = env.get_robot_pose_4d()
        rp_xyz = np.array([rp[0], rp[1], math.atan2(rp[2], rp[3])], dtype=np.float32)
        target_xy = (env.get_box_pos_2d(target_box_idx)
                     if target_box_idx is not None and target_box_idx not in env.placed_boxes
                     else None)
        viewer.update(
            static_occ_2d=so,
            goal_world=goal_arr,
            robot_pose_world=rp_xyz,
            target_world=target_xy,
            planned_path_world=planned_path,
            title=tag,
        )

    successes = 0
    for ep in range(n_episodes):
        env.reset(seed=seed + ep)
        obs_builder.reset()

        current_box_idx = None
        current_goal_idx = None
        k_mask = np.zeros(k_nearest, dtype=bool)

        done = False
        success = False
        plan_step = 0

        while plan_step < max_plan_steps and not done:
            env.replan_now = False

            if current_box_idx is None or current_box_idx in env.placed_boxes:
                current_box_idx, current_goal_idx = env.compute_next_assignment()
                env.current_box_idx = current_box_idx
                env.current_goal_idx = current_goal_idx
                if current_box_idx is None:
                    success = True
                    done = True
                    break

                obs_builder.reset()
                robot_pose = env.get_robot_pose_4d()
                target_pos = env.get_box_pos_2d(current_box_idx)
                k_pos, k_mask = env.get_k_nearest_unplaced(current_box_idx, k_nearest)
                obs_builder.append_to_buffer(robot_pose, target_pos, k_pos)

            plan_step += 1

            target_pos = env.get_box_pos_2d(current_box_idx)
            _, k_mask = env.get_k_nearest_unplaced(current_box_idx, k_nearest)
            dist_to_box = env.dist_robot_to_box(current_box_idx)
            contact_check = env._in_contact_w_robot(env.box_bodies[current_box_idx])
            if contact_check or dist_to_box < env.skill_switch_threshold:
                skill_token = 1
            elif env.current_skill == "PushBoxToGoal" and dist_to_box < env.disengage_radius:
                skill_token = 1
            else:
                skill_token = 0

            goal = np.array(env.goal_positions[current_goal_idx], dtype=np.float32)
            env.current_skill = "PushBoxToGoal" if skill_token == 1 else "NavigateTo"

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

            # *** SDF VIEWER UPDATE: at the planner's obs step (pre-diffusion) ***
            _viewer_update(
                env, obs, goal, current_box_idx,
                planned_path=env.planned_path,
                tag=(f"ep {ep+1}/{n_episodes}  plan_step {plan_step}  "
                     f"box {current_box_idx} -> goal {current_goal_idx}  "
                     f"skill {env.current_skill}"),
            )

            norm = policy.normalizer.normalize({
                'robot_traj': obs['robot_history'],
                'target_traj': obs['target_history'],
                'movable_positions': obs['movable_positions'],
            })

            robot_future, _ = policy.sample_future_poses(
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
                apply_guidance=apply_guidance,
            )

            robot_future_unnorm = policy.normalizer.unnormalize(
                {'robot_traj': robot_future}
            )['robot_traj']

            robot_current = env.get_robot_pose_4d()
            anchor_xy = obs['robot_pose'][0, :2]
            anchor_theta = obs['robot_pose'][0, 2]
            robot_future_world = CausalTrajDecoder.from_robot_frame_4d(
                robot_future_unnorm, anchor_xy, anchor_theta)
            future_np = robot_future_world[0].detach().cpu().numpy()
            path, move_signs = controller.convert_waypoints(robot_current, future_np)
            env.planned_path = path

            t_elapsed = 0.0
            ctrl_dt = 1.0 / env.render_fps
            controller.reset()

            for wp_idx in range(Tp):
                for _ in range(frames_per_segment):
                    robot_pose_4d = env.get_robot_pose_4d()
                    fwd, ang, dist = controller.compute_control(
                        robot_pose_4d, env.planned_path, t_elapsed, move_signs, dt=ctrl_dt)
                    env.step((fwd, ang))
                    t_elapsed += ctrl_dt
                    if render_on:
                        env.render()
                        clock.tick(env.render_fps)

                # *** SDF VIEWER UPDATE: per obs step (per segment) ***
                # Rebuild static_occ for the new robot pose so we see how the
                # SDF "moves" with the robot inside one plan chunk.
                placed_shapes = [env.box_shapes[i] for i in env.placed_boxes]
                static_grid = obs_builder.build_static_map(
                    space=env.space,
                    robot_body=env._robot,
                    placed_box_shapes=placed_shapes,
                    wall_collision_type=COL_WALL,
                )  # (H, W) uint8, robot frame
                _viewer_update(
                    env, static_grid.astype(np.float32), goal, current_box_idx,
                    planned_path=env.planned_path,
                    tag=(f"ep {ep+1}/{n_episodes}  plan_step {plan_step}  "
                         f"seg {wp_idx+1}/{Tp}  box {current_box_idx} -> "
                         f"goal {current_goal_idx}"),
                )

                robot_pose = env.get_robot_pose_4d()
                target_pos = env.get_box_pos_2d(current_box_idx)
                k_pos, k_mask = env.get_k_nearest_unplaced(current_box_idx, k_nearest)
                obs_builder.append_to_buffer(robot_pose, target_pos, k_pos)

                if env.check_box_at_goal(current_box_idx, current_goal_idx):
                    env.mark_box_placed(current_box_idx, current_goal_idx)
                    print(f"  box_{current_box_idx} placed at goal_{current_goal_idx} "
                          f"({len(env.placed_boxes)}/{env.n_goals})")
                    if len(env.placed_boxes) == env.n_goals:
                        success = True
                        done = True
                        break

                if env.episode_discard:
                    print(f"  !!! placed box disturbed, episode discarded")
                    done = True
                    break

        successes += int(success)
        print(f"  episode {ep+1}/{n_episodes}: {'SUCCESS' if success else 'FAIL'}"
              f" (plan_steps={plan_step})")

    print(f"\nSuccess: {successes}/{n_episodes}")
    env.close()
    viewer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", choices=list(ENV_REGISTRY), default="cluster_delivery")
    p.add_argument("--model_type", choices=["interleave", "sequential"], required=True)
    p.add_argument("--ckpt_path", required=True)
    p.add_argument("--n_episodes", type=int, default=10)
    p.add_argument("--render", action="store_true")
    p.add_argument("--apply_guidance", action="store_true", default=False)
    p.add_argument("--goal_tolerance", type=float, default=0.02)
    p.add_argument("--trained_ddp", action="store_true", default=True)
    p.add_argument("--assignment", choices=["greedy", "gtsp"], default="greedy")
    p.add_argument("--debug_plot_no_guidance", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    env_cls = _import_env_cls(args.env)
    run_with_viewer(
        env_cls=env_cls,
        model_type=args.model_type,
        ckpt_path=args.ckpt_path,
        n_episodes=args.n_episodes,
        apply_guidance=args.apply_guidance,
        render_on=args.render,
        goal_tolerance=args.goal_tolerance,
        trained_DDP=args.trained_ddp,
        seed=args.seed,
        assignment_strategy=args.assignment,
        debug_plot_no_guidance=args.debug_plot_no_guidance,
    )


if __name__ == "__main__":
    main()