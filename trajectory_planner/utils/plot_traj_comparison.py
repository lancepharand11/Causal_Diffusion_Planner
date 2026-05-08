#!/usr/bin/env python
"""
Plots predicted robot + object trajectories from a single model checkpoint
vs ground truth from the validation split.

Supports two model types:
  - sequential:  SequentialDiffusionPlanner  (fully denoise robot, then object)
  - interleave:  InterleaveDiffusionPlanner  (interleaved per-step denoising)

All trajectories are visualized in the obs-step robot frame (the frame the
dataset and model both work in for trajectories). target_pose / goal_pose /
robot_pose stay in world frame and are passed straight to the model, which
rotates them internally.

Usage:
    python trajectory_planner/utils/plot_traj_comparison.py \
        --ckpt checkpoints_temporal_diff_planner/<run>/epoch_0350.pt \
        --zarr data/training_episodes/combined_mark_390_418_427.zarr \
        --config envs_training/training_offline_methods/config.yaml \
        --model-type sequential \
        --label "sequential eta=0.0" \
        --ddp \
        --output traj_comparison

    python trajectory_planner/utils/plot_traj_comparison.py \
        --ckpt checkpoints_temporal_diff_planner/20260502-2229_4_ddim/epoch_0120.pt \
        --zarr data/training_episodes/combined_mark_390_418_427.zarr \
        --config envs_training/training_offline_methods/config.yaml \
        --model-type interleave \
        --label "interleave eta=0.0" \
        --ddp \
        --output traj_comparison

NOTE: the zarr must have `next_push_goal` precomputed. Run once before:
    python -m trajectory_planner.preprocess_next_push_goal --zarr <zarr_path>
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trajectory_planner.dataset import Dataset
from trajectory_planner.eval_config import SequentialEvalConfig, InterleaveEvalConfig


SKILL_NAMES = ["NavigateTo", "PushBoxToGoal"]


def load_policy(ckpt_path, model_type, eval_cfg, trained_ddp):
    if model_type == "sequential":
        from trajectory_planner.sequential_diffusion import SequentialDiffusionPlanner
        policy = SequentialDiffusionPlanner.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_ddp)
    elif model_type == "interleave":
        from trajectory_planner.interleave_diffusion import InterleaveDiffusionPlanner
        policy = InterleaveDiffusionPlanner.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_ddp)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    policy.ema_model.eval()
    policy.model.eval()
    policy.guidance_scale = 0.0  # ! plotting only — no guidance influence
    return policy


def predict(policy, ds_item, n_obs, use_ema=True):
    """
    args:
        ds_item: dict from Dataset.__getitem__ — see trajectory_planner/dataset.py
        n_obs: number of observation steps (= policy.n_obs_steps)
        use_ema: whether to sample from the EMA-averaged model

    returns:
        robot_pred: (Ta, 4) [x, y, sin, cos] in obs-step robot frame
        obj_pred:   (Ta, 2) [x, y] in obs-step robot frame
    """
    device = policy.device

    # ! IMP: trajectories are in obs-step robot frame; target/goal/robot poses are world frame.
    robot_traj = ds_item['robot_traj'].float().unsqueeze(0).to(device)        # (1, T, 4)
    target_traj = ds_item['target_traj'].float().unsqueeze(0).to(device)      # (1, T, 2)
    movable_positions = ds_item['movable_positions'].float().unsqueeze(0).to(device)  # (1, K, To, 2)
    box_mask = ds_item['box_mask'].bool().unsqueeze(0).to(device)             # (1, K)
    target_pose = ds_item['target_pose'].float().unsqueeze(0).to(device)      # (1, 2) world
    goal_pose = ds_item['goal_pose'].float().unsqueeze(0).to(device)          # (1, 2) world
    robot_pose = ds_item['robot_pose'].float().unsqueeze(0).to(device)        # (1, 3) world
    static_map = ds_item['static_map'].float().unsqueeze(0).to(device)        # (1, 1, H, W)
    movable_map = ds_item['movable_map'].float().unsqueeze(0).to(device)      # (1, 1, H, W)
    skill_tok = ds_item['skill_token'].long().unsqueeze(0).to(device)         # (1,)

    # ! IMP: only the trajectories and movable_positions get normalized.
    # target_pose / goal_pose / robot_pose stay world frame — model rotates internally.
    nbatch = policy.normalizer.normalize({
        'robot_traj': robot_traj,
        'target_traj': target_traj,
        'movable_positions': movable_positions,
    })
    robot_history_norm = nbatch['robot_traj'][:, :n_obs]    # (1, To, 4)
    target_history_norm = nbatch['target_traj'][:, :n_obs]  # (1, To, 2)

    robot_future_norm, obj_future_norm = policy.sample_future_poses(
        robot_history_norm=robot_history_norm,
        target_history_norm=target_history_norm,
        target_pose=target_pose,
        goal_pose=goal_pose,
        robot_pose=robot_pose,
        movable_positions=nbatch['movable_positions'],
        static_map=static_map,
        movable_map=movable_map,
        box_mask=box_mask,
        skill_token=skill_tok,
        use_ema=use_ema,
        apply_guidance=False,  # ! no guidance for plotting — show prior quality only
    )  # robot: (1, Ta, 4), obj: (1, Ta, 2), both normalized

    # unnormalize -> still in obs-step robot frame
    unnorm = policy.normalizer.unnormalize({
        'robot_traj': robot_future_norm,
        'target_traj': obj_future_norm,
    })
    robot_pred = unnorm['robot_traj'][0].detach().cpu().numpy()  # (Ta, 4)
    obj_pred = unnorm['target_traj'][0].detach().cpu().numpy()   # (Ta, 2)

    # diagnostics
    gt_robot_norm = nbatch['robot_traj'][:, n_obs:]
    gt_robot = robot_traj[:, n_obs:]
    print(f"\n    [diag] robot hist norm  : [{robot_history_norm.min():.3f}, {robot_history_norm.max():.3f}]")
    print(f"    [diag] robot pred norm  : [{robot_future_norm.min():.3f}, {robot_future_norm.max():.3f}]")
    print(f"    [diag] robot GT   norm  : [{gt_robot_norm.min():.3f}, {gt_robot_norm.max():.3f}]")
    print(f"    [diag] robot pred unnorm: [{robot_pred.min():.3f}, {robot_pred.max():.3f}]")
    print(f"    [diag] robot GT   unnorm: [{gt_robot.min():.3f}, {gt_robot.max():.3f}]")

    return robot_pred, obj_pred


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model-type", choices=["sequential", "interleave"],
                   default="sequential")
    p.add_argument("--label", default="Model")
    p.add_argument("--zarr", default="data_diffusion_sam/area_clearing/processed.zarr")
    p.add_argument("--config",
                   default="envs_training/training_offline_methods/config.yaml",
                   help="Env yaml for segmented-map geometry (robot vertices, box size, occ dims). "
                        "Required for the 3-channel segmented map the new model expects.")
    p.add_argument("--ddp", action="store_true")
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--no-ema", action="store_true",
                   help="Use training model instead of EMA model")
    p.add_argument("--output", default="traj_comparison")
    # NOTE: num_inference_steps, ddim_eta, seed come from EvalConfig defaults
    # (trajectory_planner/eval_config.py). Edit there to change them.
    # n_obs / n_future / k_nearest come from the checkpoint's ModelConfig.
    return p.parse_args()


def main():
    args = parse_args()

    # Load policy FIRST so we can derive the correct dataset shape (n_obs / n_future / k_nearest)
    # from the checkpoint's ModelConfig. Otherwise CLI defaults can mismatch the trained
    # temporal_pos_emb size and crash with a tensor-dim error inside forward_phase.
    # num_inference_steps / ddim_eta / seed come from EvalConfig defaults — edit
    # trajectory_planner/eval_config.py to change them.
    eval_cls = SequentialEvalConfig if args.model_type == "sequential" else InterleaveEvalConfig
    eval_cfg = eval_cls()

    print(f"Loading model ({args.model_type}): {args.ckpt}")
    policy = load_policy(args.ckpt, args.model_type, eval_cfg, args.ddp)

    n_obs = policy.n_obs_steps
    n_future = policy.n_future_steps
    k_nearest = policy.k_nearest
    horizon = n_obs + n_future
    print(f"  [info] checkpoint shape: n_obs={n_obs} n_future={n_future} k_nearest={k_nearest}")
    print(f"  [info] eval cfg: num_inference_steps={eval_cfg.num_inference_steps} "
          f"ddim_eta={eval_cfg.ddim_eta} seed={eval_cfg.seed}")

    print("Loading dataset (validation split) …")
    # Load env yaml for segmented-map geometry. Without these args, Dataset falls back
    # to the legacy 1-channel binary map and shape-mismatches the 3-channel CNN.
    import yaml as _yaml
    with open(args.config, "r") as f:
        env_cfg = _yaml.safe_load(f)
    robot_body_polys = [env_cfg['robot']['vertices']]
    robot_body_polys.extend(env_cfg['robot']['wheel_vertices'])
    robot_body_polys.append(env_cfg['robot']['front_bumper_vertices'])
    box_half_extent = float(env_cfg['box']['length']) / 2.0
    occ_size = int(env_cfg['occ']['local_map_pixel_width'])
    local_map_width = float(env_cfg['occ']['local_map_width'])
    occ_ppm = occ_size / local_map_width
    robot_radius_px = max(1, int(round(float(env_cfg['robot']['bumper_width']) / 2.0 * occ_ppm)))

    train_ds = Dataset(
        zarr_path=args.zarr,
        robot_radius_px=robot_radius_px,
        n_obs=n_obs,
        horizon=horizon,
        k_nearest=k_nearest,
        val_ratio=args.val_ratio,
        seed=eval_cfg.seed,
        robot_body_polys=robot_body_polys,
        box_half_extent=box_half_extent,
        goal_render_half=box_half_extent,
        occ_size=occ_size,
        local_map_width=local_map_width,
        # disable train-time augs for a clean comparison
        morph_aug_prob=0.0,
        pose_jitter_xy_std=0.0,
        pose_jitter_angle_std=0.0,
    )
    dataset = train_ds.get_validation_dataset()

    # ── Pick 5 examples: 2 push + 3 nav (or whatever fills first) ───────
    rng = np.random.default_rng(eval_cfg.seed)
    candidates = rng.choice(len(dataset), size=min(200, len(dataset)), replace=False)

    nav_chosen = []
    push_chosen = []
    for idx in candidates:
        ds_item = dataset[int(idx)]
        valid_len = int(ds_item['valid_len'].item())
        # skip samples whose future is partially zero-padded (skill change inside horizon)
        if valid_len < horizon:
            continue
        # skip nan-goal episode tails
        if ds_item['goal_pose'].abs().sum() < 0.01:
            continue
        skill_idx = int(ds_item['skill_token'].item())
        if skill_idx == 1 and len(push_chosen) < 2:
            push_chosen.append(int(idx))
        elif skill_idx == 0 and len(nav_chosen) < 3:
            nav_chosen.append(int(idx))
        if len(push_chosen) >= 2 and len(nav_chosen) >= 3:
            break

    if len(push_chosen) < 1:
        raise RuntimeError("No PushBoxToGoal samples found. Check dataset or lower --val-ratio.")

    chosen = push_chosen + nav_chosen
    chosen = chosen[:5]
    if len(chosen) < 5:
        raise RuntimeError(
            f"Only found {len(chosen)} valid examples. Lower --val-ratio or "
            f"check the dataset (valid_len < horizon may be filtering most samples).")

    print(f"Using indices: {chosen}")

    # ── Figure: 1 row × 5 cols ──────────────────────────────────────────
    fig, axes = plt.subplots(1, 5, figsize=(4 * 5, 6), squeeze=False)

    for col_i, idx in enumerate(chosen):
        print(f"  [{col_i+1}/5] idx={idx} …", end=" ", flush=True)

        ds_item = dataset[idx]
        # robot/target trajectories in obs-step robot frame
        robot_traj_np = ds_item['robot_traj'].numpy()      # (T, 4)
        target_traj_np = ds_item['target_traj'].numpy()    # (T, 2)

        obs_xy = robot_traj_np[:n_obs, :2]            # (To, 2) robot history xy
        gt_fut_xy = robot_traj_np[n_obs:, :2]         # (Ta, 2) robot GT future xy

        robot_pred, obj_pred = predict(policy, ds_item, n_obs,
                                       use_ema=not args.no_ema)
        pred_xy = robot_pred[:, :2]                        # (Ta, 2)

        skill_idx = int(ds_item['skill_token'])
        skill_name = SKILL_NAMES[skill_idx]
        is_push = (skill_idx == 1)

        if is_push:
            obj_obs_xy = target_traj_np[:n_obs]       # (To, 2)
            obj_gt_fut_xy = target_traj_np[n_obs:]    # (Ta, 2)
            obj_pred_xy = obj_pred                         # (Ta, 2)

        print("done")

        ax = axes[0, col_i]

        def plot_traj(obs, gt_fut, pred_fut, obs_color, gt_color, pred_color):
            # obs history — dashed
            ax.plot(obs[:, 0], obs[:, 1],
                    color=obs_color, linestyle="--", linewidth=1.5, zorder=2)
            ax.scatter(obs[0, 0], obs[0, 1],
                       s=50, marker='s', color=obs_color, zorder=3)

            boundary = obs[-1]

            def _plot_future(xy, color, zorder):
                full = np.vstack([boundary, xy])
                ax.plot(full[:, 0], full[:, 1],
                        color=color, linewidth=2.0, zorder=zorder)
                ax.scatter(xy[-1, 0], xy[-1, 1],
                           s=80, marker='*', color=color, zorder=zorder + 1)
                if len(xy) > 1:
                    ax.scatter(xy[0, 0], xy[0, 1],
                               s=160, color=color, alpha=0.45, zorder=zorder + 1,
                               linewidths=1.5, edgecolors=color)

            _plot_future(gt_fut, gt_color, zorder=4)
            _plot_future(pred_fut, pred_color, zorder=5)

        # robot trajectories
        plot_traj(obs_xy, gt_fut_xy, pred_xy, "gray", "#1f77b4", "#d62728")

        # object trajectories for PushBoxToGoal
        if is_push:
            plot_traj(obj_obs_xy, obj_gt_fut_xy, obj_pred_xy,
                      "#aaaaaa", "#2ca02c", "#ff7f0e")

        ax.set_title(f"ex {idx}  [{skill_name}]", fontsize=9)
        ax.set_xlabel("x (m, robot frame)", fontsize=8)
        if col_i == 0:
            ax.set_ylabel("y (m, robot frame)", fontsize=8)
        ax.set_aspect("equal")

        # ensure narrow trajectories get enough visual space
        xy_arrays = [obs_xy[:, 0], gt_fut_xy[:, 0], pred_xy[:, 0]]
        yy_arrays = [obs_xy[:, 1], gt_fut_xy[:, 1], pred_xy[:, 1]]
        if is_push:
            xy_arrays += [obj_obs_xy[:, 0], obj_gt_fut_xy[:, 0], obj_pred_xy[:, 0]]
            yy_arrays += [obj_obs_xy[:, 1], obj_gt_fut_xy[:, 1], obj_pred_xy[:, 1]]
        all_x = np.concatenate(xy_arrays)
        all_y = np.concatenate(yy_arrays)
        x_span = all_x.max() - all_x.min()
        y_span = all_y.max() - all_y.min()
        min_span = max(x_span, y_span, 0.05) * 0.3
        ax.set_xlim(all_x.min() - min_span, all_x.max() + min_span)
        ax.set_ylim(all_y.min() - min_span, all_y.max() + min_span)
        ax.grid(True, linewidth=0.4, alpha=0.5)
        ax.axhline(0, color="black", linewidth=0.4, alpha=0.3)
        ax.axvline(0, color="black", linewidth=0.4, alpha=0.3)

    # ── Shared legend ────────────────────────────────────────────────
    handles = [
        mlines.Line2D([], [], color="gray",    linestyle="--", linewidth=1.5, label="robot obs"),
        mlines.Line2D([], [], color="#1f77b4", linewidth=2.0,  label="robot GT"),
        mlines.Line2D([], [], color="#d62728", linewidth=2.0,  label=f"robot {args.label}"),
        mlines.Line2D([], [], color="#aaaaaa", linestyle="--", linewidth=1.5, label="obj obs"),
        mlines.Line2D([], [], color="#2ca02c", linewidth=2.0,  label="obj GT"),
        mlines.Line2D([], [], color="#ff7f0e", linewidth=2.0,  label=f"obj {args.label}"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6,
               fontsize=9, bbox_to_anchor=(0.5, -0.06), framealpha=0.9)

    fig.suptitle("Robot/Object Trajectory: Ground Truth vs Model Prediction",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    fname = args.output + str(eval_cfg.seed) + ".png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"\nSaved → {fname}")


if __name__ == "__main__":
    main()