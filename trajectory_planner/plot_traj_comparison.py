#!/usr/bin/env python
"""
Plots predicted robot trajectories from a single model checkpoint vs ground truth.

Supports three model types:
  - two_phase:    TwoPhaseDiffusionPlanner  (fully denoise robot, then object)
  - interleaved:  InterleaveDiffusionPlanner (interleaved per-step denoising)
  - legacy:       TemporalDiffusionPlanner  (old single-phase model)


Usage:
    python trajectory_planner/plot_traj_comparison.py \
        --ckpt checkpoints_temporal_diff_planner/20260411-1321_2_ddim/epoch_0350.pt \
        --zarr data_diffusion_sam/area_clearing/processed.zarr \
        --model-type two_phase \
        --label "two-phase eta=0.0" \
        --ddp \
        --output traj_comparison \
        --no-ema \
        --seed 1
    
        
    python trajectory_planner/plot_traj_comparison.py \
        --ckpt checkpoints_temporal_diff_planner/20260411-1639_2_ddim/epoch_0330.pt \
        --zarr data_diffusion_sam/area_clearing/processed.zarr \
        --model-type interleaved \
        --label "interleaved eta=0.0" \
        --ddp \
        --output traj_comparison \
        --no-ema \
        --seed 32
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

from trajectory_planner.dataset import AreaClearingDataset


def load_policy(ckpt_path, model_type, eval_cfg, trained_ddp):
    if model_type == "two_phase":
        from trajectory_planner.sequential_diffusion import TwoPhaseDiffusionPlanner
        policy = TwoPhaseDiffusionPlanner.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_ddp)
    elif model_type == "interleaved":
        from trajectory_planner.interleave_diffusion import InterleaveDiffusionPlanner
        policy = InterleaveDiffusionPlanner.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_ddp)
    elif model_type == "legacy":
        from trajectory_planner.temporal_diffusion import TemporalDiffusionPlanner
        policy = TemporalDiffusionPlanner.from_checkpoint(
            ckpt_path, eval_cfg, trained_DDP=trained_ddp)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    policy.ema_model.eval()
    policy.model.eval()
    policy.guidance_scale = 0.0  # no guidance for plotting
    stats = policy.normalizer.get_input_stats()
    if isinstance(stats, dict) and 'pose' in stats:
        s = stats['pose']
    else:
        s = stats
    print(f"  [normalizer] min: {s['min']}")
    print(f"  [normalizer] max: {s['max']}")
    return policy


def predict(policy, ds_item, n_obs, use_ema=True):
    """
    ds_item: dict of tensors from the dataset (4D pose format).
    Returns (n_future, 2, 4) predicted future poses, unnormalised, anchor-relative.
    """
    device = policy.device

    pose = ds_item['pose'].float().unsqueeze(0).to(device)                # (1, T, 2, 4)
    goal_pose = ds_item['goal_pose'].float().unsqueeze(0).to(device)      # (1, 4)
    movable_pos = ds_item['movable_positions'].float().unsqueeze(0).to(device)  # (1, K, 4)
    target_pose = ds_item['target_pose'].float().unsqueeze(0).to(device)  # (1, 4)
    static_map = ds_item['static_map'].float().unsqueeze(0).to(device)    # (1, 1, H, W)
    skill_tok = ds_item['skill_token'].long().unsqueeze(0).to(device)     # (1,)

    # normalize continuous inputs
    nbatch = policy.normalizer.normalize({
        'pose': pose,
        'goal_pose': goal_pose,
        'movable_positions': movable_pos,
        'target_pose': target_pose,
    })
    npose = nbatch['pose']                   # (1, T, 2, 4)
    history_norm = npose[:, :n_obs]           # (1, To, 2, 4)

    robot_future_norm, obj_future_norm = policy.sample_future_poses(
        pose_history_norm=history_norm,
        goal_pose=nbatch['goal_pose'],
        movable_positions=nbatch['movable_positions'],
        static_map=static_map,
        target_pose=nbatch['target_pose'],
        skill_token=skill_tok,
        use_ema=use_ema,
    )  # both (1, Ta, 4) normalized

    # reconstruct (1, Ta, 2, 4) for unnormalization
    future_norm = torch.stack([robot_future_norm, obj_future_norm], dim=2)  # (1, Ta, 2, 4)
    future = policy.normalizer.unnormalize({'pose': future_norm})['pose']

    # diagnostics
    gt_future_norm = npose[:, n_obs:]
    print(f"\n    [diag] history_norm  range: [{history_norm.min():.3f}, {history_norm.max():.3f}]")
    print(f"    [diag] model output  range: [{robot_future_norm.min():.3f}, {robot_future_norm.max():.3f}]")
    print(f"    [diag] GT future norm range: [{gt_future_norm.min():.3f}, {gt_future_norm.max():.3f}]")
    gt_future = pose[:, n_obs:]
    print(f"    [diag] unnorm pred   range: [{future.min():.3f}, {future.max():.3f}]")
    print(f"    [diag] GT unnorm     range: [{gt_future.min():.3f}, {gt_future.max():.3f}]")

    return future[0].cpu().numpy()  # (Ta, 2, 4) anchor-relative


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model-type", choices=["two_phase", "interleaved", "legacy"],
                   default="two_phase")
    p.add_argument("--label", default="Model")
    p.add_argument("--zarr", default="data_diffusion_sam/area_clearing/processed.zarr")
    p.add_argument("--n-obs", type=int, default=2)
    p.add_argument("--n-future", type=int, default=4)
    p.add_argument("--k-items", type=int, default=5)
    p.add_argument("--ddp", action="store_true")
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ddim-eta", type=float, default=0.0)
    p.add_argument("--num-inference-steps", type=int, default=200)
    p.add_argument("--no-ema", action="store_true", help="Use training model instead of EMA model")
    p.add_argument("--output", default="traj_comparison")
    return p.parse_args()


def main():
    args = parse_args()
    horizon = args.n_obs + args.n_future
    SKILL_NAMES = ["NavigateTo", "PushBoxToGoal"]

    print("Loading dataset (validation split) …")
    train_ds = AreaClearingDataset(
        zarr_path=args.zarr,
        n_obs=args.n_obs,
        horizon=horizon,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    dataset = train_ds.get_validation_dataset()

    if args.model_type == "legacy":
        from trajectory_planner.temporal_diffusion import EvalConfigTemporal
        eval_cfg = EvalConfigTemporal(
            input_shape=(128, 128, 4),
            k_items=args.k_items,
            horizon=horizon,
            n_obs_steps=args.n_obs,
            num_train_timesteps=1000,
            num_inference_steps=args.num_inference_steps,
            scheduler_beta_schedule="squaredcos_cap_v2",
            eta_gamma=args.ddim_eta,
            seed=args.seed,
        )
    else:
        from trajectory_planner.sequential_diffusion import EvalConfigTemporal
        eval_cfg = EvalConfigTemporal(
            input_shape=(128, 128, 4),
            k_items=args.k_items,
            horizon=horizon,
            n_obs_steps=args.n_obs,
            num_train_timesteps=1000,
            num_inference_steps=args.num_inference_steps,
            scheduler_beta_schedule="squaredcos_cap_v2",
            ddim_eta=args.ddim_eta,
            seed=args.seed,
        )

    print(f"Loading model ({args.model_type}): {args.ckpt}")
    policy = load_policy(args.ckpt, args.model_type, eval_cfg, args.ddp)

    # ── Pick 5 examples ─────────────────────────────────────────────
    rng = np.random.default_rng(args.seed)
    candidates = rng.choice(len(dataset), size=min(200, len(dataset)), replace=False)

    nav_chosen = []
    push_chosen = []
    for idx in candidates:
        ds_item = dataset[int(idx)]
        valid_len = int(ds_item['valid_len'].item())
        if ds_item['goal_pose'].abs().sum() < 0.01 or valid_len < horizon:
            continue
        skill_idx = int(ds_item['skill_token'].item())
        if skill_idx == 1 and len(push_chosen) < 2:  # PushBoxToGoal
            push_chosen.append(int(idx))
        elif skill_idx == 0 and len(nav_chosen) < 4:  # NavigateTo
            nav_chosen.append(int(idx))
        if len(push_chosen) >= 2 and len(nav_chosen) >= 3:
            break

    if len(push_chosen) < 1:
        raise RuntimeError("No PushBoxToGoal samples found. Check dataset or lower --val-ratio.")

    # fill to 5: prioritize push, pad with nav
    chosen = push_chosen + nav_chosen
    chosen = chosen[:5]

    if len(chosen) < 5:
        raise RuntimeError(f"Only found {len(chosen)} valid examples. Lower --val-ratio.")

    print(f"Using indices: {chosen}")

    # ── Figure: 1 row × 5 cols ─────────────────────────────────────
    fig, axes = plt.subplots(1, 5, figsize=(4 * 5, 6), squeeze=False)

    for col_i, idx in enumerate(chosen):
        print(f"  [{col_i+1}/5] idx={idx} …", end=" ", flush=True)

        ds_item = dataset[idx]
        # anchor-relative 4D poses: (T, 2, 4) where [:, 0, :] = robot, [:, 1, :] = target
        pose = ds_item['pose'].numpy()  # (T, 2, 4)

        obs_xy = pose[:args.n_obs, 0, :2]     # (n_obs, 2) robot obs history xy
        gt_fut_xy = pose[args.n_obs:, 0, :2]  # (n_future, 2) robot GT future xy

        # model prediction — anchor-relative (Ta, 2, 4)
        pred = predict(policy, ds_item, args.n_obs, use_ema=not args.no_ema)
        pred_xy = pred[:, 0, :2]  # (Ta, 2) robot future xy

        skill_idx = int(ds_item['skill_token'])
        skill_name = SKILL_NAMES[skill_idx]
        is_push = (skill_idx == 1)  # PushBoxToGoal

        # object trajectories (only for PushBoxToGoal)
        if is_push:
            obj_obs_xy = pose[:args.n_obs, 1, :2]
            obj_gt_fut_xy = pose[args.n_obs:, 1, :2]
            obj_pred_xy = pred[:, 1, :2]

        print("done")

        ax = axes[0, col_i]

        def plot_traj(obs, gt_fut, pred_fut, obs_color, gt_color, pred_color, marker='o'):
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
            plot_traj(obj_obs_xy, obj_gt_fut_xy, obj_pred_xy, "#aaaaaa", "#2ca02c", "#ff7f0e")

        ax.set_title(f"ex {idx}  [{skill_name}]", fontsize=9)
        ax.set_xlabel("x (m)", fontsize=8)
        if col_i == 0:
            ax.set_ylabel("y (m)", fontsize=8)
        ax.set_aspect("equal")
        # Ensure narrow trajectories get enough visual space
        xy_arrays = [obs_xy[:, 0], gt_fut_xy[:, 0], pred_xy[:, 0]]
        yy_arrays = [obs_xy[:, 1], gt_fut_xy[:, 1], pred_xy[:, 1]]
        if is_push:
            xy_arrays += [obj_obs_xy[:, 0], obj_gt_fut_xy[:, 0], obj_pred_xy[:, 0]]
            yy_arrays += [obj_obs_xy[:, 1], obj_gt_fut_xy[:, 1], obj_pred_xy[:, 1]]
        all_x = np.concatenate(xy_arrays)
        all_y = np.concatenate(yy_arrays)
        x_span = all_x.max() - all_x.min()
        y_span = all_y.max() - all_y.min()
        min_span = max(x_span, y_span, 0.05) * 0.3  # pad at least 30% of the larger span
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

    fig.suptitle("Robot Trajectory: Ground Truth vs Model Prediction", fontsize=13, y=1.01)
    plt.tight_layout()
    fname = args.output + str(args.seed) + ".png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"\nSaved → {args.output}")


if __name__ == "__main__":
    main()
