import argparse
import os
import numpy as np
import torch

from pathlib import Path

import torch.distributed as dist

from trajectory_planner.diffusion_core import ModelConfig, TrainConfig
from trajectory_planner.eval_config import SequentialEvalConfig, InterleaveEvalConfig
from trajectory_planner.interleave_diffusion import InterleaveDiffusionPlanner


def init_distributed(train_ddp: bool):
    """
    init DDP
    Returns (rank, local_rank), or (None, None) if not using DDP.
    """
    if not train_ddp:
        return None, None

    os.environ.setdefault("MASTER_PORT", "12355")

    rank = int(os.environ["SLURM_PROCID"])
    world_size = int(os.environ["WORLD_SIZE"])
    gpus_per_node = int(os.environ["SLURM_GPUS_ON_NODE"])

    assert gpus_per_node == torch.cuda.device_count(), f"gpus_per_node {gpus_per_node} != torch.cuda.device_count {torch.cuda.device_count()}"

    local_rank = rank % gpus_per_node

    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(local_rank)
    torch.backends.cudnn.benchmark = True

    if rank == 0:
        print(
            f"[DDP] Initialized process group: "
            f"world_size={world_size}, rank={rank}, local_rank={local_rank}",
            flush=True,
        )

    return rank, local_rank

def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()

def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def main():
    train_defaults = TrainConfig()
    model_defaults = ModelConfig()

    # Dataloader workers
    num_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))

    parser = argparse.ArgumentParser(
        description="Train two-phase planner on pushing dataset. "
                    "Default: sequential DDIM. Use --interleaved for interleaved two-phase DDIM."
    )

    parser.add_argument("--train_DDP", action="store_true", default=False)
    parser.add_argument("--interleaved", action="store_true", default=False,
                        help="Use interleaved two-phase diffusion (P(robot) then P(obj|robot) per step)")

    parser.add_argument("--seed", type=int, default=train_defaults.seed)
    parser.add_argument("--zarr_path", type=str, default=str(train_defaults.zarr_path))
    parser.add_argument("--n_obs_steps", type=int, default=model_defaults.n_obs_steps)
    parser.add_argument("--n_future_steps", type=int, default=model_defaults.n_future_steps)
    parser.add_argument("--k_nearest", type=int, default=model_defaults.k_nearest)
    parser.add_argument("--num_inference_steps", type=int, default=100)

    # model architecture
    parser.add_argument("--embedding_dim", type=int, default=512)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--guidance_scale", type=float, default=2.0)
    parser.add_argument("--gate_robot_cond", action="store_true",
                        default=model_defaults.gate_robot_cond,
                        help="Interleaved only: fade phase B robot conditioning by alpha_bar(t)")
    parser.add_argument("--indep_phase_t", action="store_true",
                        default=model_defaults.indep_phase_t,
                        help="Interleaved only: DF-style training. Phase A and phase B draw "
                             "independent timesteps and phase B is told phase A's level through "
                             "adaLN, so it can learn how much to trust the robot conditioning. "
                             "Independent of --gate_robot_cond")

    # diffusion training hyperparams
    parser.add_argument("--epochs", type=int, default=train_defaults.num_epochs)
    parser.add_argument("--batch_size", type=int, default=train_defaults.batch_size)
    parser.add_argument("--num_workers", type=int, default=num_workers)
    parser.add_argument("--lr", type=float, default=train_defaults.lr)
    parser.add_argument("--weight_decay", type=float, default=train_defaults.weight_decay)
    parser.add_argument("--scheduler_type", type=str, default=train_defaults.scheduler_type)
    parser.add_argument("--scheduler_warmup_ratio", type=float, default=train_defaults.scheduler_warmup_ratio)
    parser.add_argument("--log_dir", type=str, default=train_defaults.log_dir)
    parser.add_argument("--ckpt_dir", type=str, default=train_defaults.ckpt_dir)
    parser.add_argument("--ckpt_every", type=int, default=train_defaults.ckpt_every)
    parser.add_argument("--val_every", type=int, default=train_defaults.val_every)
    parser.add_argument("--val_ratio", type=float, default=train_defaults.val_ratio)
    parser.add_argument("--pin_memory", action="store_true", default=train_defaults.pin_memory)

    # movable-map geometry (yaml; if None, Dataset falls back to binary movable map from zarr)
    parser.add_argument("--env_config_path", type=str, default=train_defaults.env_config_path)
    # sim2real pose jitter
    parser.add_argument("--pose_jitter_xy_std", type=float, default=train_defaults.pose_jitter_xy_std)
    parser.add_argument("--pose_jitter_angle_std", type=float, default=train_defaults.pose_jitter_angle_std)
    # occupancy-grid morphological augmentation
    parser.add_argument("--morph_aug_prob", type=float, default=train_defaults.morph_aug_prob)
    parser.add_argument("--morph_aug_kernel", type=int, default=train_defaults.morph_aug_kernel)
    parser.add_argument("--goal_exclusion_radius", type=float,
                        default=train_defaults.goal_exclusion_radius,
                        help="clear a free disk of this radius (m) at the goal in the static map")
    # phase A isolation ablation: keep only NavigateTo (skill_token == 0) samples in the loss
    parser.add_argument("--phase_a_only", action="store_true", default=train_defaults.phase_a_only)

    # noise scheduler hyperparams (architectural — must match at eval time)
    parser.add_argument("--scheduler_steps", type=int, default=model_defaults.num_train_timesteps)
    parser.add_argument("--prediction_type", type=str, default=model_defaults.prediction_type,
                        choices=["epsilon", "v_prediction"],
                        help="! v_prediction rules out mpgd guidance at eval, dps only")
    parser.add_argument(
        "--scheduler_beta_schedule",
        type=str,
        default=model_defaults.beta_schedule,
        choices=["linear", "scaled_linear", "squaredcos_cap_v2", "sigmoid"],
    )

    args = parser.parse_args()

    if args.indep_phase_t and not args.interleaved:
        parser.error("--indep_phase_t only applies to the interleaved planner (--interleaved)")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    args.zarr_path = os.path.abspath(os.path.expanduser(args.zarr_path))
    args.log_dir = os.path.abspath(os.path.expanduser(args.log_dir))
    args.ckpt_dir = os.path.abspath(os.path.expanduser(args.ckpt_dir))

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    # DDP setup
    rank, local_rank = init_distributed(args.train_DDP)

    if rank in (0, None):
        print(f"[Config] zarr_path={args.zarr_path}")
        print(f"[Config] n_obs_steps={args.n_obs_steps}, n_future_steps={args.n_future_steps}, k_nearest={args.k_nearest}")
        print(f"[Arch config] num_layers={args.num_layers}, num_heads={args.num_heads}, embedding_dim={args.embedding_dim}")

    model_cfg = ModelConfig(
        embedding_dim=args.embedding_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        n_obs_steps=args.n_obs_steps,
        n_future_steps=args.n_future_steps,
        k_nearest=args.k_nearest,
        gate_robot_cond=args.gate_robot_cond,
        indep_phase_t=args.indep_phase_t,
        num_train_timesteps=args.scheduler_steps,
        beta_schedule=args.scheduler_beta_schedule,
        prediction_type=args.prediction_type,
    )

    train_cfg = TrainConfig(
        zarr_path=Path(args.zarr_path),
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        scheduler_type=args.scheduler_type,
        scheduler_warmup_ratio=args.scheduler_warmup_ratio,
        log_dir=args.log_dir,
        ckpt_dir=args.ckpt_dir,
        ckpt_every=args.ckpt_every,
        val_every=args.val_every,
        val_ratio=args.val_ratio,
        seed=args.seed,
        pin_memory=args.pin_memory,
        env_config_path=args.env_config_path,
        pose_jitter_xy_std=args.pose_jitter_xy_std,
        pose_jitter_angle_std=args.pose_jitter_angle_std,
        morph_aug_prob=args.morph_aug_prob,
        morph_aug_kernel=args.morph_aug_kernel,
        goal_exclusion_radius=args.goal_exclusion_radius,
        phase_a_only=args.phase_a_only,
    )

    if args.interleaved:
        PlannerClass = InterleaveDiffusionPlanner
        eval_cfg = InterleaveEvalConfig(
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            seed=args.seed,
        )

    policy = PlannerClass(
        model_cfg=model_cfg,
        eval_cfg=eval_cfg,
        rank=rank,
        local_rank=local_rank,
    )

    mode = "interleaved DDIM" if args.interleaved else "sequential DDIM"
    if args.indep_phase_t:
        mode += f" (independent phase timesteps, gate_robot_cond={args.gate_robot_cond})"

    if rank in (0, None):
        print(f"[Model] trainable params: {count_params(policy.model):,}", flush=True)
        print(f"[Train] Starting {mode} two-phase training", flush=True)

    policy.train_diffusion(train_cfg)

    cleanup_distributed()


if __name__ == "__main__":
    main()
