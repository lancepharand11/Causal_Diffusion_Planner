import argparse
import os
import numpy as np
import torch

from pathlib import Path

import torch.distributed as dist
from diffusers import DDIMScheduler
from trajectory_planner.sequential_diffusion import TwoPhaseDiffusionPlanner, DiffusionTrainConfig
from trajectory_planner.interleave_diffusion import (
    InterleaveDiffusionPlanner,
    DiffusionTrainConfig as InterleavedTrainConfig,
)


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
    default_cfg = DiffusionTrainConfig()

    # Dataloader workers
    num_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    default_cfg.num_workers = num_workers

    parser = argparse.ArgumentParser(
        description="Train two-phase DDIM diffusion planner on AreaClearing replay"
    )

    parser.add_argument("--train_DDP", action="store_true", default=False)
    parser.add_argument("--interleaved", action="store_true", default=False,
                        help="Use interleaved two-phase diffusion (P(robot) then P(obj|robot) per step)")
    parser.add_argument("--seed", type=int, default=default_cfg.seed)
    parser.add_argument("--zarr_path", type=str, default=str(default_cfg.zarr_path))

    # occupancy map shape: (H, W, C)
    parser.add_argument("--occ_map_h", type=int, default=128)
    parser.add_argument("--occ_map_w", type=int, default=128)
    parser.add_argument("--occ_map_c", type=int, default=4)

    parser.add_argument("--n_obs_steps", type=int, default=default_cfg.n_obs_steps)
    parser.add_argument("--n_future_steps", type=int, default=default_cfg.n_future_steps)
    parser.add_argument("--k_items", type=int, default=default_cfg.k_items)
    parser.add_argument("--num_inference_steps", type=int, default=100)

    # model architecture
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--guidance_scale", type=float, default=2.0)

    # diffusion training hyperparams
    parser.add_argument("--epochs", type=int, default=default_cfg.num_epochs)
    parser.add_argument("--batch_size", type=int, default=default_cfg.batch_size)
    parser.add_argument("--num_workers", type=int, default=default_cfg.num_workers)
    parser.add_argument("--lr", type=float, default=default_cfg.lr)
    parser.add_argument("--weight_decay", type=float, default=default_cfg.weight_decay)
    parser.add_argument("--scheduler_type", type=str, default=default_cfg.scheduler_type)
    parser.add_argument("--scheduler_warmup_ratio", type=float, default=default_cfg.scheduler_warmup_ratio)
    parser.add_argument("--log_dir", type=str, default=default_cfg.log_dir)
    parser.add_argument("--ckpt_dir", type=str, default=default_cfg.ckpt_dir)
    parser.add_argument("--ckpt_every", type=int, default=default_cfg.ckpt_every)
    parser.add_argument("--val_every", type=int, default=default_cfg.val_every)
    parser.add_argument("--val_ratio", type=float, default=default_cfg.val_ratio)
    parser.add_argument("--pin_memory", action="store_true", default=default_cfg.pin_memory)

    # noise scheduler hyperparams
    parser.add_argument("--scheduler_steps", type=int, default=default_cfg.num_train_timesteps)
    parser.add_argument(
        "--scheduler_beta_schedule",
        type=str,
        default=default_cfg.beta_schedule,
        choices=["linear", "scaled_linear", "squaredcos_cap_v2", "sigmoid"],
    )

    args = parser.parse_args()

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
        print(f"[Config] n_obs_steps={args.n_obs_steps}, n_future_steps={args.n_future_steps}")
        print(f"[Config] occ_map shape=({args.occ_map_h}, {args.occ_map_w}, {args.occ_map_c})")

    noise_scheduler = DDIMScheduler(
        num_train_timesteps=args.scheduler_steps,
        beta_schedule=args.scheduler_beta_schedule,
        clip_sample=False,
        prediction_type="epsilon",
    )

    CfgClass = InterleavedTrainConfig if args.interleaved else DiffusionTrainConfig
    PlannerClass = InterleaveDiffusionPlanner if args.interleaved else TwoPhaseDiffusionPlanner

    diff_cfg = CfgClass(
        zarr_path=Path(args.zarr_path),
        n_obs_steps=args.n_obs_steps,
        n_future_steps=args.n_future_steps,
        k_items=args.k_items,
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
        num_train_timesteps=args.scheduler_steps,
        beta_schedule=args.scheduler_beta_schedule,
        pin_memory=args.pin_memory,
    )

    policy = PlannerClass(
        input_tensor_shape=(args.occ_map_h, args.occ_map_w, args.occ_map_c),
        noise_scheduler=noise_scheduler,
        n_future_steps=args.n_future_steps,
        n_obs_steps=args.n_obs_steps,
        k_items=args.k_items,
        num_inference_steps=args.num_inference_steps,
        rank=rank,
        local_rank=local_rank,
        embedding_dim=args.embedding_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
    )

    mode = "interleaved" if args.interleaved else "sequential"
    if rank in (0, None):
        print(f"[Model] trainable params: {count_params(policy.model):,}", flush=True)
        print(f"[Train] Starting {mode} two-phase DDIM diffusion training", flush=True)

    policy.train_diffusion(diff_cfg)

    cleanup_distributed()


if __name__ == "__main__":
    main()