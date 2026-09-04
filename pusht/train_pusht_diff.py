import argparse
import dataclasses
import os
import numpy as np
import torch

import torch.distributed as dist

from pusht.pusht_diff_core import ModelConfig, TrainConfig
from pusht.interleave_diff import InterleaveDiffusionPlanner
from pusht.joint_diff import JointDiffusionPlanner
from pusht.adaptive_DF import (
    PushTAdaptiveDiffForce,
    ModelConfig as AdaptiveModelConfig,
    TrainConfig as AdaptiveTrainConfig,
)


PLANNERS = {
    "interleave": InterleaveDiffusionPlanner,
    "joint": JointDiffusionPlanner,
    "adaptive": PushTAdaptiveDiffForce,
}

# ! adaptive_DF carries its own configs -> no gate_robot_cond on the model side (k_r
# replaces it) and no phase_b_cond_* on the train side (no proxy conditioning to anneal)
CONFIGS = {
    "interleave": (ModelConfig, TrainConfig),
    "joint": (ModelConfig, TrainConfig),
    "adaptive": (AdaptiveModelConfig, AdaptiveTrainConfig),
}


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
        description="Train the pusht diffusion planners. "
                    "interleave: P(agent) then P(block | agent). joint: P(agent, block) in one pass"
    )

    parser.add_argument("--planner", type=str, default="joint", choices=list(PLANNERS.keys()))
    parser.add_argument("--train_DDP", action="store_true", default=False)

    parser.add_argument("--seed", type=int, default=train_defaults.seed)
    parser.add_argument("--npz_path", type=str, default=train_defaults.npz_path)
    parser.add_argument("--n_obs_steps", type=int, default=model_defaults.n_obs_steps)
    parser.add_argument("--n_future_steps", type=int, default=model_defaults.n_future_steps)
    parser.add_argument("--num_inference_steps", type=int, default=100)

    # model architecture
    parser.add_argument("--embedding_dim", type=int, default=model_defaults.embedding_dim)
    parser.add_argument("--num_heads", type=int, default=model_defaults.num_heads)
    parser.add_argument("--num_layers", type=int, default=model_defaults.num_layers)
    parser.add_argument("--dropout", type=float, default=model_defaults.dropout)
    parser.add_argument("--robot_pose_dim", type=int, default=model_defaults.robot_pose_dim)
    parser.add_argument("--t_pose_dim", type=int, default=model_defaults.t_pose_dim)

    # phase B robot conditioning gate -> interleave only, joint ignores it
    parser.add_argument("--gate_robot_cond", action="store_true", default=model_defaults.gate_robot_cond)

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

    # noise scheduler hyperparams (architectural, must match at eval time)
    parser.add_argument("--scheduler_steps", type=int, default=model_defaults.num_train_timesteps)
    parser.add_argument(
        "--scheduler_beta_schedule",
        type=str,
        default=model_defaults.beta_schedule,
        choices=["linear", "scaled_linear", "squaredcos_cap_v2", "sigmoid"],
    )

    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    args.log_dir = os.path.abspath(os.path.expanduser(args.log_dir))
    args.ckpt_dir = os.path.abspath(os.path.expanduser(args.ckpt_dir))

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    # DDP setup
    rank, local_rank = init_distributed(args.train_DDP)

    if rank in (0, None):
        print(f"[Config] planner={args.planner}, npz_path={args.npz_path}")
        print(f"[Config] n_obs_steps={args.n_obs_steps}, n_future_steps={args.n_future_steps}")
        print(f"[Arch config] num_layers={args.num_layers}, num_heads={args.num_heads}, embedding_dim={args.embedding_dim}")
        if args.planner == "adaptive":
            print("[Arch config] per-token noise levels (k_r, k_o), one pass, no phase gate")
        else:
            print(f"[Arch config] gate_robot_cond={args.gate_robot_cond}")

    ModelCfg, TrainCfg = CONFIGS[args.planner]

    model_kwargs = dict(
        embedding_dim=args.embedding_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        n_obs_steps=args.n_obs_steps,
        n_future_steps=args.n_future_steps,
        robot_pose_dim=args.robot_pose_dim,
        t_pose_dim=args.t_pose_dim,
        num_train_timesteps=args.scheduler_steps,
        beta_schedule=args.scheduler_beta_schedule,
    )
    # ! adaptive has no such field -> k_r carries what the gate used to
    if any(f.name == "gate_robot_cond" for f in dataclasses.fields(ModelCfg)):
        model_kwargs["gate_robot_cond"] = args.gate_robot_cond

    model_cfg = ModelCfg(**model_kwargs)

    train_cfg = TrainCfg(
        npz_path=args.npz_path,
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
    )

    planner_cls = PLANNERS[args.planner]
    policy = planner_cls(
        model_cfg=model_cfg,
        num_inference_steps=args.num_inference_steps,
        seed=args.seed,
        rank=rank,
        local_rank=local_rank,
    )

    if rank in (0, None):
        print(f"[Model] trainable params: {count_params(policy.model):,}", flush=True)
        print(f"[Train] Starting {args.planner} DDIM training", flush=True)

    policy.train_diffusion(train_cfg)

    cleanup_distributed()


if __name__ == "__main__":
    main()
