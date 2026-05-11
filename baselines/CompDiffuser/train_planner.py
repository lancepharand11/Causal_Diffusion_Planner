import argparse
import os
import numpy as np
import torch

from pathlib import Path

import torch.distributed as dist

from baselines.CompDiffuser.planner import CompDiffuser, ModelConfig, TrainConfig
from baselines.CompDiffuser.eval_config import EvalConfig


def init_distributed(train_ddp: bool):
    """
    init DDP. returns (rank, local_rank), or (None, None) if not using DDP
    """
    if not train_ddp:
        return None, None

    os.environ.setdefault("MASTER_PORT", "12355")

    rank = int(os.environ["SLURM_PROCID"])
    world_size = int(os.environ["WORLD_SIZE"])
    gpus_per_node = int(os.environ["SLURM_GPUS_ON_NODE"])

    assert gpus_per_node == torch.cuda.device_count(), \
        f"gpus_per_node {gpus_per_node} != torch.cuda.device_count {torch.cuda.device_count()}"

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

    num_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))

    parser = argparse.ArgumentParser(
        description="Train CompDiffuser on the box-pushing dataset"
    )

    parser.add_argument("--train_DDP", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=train_defaults.seed)
    parser.add_argument("--zarr_path", type=str, default=str(train_defaults.zarr_path))
    parser.add_argument("--num_inference_steps", type=int, default=200)

    # chunking hyperparams
    # training uses fixed-horizon sub-chunks; --K is now only
    # the *default n_comp* hint stored in the checkpoint for inference.
    parser.add_argument("--K", type=int, default=model_defaults.K,
                        help="default n_comp at inference (not used during training)")
    parser.add_argument("--h_o", type=int, default=model_defaults.h_o,
                        help="overlap length (frames) between adjacent chunks at inference")
    parser.add_argument("--horizon", type=int, default=train_defaults.horizon,
                        help="fixed sub-chunk horizon (frames). t_max in the model is set to this. "
                             "pick based on avg single-box-delivery length / ~3-4")
    parser.add_argument("--stride", type=int, default=train_defaults.stride,
                        help="stride between successive sub-chunks within a segment. None=horizon//4")

    # main DiT architecture
    parser.add_argument("--hidden_size", type=int, default=model_defaults.hidden_size)
    parser.add_argument("--num_layers", type=int, default=model_defaults.num_layers)
    parser.add_argument("--num_heads", type=int, default=model_defaults.num_heads)
    parser.add_argument("--mlp_ratio", type=float, default=model_defaults.mlp_ratio)
    parser.add_argument("--dropout", type=float, default=model_defaults.dropout)

    # ovlp encoder architecture (CLS-token summary)
    parser.add_argument("--ovlp_hidden_size", type=int, default=model_defaults.ovlp_hidden_size)
    parser.add_argument("--ovlp_depth", type=int, default=model_defaults.ovlp_depth)
    parser.add_argument("--ovlp_num_heads", type=int, default=model_defaults.ovlp_num_heads)

    # inpaint tokens
    parser.add_argument("--inpaint_token_dim", type=int, default=model_defaults.inpaint_token_dim)
    parser.add_argument("--inpaint_token_type", type=str,
                        default=model_defaults.inpaint_token_type,
                        choices=["const", "learn_if_inpt"])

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
   
    parser.add_argument("--tr_ovlp_prob", type=float, default=train_defaults.tr_ovlp_prob,
                        help="P(use ovlp | not all-dropped) per side. paper default 0.5")
    parser.add_argument("--tr_all_drop_prob", type=float, default=train_defaults.tr_all_drop_prob,
                        help="P(no conditioning at all) per side. paper default 0.15")

    # noise scheduler hyperparams (architectural -> must match at eval)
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

    args.zarr_path = os.path.abspath(os.path.expanduser(args.zarr_path))
    args.log_dir = os.path.abspath(os.path.expanduser(args.log_dir))
    args.ckpt_dir = os.path.abspath(os.path.expanduser(args.ckpt_dir))

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    rank, local_rank = init_distributed(args.train_DDP)

    if rank in (0, None):
        print(f"[Config] zarr_path={args.zarr_path}")
        print(f"[Config] K(default n_comp)={args.K}, h_o={args.h_o}, horizon={args.horizon}, stride={args.stride}")
        print(f"[Arch] hidden_size={args.hidden_size}, num_layers={args.num_layers}, num_heads={args.num_heads}")
        print(f"[Arch] ovlp_hidden_size={args.ovlp_hidden_size}, ovlp_depth={args.ovlp_depth}, ovlp_num_heads={args.ovlp_num_heads}")
        print(f"[Train] tr_ovlp_prob={args.tr_ovlp_prob}, tr_all_drop_prob={args.tr_all_drop_prob}")

    model_cfg = ModelConfig(
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        ovlp_hidden_size=args.ovlp_hidden_size,
        ovlp_depth=args.ovlp_depth,
        ovlp_num_heads=args.ovlp_num_heads,
        inpaint_token_dim=args.inpaint_token_dim,
        inpaint_token_type=args.inpaint_token_type,
        num_train_timesteps=args.scheduler_steps,
        beta_schedule=args.scheduler_beta_schedule,
        K=args.K,
        h_o=args.h_o,
        t_max=None,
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
        horizon=args.horizon,
        stride=args.stride,
        tr_ovlp_prob=args.tr_ovlp_prob,
        tr_all_drop_prob=args.tr_all_drop_prob,
    )

    eval_cfg = EvalConfig(
        num_inference_steps=args.num_inference_steps,
        seed=args.seed,
    )

    policy = CompDiffuser(
        model_cfg=model_cfg,
        eval_cfg=eval_cfg,
        rank=rank,
        local_rank=local_rank,
    )

    if rank in (0, None):
        print(f"[Train] Starting CompDiffuser training", flush=True)

    policy.train_compdiffuser(train_cfg)

    if rank in (0, None):
        # model is built lazily inside train_compdiffuser (after t_max is known) so
        # only count params after training has started
        print(f"[Model] trainable params: {count_params(policy.model):,}", flush=True)

    cleanup_distributed()


if __name__ == "__main__":
    main()
