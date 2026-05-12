import argparse
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
import copy
import numpy as np
import torch
import torch.distributed as dist
import gymnasium as gym
from pathlib import Path

from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusion_policy.policy_components.obs_encoder import ResNet18_mod
from diffusion_policy.model.vision.workspace_obs_encoder import WorkspaceObsEncoder

from baselines.DiffusionPolicy.policy import DiffusionUnetImagePolicy
from dataset import Dataset

def build_shape_meta(sample):
    """
    Derive shape_meta from a single Dataset sample.
    Only action shape is needed here; the obs encoder reads shapes directly
    from the obs dict (WorkspaceObsEncoder does not use shape_meta).
    """
    act = sample["action"]
    A = act.shape[-1]
    return {"action": {"shape": (A,)}}

# ──────────────────────────────────────────────
# DDP helpers (mirrors training_two_phase_diffusion.py)
# ──────────────────────────────────────────────

def init_distributed(train_ddp: bool):
    """
    Initialise DDP via SLURM env vars.
    Returns (rank, local_rank), or (None, None) if not using DDP.
    """
    if not train_ddp:
        return None, None

    os.environ.setdefault("MASTER_PORT", "12355")

    rank         = int(os.environ["SLURM_PROCID"])
    world_size   = int(os.environ["WORLD_SIZE"])
    gpus_per_node = int(os.environ["SLURM_GPUS_ON_NODE"])

    assert gpus_per_node == torch.cuda.device_count(), (
        f"gpus_per_node {gpus_per_node} != torch.cuda.device_count {torch.cuda.device_count()}"
    )

    local_rank = rank % gpus_per_node

    # dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    # torch.cuda.set_device(local_rank)
    # torch.backends.cudnn.benchmark = True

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


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train DiffusionPolicy on workspace replay data"
    )

    # distributed
    parser.add_argument("--train_DDP", action="store_true", default=False)

    # reproducibility
    parser.add_argument("--seed", type=int, default=42)

    # data
    parser.add_argument("--zarr_path", type=str, default="data_combined/merged.zarr")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--max_train_episodes", type=int, default=None)
    parser.add_argument("--k_nearest", type=int, default=3,
                        help="K nearest non-target boxes tracked in obs")

    # sequence lengths
    parser.add_argument("--horizon", type=int, default=16,
                        help="Total prediction horizon (obs + action steps)")
    parser.add_argument("--n_obs_steps", type=int, default=4)
    parser.add_argument("--n_action_steps", type=int, default=8)
    parser.add_argument("--num_inference_steps", type=int, default=100)

    # model
    parser.add_argument("--obs_as_global_cond", action="store_true", default=True)
    parser.add_argument("--diffusion_step_embed_dim", type=int, default=256)

    # noise scheduler
    parser.add_argument("--scheduler_steps", type=int, default=100)
    parser.add_argument(
        "--scheduler_beta_schedule",
        type=str,
        default="squaredcos_cap_v2",
        choices=["linear", "scaled_linear", "squaredcos_cap_v2", "sigmoid"],
    )

    # training loop
    parser.add_argument("--epochs", type=int, default=1) # 1000 later
    parser.add_argument("--batch_size", type=int, default=1024) # 64 later
    parser.add_argument("--num_workers", type=int,
                        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "0")))
    parser.add_argument("--val_every", type=int, default=1)
    parser.add_argument("--sample_every", type=int, default=5)
    parser.add_argument("--ckpt_every", type=int, default=50)

    # logging / checkpointing
    parser.add_argument("--log_dir", type=str, default="logs/diffusion_policy")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints/diffusion_policy")

    args = parser.parse_args()

    # ── seeds ──
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # ── paths ──
    args.zarr_path = os.path.abspath(os.path.expanduser(args.zarr_path))
    args.log_dir   = os.path.abspath(os.path.expanduser(args.log_dir))
    args.ckpt_dir  = os.path.abspath(os.path.expanduser(args.ckpt_dir))
    os.makedirs(args.log_dir,  exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    # ── DDP ──
    # rank, local_rank = init_distributed(args.train_DDP)
    rank = None
    local_rank = None
    if rank in (0, None):
        print(f"[Config] zarr_path      = {args.zarr_path}")
        print(f"[Config] horizon        = {args.horizon}")
        print(f"[Config] n_obs_steps    = {args.n_obs_steps}")
        print(f"[Config] n_action_steps = {args.n_action_steps}")

    # ── dataset ──
    dataset = Dataset(
        zarr_path=args.zarr_path,
        horizon=args.horizon,
        n_obs=args.n_obs_steps,
        k_nearest=args.k_nearest,
        pad_before=args.n_obs_steps - 1,
        pad_after=args.n_action_steps - 1,
        seed=args.seed,
        val_ratio=args.val_ratio,
        max_train_episodes=args.max_train_episodes,
    )

    # infer shape_meta and obs geometry from the first sample
    sample = dataset[0]
    shape_meta = build_shape_meta(sample)

    obs = sample["obs"]
    _, C, H, W       = obs["image"].shape         # (T, C, H, W)
    _, H_m, W_m      = obs["static_map"].shape    # (1, H_m, W_m)
    rgb_feat_dim      = 64                         # SpatialSoftmax output: 32 kp × 2

    if rank in (0, None):
        print(f"[Data]   dataset size    = {len(dataset)}")
        print(f"[Data]   obs image shape = ({C}, {H}, {W})")
        print(f"[Data]   occ map shape   = ({H_m}, {W_m})")
        print(f"[Data]   action dim      = {shape_meta['action']['shape'][0]}")

    # ── obs encoder ──
    observation_space = gym.spaces.Box(low=0, high=255, shape=(C, H, W), dtype=np.uint8)
    rgb_backbone = ResNet18_mod(observation_space=observation_space)
    obs_encoder = WorkspaceObsEncoder(
        rgb_model=rgb_backbone,
        rgb_feat_dim=rgb_feat_dim,
        map_h=H_m,
        map_w=W_m,
        n_obs_steps=args.n_obs_steps,
        k_nearest=args.k_nearest,
        n_skills=2,
        map_feat_dim=64,
        skill_embed_dim=16,
        output_dim=512,
    )

    # ── noise scheduler ──
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=args.scheduler_steps,
        beta_schedule=args.scheduler_beta_schedule,
    )

    # ── policy ──
    policy = DiffusionUnetImagePolicy(
        shape_meta=shape_meta,
        noise_scheduler=noise_scheduler,
        obs_encoder=obs_encoder,
        horizon=args.horizon,
        n_action_steps=args.n_action_steps,
        n_obs_steps=args.n_obs_steps,
        num_inference_steps=args.num_inference_steps,
        obs_as_global_cond=args.obs_as_global_cond,
        diffusion_step_embed_dim=args.diffusion_step_embed_dim,
        rank=rank,
        local_rank=local_rank,
        seed=args.seed,
    )

    if rank in (0, None):
        enc_params = count_params(policy.obs_encoder)
        mdl_params = count_params(policy.model)
        print(f"[Model] trainable params (encoder): {enc_params:,}", flush=True)
        print(f"[Model] trainable params (UNet):    {mdl_params:,}", flush=True)
        print(f"[Model] trainable params (total):   {enc_params + mdl_params:,}", flush=True)
        print(f"[Train] Starting DiffusionPolicy training", flush=True)

    policy.train(
        dataset=dataset,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_every=args.val_every,
        sample_every=args.sample_every,
        chkpoint_every=args.ckpt_every,
        run_dir=args.log_dir,
        chkpoint_dir=args.ckpt_dir,
    )

    # cleanup_distributed()


if __name__ == "__main__":
    main()
