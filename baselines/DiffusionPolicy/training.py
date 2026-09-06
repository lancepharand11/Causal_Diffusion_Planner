import argparse
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
import copy
import datetime
import numpy as np
import torch
import torch.distributed as dist
import gymnasium as gym
from pathlib import Path

from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from baselines.DiffusionPolicy.diffusion_policy.policy_components.obs_encoder import ResNet18_mod
from baselines.DiffusionPolicy.diffusion_policy.model.vision.workspace_obs_encoder import WorkspaceObsEncoder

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

    # 60-min watchdog: zarr load + first val pass can easily exceed the 10-min default
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size,
                            timeout=datetime.timedelta(minutes=60))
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
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--max_train_episodes", type=int, default=None)
    parser.add_argument("--k_nearest", type=int, default=3,
                        help="K nearest non-target boxes tracked in obs")

    # sequence lengths
    parser.add_argument("--horizon", type=int, default=16,
                        help="Total prediction horizon (obs + action steps)")
    parser.add_argument("--n_obs_steps", type=int, default=4)
    parser.add_argument("--n_action_steps", type=int, default=8)
    # DDIM -> far fewer steps than the 200 DDPM needed
    parser.add_argument("--num_inference_steps", type=int, default=100)

    # model
    parser.add_argument("--obs_as_global_cond", action="store_true", default=True)
    parser.add_argument("--diffusion_step_embed_dim", type=int, default=256)
    parser.add_argument("--no_image_obs", action="store_true", default=False,
                        help="Train without RGB images (drops ResNet backbone, "
                             "skips rgb load from zarr). All other conditioning "
                             "terms are kept.")

    # noise scheduler
    parser.add_argument("--scheduler_steps", type=int, default=1000)
    parser.add_argument("--prediction_type", type=str, default="v_prediction",
                        choices=["epsilon", "sample", "v_prediction"])
    parser.add_argument(
        "--scheduler_beta_schedule",
        type=str,
        default="squaredcos_cap_v2",
        choices=["linear", "scaled_linear", "squaredcos_cap_v2", "sigmoid"],
    )

    # training loop
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int,
                        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "0")))
    parser.add_argument("--pin_memory", action="store_true", default=False)
    parser.add_argument("--val_every", type=int, default=10)
    parser.add_argument("--sample_every", type=int, default=10)
    parser.add_argument("--ckpt_every", type=int, default=20)

    # logging / checkpointing
    parser.add_argument("--log_dir", type=str, default="logs/diffusion_policy")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints/diffusion_policy")

    # env yaml -> geometry for segmented movable map + EDT
    parser.add_argument("--env_config_path", type=str,
                        default="envs_training/training_offline_methods/config.yaml")
    parser.add_argument("--morph_aug_prob", type=float, default=0.4)
    parser.add_argument("--morph_aug_kernel", type=int, default=3)
    parser.add_argument("--goal_exclusion_radius", type=float, default=0.1,
                        help="clear a free disk of this radius (m) at the goal in the static map")
    parser.add_argument("--pose_jitter_xy_std", type=float, default=0.005)
    parser.add_argument("--pose_jitter_angle_std", type=float, default=0.05)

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
    rank, local_rank = init_distributed(args.train_DDP)
    if rank in (0, None):
        print(f"[Config] zarr_path      = {args.zarr_path}")
        print(f"[Config] horizon        = {args.horizon}")
        print(f"[Config] n_obs_steps    = {args.n_obs_steps}")
        print(f"[Config] n_action_steps = {args.n_action_steps}")

    # ── env geometry (for segmented movable map + EDT in dataset) ──
    # ! IMP: derive shapes from yaml so policy + DDP wrap happen before the
    # heavy zarr load. Mirror trajectory_planner ordering. If dataset[0] runs
    # pre-DDP, ranks desync (zarr I/O + pygame rasterization) and NCCL
    # _verify_param_shape_across_processes times out at DDP wrap.
    import yaml
    env_cfg_path = os.path.abspath(os.path.expanduser(args.env_config_path))
    with open(env_cfg_path, 'r') as f:
        env_cfg = yaml.safe_load(f)
    robot_body_polys = [env_cfg['robot']['vertices']]
    robot_body_polys.extend(env_cfg['robot']['wheel_vertices'])
    robot_body_polys.append(env_cfg['robot']['front_bumper_vertices'])
    box_half_extent = float(env_cfg['box']['length']) / 2.0
    occ_size = int(env_cfg['occ']['local_map_pixel_width'])
    local_map_width = float(env_cfg['occ']['local_map_width'])
    local_image_width = float(env_cfg['occ']['local_image_width'])
    render_scale = float(env_cfg['render_scale'])
    occ_ppm = occ_size / local_map_width
    robot_radius_px = max(1, int(round(float(env_cfg['robot']['bumper_width']) / 2.0 * occ_ppm)))

    # rgb crop matches collector._build_local_rgb (and MultiBoxTestEnv.get_local_rgb):
    # crop_px = round(local_image_width * render_scale)
    C, H, W = 3, int(round(local_image_width * render_scale)), int(round(local_image_width * render_scale))
    H_m, W_m = occ_size, occ_size
    # static_map gets the EDT channel because robot_radius_px is set;
    # movable_map is the 3-channel segmented map because robot_body_polys + box_half_extent are set.
    static_n_ch, movable_n_ch = 2, 3
    rgb_feat_dim = 64  # SpatialSoftmax: 32 kp * 2

    if rank in (0, None):
        print(f"[Data]   obs image shape    = ({C}, {H}, {W})")
        print(f"[Data]   static_map shape   = ({static_n_ch}, {H_m}, {W_m})")
        print(f"[Data]   movable_map shape  = ({movable_n_ch}, {H_m}, {W_m})")

    # ── obs encoder ──
    if args.no_image_obs:
        rgb_backbone = None
        if rank in (0, None):
            print("[Model] no_image_obs=True -> dropping RGB ResNet backbone")
    else:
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
        static_map_n_channels=static_n_ch,
        movable_map_n_channels=movable_n_ch,
        no_image_obs=args.no_image_obs,
    )

    # ── noise scheduler ──
    # ! prediction_type is baked into the checkpoint -> EvalConfig must match at eval
    noise_scheduler = DDIMScheduler(
        num_train_timesteps=args.scheduler_steps,
        beta_schedule=args.scheduler_beta_schedule,
        clip_sample=False,
        prediction_type=args.prediction_type,
    )

    # ── policy (DDP wrap happens inside this ctor) ──
    shape_meta = {"action": {"shape": (4,)}}  # robot_4d = [x, y, sin(theta), cos(theta)]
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
        k_nearest=args.k_nearest,
        rank=rank,
        local_rank=local_rank,
        seed=args.seed,
        no_image_obs=args.no_image_obs,
    )

    if rank in (0, None):
        enc_params = count_params(policy.obs_encoder)
        mdl_params = count_params(policy.model)
        print(f"[Model] trainable params (encoder): {enc_params:,}", flush=True)
        print(f"[Model] trainable params (UNet):    {mdl_params:,}", flush=True)
        print(f"[Model] trainable params (total):   {enc_params + mdl_params:,}", flush=True)
        print(f"[Train] Starting DiffusionPolicy training", flush=True)

    # ── dataset (after DDP wrap so heavy zarr/pygame I/O can't desync ranks) ──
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
        robot_radius_px=robot_radius_px,
        robot_body_polys=robot_body_polys,
        box_half_extent=box_half_extent,
        goal_render_half=box_half_extent,
        occ_size=occ_size,
        local_map_width=local_map_width,
        morph_aug_prob=args.morph_aug_prob,
        morph_aug_kernel=args.morph_aug_kernel,
        pose_jitter_xy_std=args.pose_jitter_xy_std,
        pose_jitter_angle_std=args.pose_jitter_angle_std,
        goal_exclusion_radius=args.goal_exclusion_radius,
        no_image_obs=args.no_image_obs,
    )
    if rank in (0, None):
        print(f"[Data]   dataset size       = {len(dataset)}")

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
        pin_memory=args.pin_memory,
    )

    cleanup_distributed()


if __name__ == "__main__":
    main()
