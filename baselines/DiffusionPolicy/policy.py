import os
from datetime import datetime
from typing import Dict
import numpy as np
from pathlib import Path
import copy
import gymnasium as gym
from itertools import chain
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from dataclasses import dataclass
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from baselines.DiffusionPolicy.diffusion_policy.policy_components.obs_encoder import ResNet18_mod
from baselines.DiffusionPolicy.diffusion_policy.model.vision.workspace_obs_encoder import WorkspaceObsEncoder
from baselines.DiffusionPolicy.dataset import Dataset

from baselines.DiffusionPolicy.diffusion_policy.model.common.normalizer import LinearNormalizer
from baselines.DiffusionPolicy.diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from baselines.DiffusionPolicy.diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from baselines.DiffusionPolicy.diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
from baselines.DiffusionPolicy.diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
# from diffusion_policy.model.diffusion.ema_model import EMAModel
# from diffusion_policy.model.common.lr_scheduler import get_scheduler
from trajectory_planner.planner_components.lr_scheduler import get_scheduler
from trajectory_planner.planner_components.ema_model import EMAModel


@dataclass
class EvalConfig:
    zarr_path: Path = Path("data_combined/merged.zarr")
    env_config_path: str = "envs_training/training_offline_methods/config.yaml"
    horizon: int = 16
    n_obs_steps: int = 4
    n_action_steps: int = 8
    obs_as_global_cond: bool = True
    # scheduler_steps: int = 1000  # ! not used
    scheduler_beta_schedule: str = "squaredcos_cap_v2"
    num_train_timesteps:  int = 1000

    # DDIM now
    num_inference_steps: int = 100
    prediction_type: str = "v_prediction"
    ddim_eta: float = 0.0
    seed: int = 42
    action_dim: int = 4
    k_nearest: int = 3
    # ! must match the Dataset value the checkpoint was trained with, or the static
    # map differs between train and eval
    goal_exclusion_radius: float = 0.1

class DiffusionUnetImagePolicy:
    # from https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/policy/diffusion_unet_image_policy.py
    def __init__(self,
            shape_meta: dict,
            noise_scheduler: DDIMScheduler,
            obs_encoder: MultiImageObsEncoder,
            horizon,
            n_action_steps,
            n_obs_steps,
            num_inference_steps=None,
            obs_as_global_cond=True,
            diffusion_step_embed_dim=256,
            down_dims=(256,512,1024),
            kernel_size=5,
            n_groups=8,
            k_nearest=3,
            cond_predict_scale=True,
            rank=None,
            local_rank=None,
            seed: int = 42,
            no_image_obs: bool = True,
            # parameters passed to scheduler.step
            **kwargs):
        # set device using local rank
        if rank is not None and local_rank is not None:
            self.device = torch.device(f"cuda:{local_rank}")
            self.local_rank = local_rank
            self.rank = rank
        else:
            self.rank = None
            self.local_rank = None
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # self.device = torch.device("mps")

        # for autocast
        if self.device.type == 'cuda':
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif self.device.type == 'mps':
            self.amp_dtype = torch.float16
        else:  # cpu
            self.amp_dtype = torch.bfloat16

        # parse shapes
        action_shape = shape_meta['action']['shape']
        assert len(action_shape) == 1
        action_dim = action_shape[0]
        # get feature dim
        obs_feature_dim = obs_encoder.output_shape()[0]

        # create diffusion model
        input_dim = action_dim + obs_feature_dim
        global_cond_dim = None
        if obs_as_global_cond:
            input_dim = action_dim
            # WorkspaceObsEncoder aggregates temporal context internally,
            # so its output is already the full conditioning vector.
            if getattr(obs_encoder, 'handles_temporal', False):
                global_cond_dim = obs_feature_dim
            else:
                global_cond_dim = obs_feature_dim * n_obs_steps

        model = ConditionalUnet1D(
            input_dim=input_dim,
            local_cond_dim=None,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale
        )

        self.obs_encoder = obs_encoder.to(self.device)
        model = model.to(self.device)
        # ema kept on the unwrapped module so saved keys never carry a 'module.' prefix
        self.ema_model = copy.deepcopy(model).to(self.device)

        # multi-gpu setup
        if self.rank is not None and self.local_rank is not None:
            self.model = DDP(model, device_ids=[self.local_rank],
                             output_device=self.local_rank,
                             find_unused_parameters=True)
        else:
            self.model = model

        self.noise_scheduler = noise_scheduler
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0 if obs_as_global_cond else obs_feature_dim,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False
        )

        # NOTE: End-to-end training so include encoder params too
        params = chain(self.model.parameters(), self.obs_encoder.parameters())
        self.optimizer = torch.optim.AdamW(params, lr=1.0e-4, betas=(0.95, 0.999), weight_decay=1.0e-3)
        optimizer_to(self.optimizer, self.device)

        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.k_nearest = k_nearest
        self.n_future_steps = self.horizon - self.n_obs_steps
        self.seed = seed
        self.no_image_obs = bool(no_image_obs)
        _policy_only_keys = {'seed', 'ddim_eta', 'grad_max_norm', 'n_refine_steps',
                             'refine_t_frac', 'n_future_steps'}
        self.kwargs = {k: v for k, v in kwargs.items() if k not in _policy_only_keys}

        self.ddim_eta = float(kwargs.get('ddim_eta', 0.0))

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

        # arch hparams stashed for checkpoint -> from_checkpoint rebuild
        # ! IMP: must contain every kwarg ConditionalUnet1D needs at construction time
        self.arch_hparams = {
            'horizon': horizon,
            'n_action_steps': n_action_steps,
            'n_obs_steps': n_obs_steps,
            'num_inference_steps': num_inference_steps,
            'obs_as_global_cond': obs_as_global_cond,
            'diffusion_step_embed_dim': diffusion_step_embed_dim,
            'down_dims': tuple(down_dims),
            'kernel_size': kernel_size,
            'n_groups': n_groups,
            'k_nearest': k_nearest,
            'cond_predict_scale': cond_predict_scale,
            'no_image_obs': self.no_image_obs,
        }

        # seeded RNG for reproducible noise sampling (pattern from diffusion_core.py)
        self.g = torch.Generator(device=str(self.device))
        self.g.manual_seed(self.seed + (self.rank or 0))
    
    @classmethod
    def from_checkpoint(cls,
                        diff_model_path: str,
                        eval_cfg: EvalConfig,
                        trained_DDP: bool = False
                        ):
        # peek at checkpoint to recover architecture hyperparams (if saved)
        diff_ckpt = torch.load(os.path.expanduser(diff_model_path), map_location="cpu")
        arch_hp = dict(diff_ckpt.get("arch_hparams", {}))

        # ! architecture is baked into the weights -> take it from the checkpoint.
        # eval_cfg is only the fallback for legacy ckpts with no arch_hparams. taking
        # eval_cfg first meant a ckpt trained with k_nearest=5 failed to load against
        # the k_nearest=3 default. num_inference_steps stays on eval_cfg -> sampling knob
        ck = {}
        for k in ('horizon', 'n_action_steps', 'n_obs_steps', 'k_nearest'):
            ck[k] = arch_hp.get(k, getattr(eval_cfg, k))
            if k in arch_hp and arch_hp[k] != getattr(eval_cfg, k):
                print(f"[from_checkpoint] {k}: using ckpt value {arch_hp[k]} "
                      f"(eval_cfg says {getattr(eval_cfg, k)})")

        # ! arch_hparams can still be wrong: training.py used to build obs_encoder with
        # args.k_nearest but not pass it to the policy, so the saved value was the
        # default 3 while the weights were K. the mixer weight is (K, K) -> read the
        # truth off the tensor and let it win
        _enc_sd = diff_ckpt.get("obs_encoder", {})
        for _k, _v in _enc_sd.items():
            if _k.endswith("box_mixer.mixer_blocks.0.tokens_mlp.0.weight"):
                k_w = int(_v.shape[0])
                if k_w != ck['k_nearest']:
                    print(f"[from_checkpoint] k_nearest: weights say {k_w}, "
                          f"arch_hparams says {ck['k_nearest']} -> using {k_w}")
                    ck['k_nearest'] = k_w
                break

        # keys already supplied explicitly below are dropped to avoid duplicate kwargs
        for k in ('horizon', 'n_action_steps', 'n_obs_steps',
                  'num_inference_steps', 'k_nearest'):
            arch_hp.pop(k, None)
        no_image_obs = bool(arch_hp.get('no_image_obs', False))

        noise_scheduler = DDIMScheduler(
            num_train_timesteps=eval_cfg.num_train_timesteps,
            beta_schedule=eval_cfg.scheduler_beta_schedule,
            clip_sample=False,
            prediction_type=eval_cfg.prediction_type,
        )

        act_shape = {"action": {"shape": (eval_cfg.action_dim,)}}

        # derive shapes from env yaml so we don't need to load the training zarr at eval time
        import yaml
        with open(os.path.expanduser(eval_cfg.env_config_path), 'r') as f:
            env_cfg = yaml.safe_load(f)
        local_image_width = float(env_cfg['occ']['local_image_width'])
        render_scale = float(env_cfg['render_scale'])
        crop_px = int(round(local_image_width * render_scale))
        C, H, W = 3, crop_px, crop_px
        H_m = W_m = int(env_cfg['occ']['local_map_pixel_width'])
        # static_map gets EDT channel; movable_map is 3-ch segmented (matches dataset config)
        static_n_ch, movable_n_ch = 2, 3

        if no_image_obs:
            rgb_backbone = None
        else:
            observation_space = gym.spaces.Box(low=0, high=255, shape=(C, H, W), dtype=np.uint8)
            rgb_backbone = ResNet18_mod(observation_space=observation_space)
        obs_encoder = WorkspaceObsEncoder(
            rgb_model=rgb_backbone,
            rgb_feat_dim=64,
            map_h=H_m,
            map_w=W_m,
            n_obs_steps=ck['n_obs_steps'],
            k_nearest=ck['k_nearest'],
            n_skills=2,
            map_feat_dim=64,
            skill_embed_dim=16,
            output_dim=512,
            static_map_n_channels=static_n_ch,
            movable_map_n_channels=movable_n_ch,
            no_image_obs=no_image_obs,
        )

        policy = cls(
            noise_scheduler=noise_scheduler,
            n_obs_steps=ck['n_obs_steps'],
            num_inference_steps=eval_cfg.num_inference_steps,
            seed=eval_cfg.seed,
            shape_meta=act_shape,
            obs_encoder=obs_encoder,
            horizon=ck['horizon'],
            n_action_steps=ck['n_action_steps'],
            k_nearest=ck['k_nearest'],
            **arch_hp,
        )

        # for DDP training, there's a wrapper 'module.' prefix to remove
        from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
        def _strip_module_prefix(sd):
            consume_prefix_in_state_dict_if_present(sd, prefix="module.")
            return sd

        # move checkpoint tensors to policy device
        def _to_device(sd):
            return {k: v.to(policy.device) if isinstance(v, torch.Tensor) else v for k, v in sd.items()}

        diff_state = _to_device(diff_ckpt["model"])
        if trained_DDP:
            diff_state = _strip_module_prefix(diff_state)
        policy.model.load_state_dict(diff_state)

        ema_state = _to_device(diff_ckpt["ema_model"])
        if trained_DDP:
            ema_state = _strip_module_prefix(ema_state)
        policy.ema_model.load_state_dict(ema_state)

        if "obs_encoder" in diff_ckpt:
            enc_state = _to_device(diff_ckpt["obs_encoder"])
            if trained_DDP:
                enc_state = _strip_module_prefix(enc_state)
            policy.obs_encoder.load_state_dict(enc_state)

        if "normalizer" in diff_ckpt:
            policy.normalizer.load_state_dict(diff_ckpt["normalizer"])
        else:
            raise ValueError("Expected normalizer to be apart of dict")

        if "optimizer" in diff_ckpt:
            policy.optimizer.load_state_dict(diff_ckpt["optimizer"])
            # optimizer.load_state_dict puts state tensors on the saved device (cpu) -
            # walk the nested state and move them to policy.device
            optimizer_to(policy.optimizer, policy.device)

        # robot_traj and action share fit stats; alias so old checkpoints that only
        # registered one of them still load. target_traj now has its own fit (box xy
        # stats), so the old target_traj <- goal_pose alias is gone.
        if ('robot_traj' not in policy.normalizer.params_dict
                and 'action' in policy.normalizer.params_dict):
            policy.normalizer.params_dict['robot_traj'] = policy.normalizer.params_dict['action']
        if ('action' not in policy.normalizer.params_dict
                and 'robot_traj' in policy.normalizer.params_dict):
            policy.normalizer.params_dict['action'] = policy.normalizer.params_dict['robot_traj']

        policy.normalizer.to(policy.device)

        return policy

    # ========= inference  ============
    def conditional_sample(self,
            condition_data, condition_mask,
            local_cond=None, global_cond=None,
            generator=None,
            use_ema=True,
            # keyword arguments to scheduler.step
            **kwargs
            ):
        if use_ema:
            model = self.ema_model
        else:
            model = self.model.module if isinstance(self.model, DDP) else self.model
        scheduler = self.noise_scheduler

        if generator is None:
            generator = self.g

        trajectory = torch.randn(
            size=condition_data.shape,
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator)

        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            trajectory[condition_mask] = condition_data[condition_mask]

            model_output = model(trajectory, t,
                local_cond=local_cond, global_cond=global_cond)

            trajectory = scheduler.step(
                model_output, t, trajectory,
                eta=self.ddim_eta,
                generator=generator,
                **kwargs
                ).prev_sample

        trajectory[condition_mask] = condition_data[condition_mask]

        return trajectory


    # only these obs keys have a fit normalizer
    _NORM_KEYS = ('image', 'robot_traj', 'target_traj', 'goal_pose', 'movable_positions')

    def _normalize_obs(self, raw_obs: dict) -> dict:
        """Normalize only the fields registered in the normalizer; everything else passes through."""
        to_norm = {k: raw_obs[k] for k in self._NORM_KEYS if k in raw_obs}
        nobs = dict(raw_obs)
        nobs.update(self.normalizer.normalize(to_norm))
        return nobs

    def _encode_obs(self, nobs: dict, batch_size: int) -> torch.Tensor:
        """
        Encode normalised obs dict → global conditioning vector (B, global_cond_dim).

        WorkspaceObsEncoder (handles_temporal=True):
            Receives each field sliced to n_obs_steps along dim-1 (time-series
            fields) or as-is (snapshot fields — no time dim).
            Returns (B, output_dim) directly.

        Legacy MultiImageObsEncoder:
            All fields flattened to (B*To, ...) then reshaped to (B, To*feat_dim).
        """
        To = self.n_obs_steps
        if getattr(self.obs_encoder, 'handles_temporal', False):
            # Time-series fields have a leading T dimension; snapshot fields don't.
            _TIME_SERIES = {'image', 'robot_traj', 'target_traj'}
            this_nobs = {
                k: (v[:, :To] if k in _TIME_SERIES else v)
                for k, v in nobs.items()
            }
            return self.obs_encoder(this_nobs)          # (B, output_dim)
        else:
            # Original path: slice + flatten every field uniformly.
            this_nobs = dict_apply(
                nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            return nobs_features.reshape(batch_size, -1)  # (B, To*feat_dim)

    @torch.no_grad()
    def sample_future_poses(self,
                            robot_history_norm: torch.Tensor,
                            target_history_norm: torch.Tensor,
                            target_pose: torch.Tensor,
                            goal_pose: torch.Tensor,
                            robot_pose: torch.Tensor,
                            movable_positions: torch.Tensor,
                            static_map: torch.Tensor,
                            movable_map: torch.Tensor,
                            box_mask: torch.Tensor,
                            skill_token: torch.Tensor,
                            image: torch.Tensor = None,
                            use_ema: bool = True,
                            generator=None,
                            # guidance params
                            apply_guidance: bool = False,
                            **_ignored,
                            ):
        if not self.no_image_obs and image is None:
            raise ValueError(
                "DiffusionPolicy.sample_future_poses requires `image` unless "
                "the policy was trained with no_image_obs=True. Capture RGB via "
                "obs_builder.append_to_buffer(rgb_image=...) and pass "
                "image=obs['image'] from the test env."
            )

        # static_map and movable_map are binary inputs so no norm
        # only image + goal_pose still need norm (image only when used)
        to_norm = {'goal_pose': goal_pose}
        if not self.no_image_obs:
            to_norm['image'] = image
        npart = self.normalizer.normalize(to_norm)

        nobs = {
            'robot_traj': robot_history_norm,  # (B, To, 4) pre-normalized
            'target_traj': target_history_norm,  # (B, To, 2) pre-normalized
            'goal_pose': npart['goal_pose'],
            'static_map': static_map,  # (B, C, H, W) raw [0, 1]
            'movable_map': movable_map,  # (B, C, H, W) raw [0, 1]
            'movable_positions': movable_positions,  # (B, K, To, 2) pre-normalized
            'box_mask': box_mask,
            'skill_token': skill_token,
        }
        if not self.no_image_obs:
            nobs['image'] = npart['image']

        B = robot_history_norm.shape[0]
        T = self.horizon
        Da = self.action_dim
        Do = self.obs_feature_dim
        To = self.n_obs_steps

        # build input
        device = self.device
        # handle different ways of passing observation
        local_cond = None
        global_cond = None
        if self.obs_as_global_cond:
            global_cond = self._encode_obs(nobs, B)
            # print("global_cond stats:", global_cond.mean().item(), global_cond.std().item(),
            #       global_cond.min().item(), global_cond.max().item())
            dtype = global_cond.dtype
            cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        else:
            nobs_features = self._encode_obs(nobs, B)           # (B, Do)
            dtype = nobs_features.dtype
            nobs_features = nobs_features.unsqueeze(1).expand(-1, To, -1)  # (B, To, Do)
            cond_data = torch.zeros(size=(B, T, Da+Do), device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            cond_data[:,:To,Da:] = nobs_features
            cond_mask[:,:To,Da:] = True
        
        # run sampling
        nsample = self.conditional_sample(
            cond_data,
            cond_mask,
            local_cond=local_cond,
            global_cond=global_cond,
            generator=generator,
            use_ema=use_ema,
            **self.kwargs)

        # unnormalize prediction
        naction_pred = nsample[...,:Da]
        return naction_pred, None

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch, model=None):
        device = self.device
        if model is None:
            model = self.model
        # normalize input
        assert 'valid_mask' not in batch
        nobs = self._normalize_obs(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action'])
        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]

        # handle different ways of passing observation
        local_cond = None
        global_cond = None
        trajectory = nactions
        cond_data = trajectory

        if self.obs_as_global_cond:
            global_cond = self._encode_obs(nobs, batch_size)
        else:
            Do = self.obs_feature_dim
            nobs_features = self._encode_obs(nobs, batch_size)         # (B, Do)
            nobs_features = nobs_features.unsqueeze(1).expand(-1, horizon, -1)
            cond_data = torch.cat([nactions, nobs_features], dim=-1)
            trajectory = cond_data.detach()
        
        # generate impainting mask
        condition_mask = self.mask_generator(trajectory.shape)

        # Sample noise that we'll add to the images
        # use the seeded per-process generator for reproducible noise
        noise = torch.randn(trajectory.shape, device=trajectory.device, generator=self.g)
        bsz = trajectory.shape[0]
        # Sample a random timestep for each image
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (bsz,), device=trajectory.device, generator=self.g,
        ).long()
        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_trajectory = self.noise_scheduler.add_noise(
            trajectory, noise, timesteps)

        # compute loss mask
        loss_mask = ~condition_mask
        # only interested in preds on the future
        loss_mask[:, :self.n_obs_steps, :] = False

        # apply conditioning
        noisy_trajectory[condition_mask] = cond_data[condition_mask]

        # Predict the noise residual
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        elif pred_type == 'v_prediction':
            target = self.noise_scheduler.get_velocity(trajectory, noise, timesteps)
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
            pred = model(noisy_trajectory, timesteps,
                local_cond=local_cond, global_cond=global_cond)
            loss = F.mse_loss(pred, target, reduction='none')
            loss_mask = loss_mask.to(loss.device).type(loss.dtype)
            loss = (loss * loss_mask).sum() / loss_mask.sum().clamp(min=1.0)
        return loss
    
    def train(self,
            dataset : Dataset,
            num_epochs=1000,
            batch_size=1,
            num_workers=4,
            val_every=1,
            sample_every=5,
            chkpoint_every=50,
            run_dir="runs",
            chkpoint_dir="checkpoints",
            pin_memory=False):
        """
        - sample_every : eval policy and look at the action preds
        Based on https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/workspace/train_diffusion_unet_image_workspace.py
        """
        os.makedirs(chkpoint_dir, exist_ok=True)

        pin = bool(pin_memory) and (self.device.type == 'cuda')

        if self.rank is not None and self.local_rank is not None:
            train_sampler = torch.utils.data.distributed.DistributedSampler(dataset,
                                                                            num_replicas=dist.get_world_size(),
                                                                            rank=self.rank,
                                                                            drop_last=True)
            train_dataloader = DataLoader(dataset,
                                        batch_size=batch_size,
                                        sampler=train_sampler,
                                        num_workers=num_workers,
                                        shuffle=False,
                                        pin_memory=pin)
        else:
            train_sampler = None
            train_dataloader = DataLoader(dataset,
                                        batch_size=batch_size,
                                        num_workers=num_workers,
                                        shuffle=False,
                                        pin_memory=pin)

        normalizer = dataset.get_normalizer()
        num_batches = len(train_dataloader)

        # config the validation set
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset,
                                    batch_size=batch_size,
                                    num_workers=num_workers,
                                    shuffle=False,
                                    pin_memory=pin)

        self.set_normalizer(normalizer)

        # ! they used a last_epoch arg here
        # NOTE: num_training_steps is used to derive the learning rate schedule
        total_train_steps = len(train_dataloader) * num_epochs
        lr_scheduler = get_scheduler(
            "cosine", self.optimizer, num_warmup_steps=int(0.05 * total_train_steps),
            num_training_steps=total_train_steps,
        )

        # config ema copy
        ema = EMAModel(self.ema_model, power=0.75)

        # unwrap DDP once (used for ema source and any module-level state dict access)
        raw_model = self.model.module if isinstance(self.model, DDP) else self.model

        # tensorboard logging and chk point dir
        # generate run_name on rank 0 and broadcast so checkpoint paths are consistent across ranks
        run_name = datetime.now().strftime("%Y%m%d-%H%M")
        if dist.is_available() and dist.is_initialized():
            name_list = [run_name] if self.rank == 0 else [None]
            dist.broadcast_object_list(name_list, src=0)
            run_name = name_list[0]
        writer = SummaryWriter(log_dir=os.path.join(run_dir, run_name))
        chkpoint_run_dir = os.path.join(chkpoint_dir, run_name)
        os.makedirs(chkpoint_run_dir, exist_ok=True)

        device = self.device
        print(f"Using device: {device}")
        self.model.to(device)
        self.obs_encoder.to(device)
        self.ema_model.to(device)
        self.normalizer.to(device)
        optimizer_to(self.optimizer, device)

        # save batch for sampling
        train_sampling_batch = None
        global_step = 0

        for epoch in range(num_epochs):
            self.model.train()
            self.obs_encoder.train()
            train_losses = []
            show_bar = (epoch % 10 == 0)
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            for batch_idx, batch in enumerate(train_dataloader):
                # device transfer
                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                if train_sampling_batch is None:
                    train_sampling_batch = batch

                # compute loss
                loss = self.compute_loss(batch)
                loss.backward()

                # step optimizer
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()

                # update ema - only need one process to update
                if self.rank in (0, None):
                    ema.step(raw_model)

                # logs
                loss_val = float(loss.detach().cpu())
                train_losses.append(loss_val)

                # per-step logging
                writer.add_scalar("train/batch_loss", loss_val, global_step)
                writer.add_scalar("train/lr", self.optimizer.param_groups[0]['lr'], global_step)

                global_step += 1

            # epoch average
            train_loss = np.mean(train_losses)
            writer.add_scalar("train/epoch_avg_loss", train_loss, epoch)

            if (self.rank in (0, None)) and show_bar:
                print(f"Epoch {epoch} Average Train loss: {train_loss:.4f}")

            # ****** validation for the epoch ********
            val_loss = None
            self.model.eval()
            self.ema_model.eval()
            self.obs_encoder.eval()

            if (epoch % val_every) == 0:
                with torch.no_grad():
                    val_batch_losses = []
                    val_ema_batch_losses = []

                    for vbatch_idx, vbatch in enumerate(val_dataloader):
                        vbatch = dict_apply(vbatch, lambda x: x.to(self.device, non_blocking=True))
                        vloss_model = self.compute_loss(vbatch, model=raw_model)
                        vloss_ema_model = self.compute_loss(vbatch, model=self.ema_model)
                        val_batch_losses.append(float(vloss_model.detach().cpu()))
                        val_ema_batch_losses.append(float(vloss_ema_model.detach().cpu()))
                    if val_batch_losses:
                        val_loss = np.mean(val_batch_losses, axis=0)
                        val_ema_loss = np.mean(val_ema_batch_losses, axis=0)
                        writer.add_scalar("val/avg_loss", val_loss, epoch)
                        writer.add_scalar("val/avg_loss_ema_model", val_ema_loss, epoch)

                        if self.rank in (0, None):
                            print(f"Epoch {epoch} Average Val loss: {val_loss:.4f}, Average Val EMA loss: {val_ema_loss:.4f}")

            # ****** checkpointing ***********
            if (epoch % chkpoint_every) == 0:
                ckpt_path = os.path.join(chkpoint_run_dir, f"epoch_{epoch:04d}.pt")

                # sync before and after a save
                if dist.is_available() and dist.is_initialized():
                    dist.barrier()

                if self.rank in (0, None):
                    # only save from one process (they share the same params across processes)
                    torch.save({
                        "epoch": epoch,
                        "global_step": global_step,
                        "model": raw_model.state_dict(),
                        "ema_model": self.ema_model.state_dict(),
                        "obs_encoder": self.obs_encoder.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "normalizer": self.normalizer.state_dict(),
                        # ! IMP: arch_hparams must be present for from_checkpoint to rebuild a matching policy
                        "arch_hparams": self.arch_hparams,
                    }, ckpt_path)

                if dist.is_available() and dist.is_initialized():
                    dist.barrier()
                    # then load this model across all processes (reduces write overhead)
                    map_location = {'cuda:0': f'cuda:{self.local_rank}'}
                    training_dict = torch.load(ckpt_path, map_location=map_location)
                    raw_model.load_state_dict(training_dict["model"])
                    self.obs_encoder.load_state_dict(training_dict["obs_encoder"])
                    self.ema_model.load_state_dict(training_dict["ema_model"])
                    self.optimizer.load_state_dict(training_dict["optimizer"])
                    optimizer_to(self.optimizer, self.device)
                    self.normalizer.load_state_dict(training_dict["normalizer"])

        writer.close()
