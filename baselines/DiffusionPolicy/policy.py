import os
from datetime import datetime
from typing import Dict
import numpy as np
from collections import deque
from pathlib import Path
import copy
import gymnasium as gym
from itertools import chain
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from einops import rearrange, reduce
from dataclasses import dataclass
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from dataset import Dataset

from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy, BasePolicy
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.model.common.lr_scheduler import get_scheduler

@dataclass
class EvalConfig:
    zarr_path: Path = Path("data_combined/merged.zarr")
    horizon: int = 16
    n_obs_steps: int = 4
    n_action_steps: int = 8
    obs_as_global_cond: bool = True
    scheduler_steps: int = 100
    scheduler_beta_schedule: str = "squaredcos_cap_v2"
    seed: int = 42
class DiffusionUnetImagePolicy(BasePolicy):
    def __init__(self, 
            shape_meta: dict,
            noise_scheduler: DDPMScheduler,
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
            cond_predict_scale=True,
            rank=None,
            local_rank=None,
            # parameters passed to step
            **kwargs):
        super().__init__()

        # set device using local rank
        if rank is not None and local_rank is not None:
            self.device = torch.device(f"cuda:{local_rank}")
            self.local_rank = local_rank
            self.rank = rank
        else:
            self.rank = rank
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # self.device = torch.device("mps")
        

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
        self.model = model.to(self.device)
        # multi-gpu setup
        ema_model = copy.deepcopy(self.model)
        self.ema_model = ema_model.to(self.device)
        self.noise_scheduler = noise_scheduler
        self.mask_generator = LowdimMaskGenerator( # TODO: what is this?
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
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

        # set type depending on device
        if self.device.type == 'cuda':
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif self.device.type == 'mps':
            self.amp_dtype = torch.float16
        else:  # cpu
            self.amp_dtype = torch.bfloat16
    
    @classmethod
    def from_checkpoint(cls,
                        diff_model_path: str,
                        eval_cfg: EvalConfig,
                        trained_DDP: bool = False
                        ):
        noise_scheduler = DDPMScheduler(
            num_train_timesteps=eval_cfg.num_train_timesteps,
            beta_schedule=eval_cfg.scheduler_beta_schedule,
            clip_sample=False,
            prediction_type="epsilon",
        )

        n_future_steps = eval_cfg.horizon - eval_cfg.n_obs_steps

        # peek at checkpoint to recover architecture hyperparams (if saved)
        diff_ckpt = torch.load(os.path.expanduser(diff_model_path), map_location="cpu")
        arch_hp = diff_ckpt.get("arch_hparams", {})
        # remove keys already passed explicitly to avoid duplicate kwargs
        for k in ('n_obs_steps',):
            arch_hp.pop(k, None)

        policy = cls(
            noise_scheduler=noise_scheduler,
            n_future_steps=n_future_steps,
            n_obs_steps=eval_cfg.n_obs_steps,
            num_inference_steps=eval_cfg.num_inference_steps,
            seed=eval_cfg.seed,
            ddim_eta=eval_cfg.ddim_eta,
            grad_max_norm=eval_cfg.grad_max_norm,
            n_refine_steps=eval_cfg.n_refine_steps,
            refine_t_frac=eval_cfg.refine_t_frac,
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

        if "normalizer" in diff_ckpt:
            policy.normalizer.load_state_dict(diff_ckpt["normalizer"])
        else:
            raise ValueError("Expected normalizer to be apart of dict")

        policy.normalizer.to(policy.device)

        return policy

    # ========= inference  ============
    def conditional_sample(self, 
            condition_data, condition_mask,
            local_cond=None, global_cond=None,
            generator=None,
            # keyword arguments to scheduler.step
            **kwargs
            ):
        model = self.model
        scheduler = self.noise_scheduler

        trajectory = torch.randn(
            size=condition_data.shape, 
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator)
    
        # set step values
        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            # 1. apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]

            # 2. predict model output
            model_output = model(trajectory, t, 
                local_cond=local_cond, global_cond=global_cond)

            # 3. compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output, t, trajectory, 
                generator=generator,
                **kwargs
                ).prev_sample
        
        # finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]        

        return trajectory


    # Fields that carry integer / boolean semantics and must not be passed
    # through the float LinearNormalizer.
    _SKIP_NORM = frozenset({'skill_token', 'box_mask'})

    def _normalize_obs(self, raw_obs: dict) -> dict:
        """Normalize float obs fields; pass skill_token / box_mask through as-is."""
        to_norm = {k: v for k, v in raw_obs.items() if k not in self._SKIP_NORM}
        nobs = self.normalizer.normalize(to_norm)
        for k in self._SKIP_NORM:
            if k in raw_obs:
                nobs[k] = raw_obs[k]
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
        from diffusion_policy.model.vision.workspace_obs_encoder import WorkspaceObsEncoder

        To = self.n_obs_steps
        if getattr(self.obs_encoder, 'handles_temporal', False):
            # Time-series fields have a leading T dimension; snapshot fields don't.
            _TIME_SERIES = {'image', 'robot_pose', 'target_history'}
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
    def act(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key
        result: must include "action" key
        """
        assert 'past_action' not in obs_dict # not implemented yet
        # normalize input
        nobs = self._normalize_obs(obs_dict)
        value = next(v for k, v in nobs.items() if k not in self._SKIP_NORM)
        B, To = value.shape[:2]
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
            **self.kwargs)
        
        # unnormalize prediction
        naction_pred = nsample[...,:Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        # get action
        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:,start:end]
        
        result = {
            'action': action,
            'action_pred': action_pred
        }
        return result
    
    def sample_future_poses(self, 
                            robot_history_norm: torch.Tensor,
                            target_history_norm: torch.Tensor,
                            target_pose_norm: torch.Tensor,
                            goal_pose_norm: torch.Tensor,
                            movable_positions: torch.Tensor,
                            static_map: torch.Tensor,
                            movable_map: torch.Tensor,
                            box_mask: torch.Tensor,
                            skill_token: torch.Tensor,
                            use_ema: bool = True,
                            generator=None,
                            # guidance params
                            goal_unnorm: torch.Tensor = None,
                            target_current_unnorm: torch.Tensor = None,
                            image = None
                            ):
        robot_xy = robot_history_norm[:, 0, :2]
        robot_angle = robot_history_norm[:, 0, 2]
        robot_4d = np.stack([robot_xy[:, 0], robot_xy[:, 1],
                             np.sin(robot_angle), np.cos(robot_angle)], axis=-1)  # (N, 4)
        
        # K = self.k_nearest
        # k_cols = self._get_k_nearest_unplaced(all_poses, box_placed, target_idx, obs_step)
        # mov_xy = np.zeros((K, self.n_obs, 2), dtype=np.float32)
        # box_mask = (k_cols >= 0)
        # for ki in range(K):
        #     col = k_cols[ki]
        #     if col >= 0:
        #         mov_xy[ki] = all_poses[:obs_step + 1, col, :2]
        obs_dict = {
            'obs': {
                'image': image,                 # (T, C, H, W)
                'robot_pose': robot_4d,         # (T, 4)
                'target_history': target_history_norm,  # (n_obs, 2)
                'goal_pose': goal_pose_norm,           # (2,)
                'static_map': static_map,       # (1, H, W)
                'movable_map': movable_map,     # (1, H, W)
                'movable_positions': movable_positions,    # (K, n_obs, 2)
                'box_mask': box_mask,           # (K,)
                'skill_token': skill_token, 
            },
            'action': robot_4d
        }
        nobs = self._normalize_obs(obs_dict) # TOOD: dict should already be normalized SKIP THIS
        value = next(v for k, v in nobs.items() if k not in self._SKIP_NORM)
        B, To = value.shape[:2]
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
            **self.kwargs)
        
        # unnormalize prediction
        naction_pred = nsample[...,:Da] # TODO: unnormalize happens outside of this 
        return naction_pred

    def evaluate(
        self,
        cls, 
        model_path: str,
        num_eps: int, 
        trained_DDP : bool,
        env_type="area-clearing-v0", 
        config=None,
        eval_cfg=EvalConfig(),
    ):
            
        assert eval_cfg.n_action_steps <= eval_cfg.horizon - (eval_cfg.n_obs_steps - 1), "Need to follow: n_action_steps <= horizon - (n_obs_steps - 1)"
        
        # set seeds
        np.random.seed(eval_cfg.seed)
        torch.manual_seed(eval_cfg.seed)
        torch.cuda.manual_seed_all(eval_cfg.seed)   
        
        # config env
        env = gym.make(env_type, config)
        env = env.unwrapped
            
        # load policy
        policy, _ = cls.from_checkpoint(model_path, eval_cfg, trained_DDP=trained_DDP)
        
        def count_params(module : torch.nn.Module):
            total = sum(p.numel() for p in module.parameters() if p.requires_grad)
            return total
        
        print(f"Total number of params (Encoder + UNet): {count_params(policy.model) + count_params(policy.obs_encoder)}")
        
        # put policy in eval mode
        policy.model.eval()
        policy.obs_encoder.eval()
        policy.ema_model.eval()
            
        # metric = TaskDrivenMetric(alg_name="Diffusion_Policy", robot_mass=env.cfg.agent.mass)
        rewards_list = []
        
        # need to collect To observations first
        To = policy.n_obs_steps
        obs_buffer = deque(maxlen=To)
        
        for eps in range(num_eps):
            print(f"Episode #{eps + 1}")
            obs, info = env.reset(eval_cfg.seed)
            # metric.reset(info)
                
            done = truncated = False
            eps_reward = 0.0 
            
            # ! Just append the first obs To times (may need to change this?)
            # ! maybe do random walks To times in the beginning? 
            for _ in range(To):
                obs_buffer.append(obs)
                
            while True:
                obs_stack = np.stack(obs_buffer, axis=0)  # shape: (To, H, W, C)
                obs_stack = torch.from_numpy(obs_stack).to(device=policy.device)
                obs_stack = rearrange(obs_stack, "t h w c -> t c h w")
                obs_stack = obs_stack / 255.0  # preprocessing step done in area_clearing_dataset
                obs_stack = obs_stack[None, ...]  # add batch axis since it's expected 
                
                # NOTE: normalizing is handled within policy, so no need to do it here 
                obs_dict = {"image" : obs_stack}
                
                with torch.no_grad():            
                    action_dict = policy.act(obs_dict=obs_dict)
                    action = action_dict['action'][0][0]
                
                action = action.detach().cpu().numpy()

                obs, reward, terminate, trunc, info = env.step(action)
                # metric.update(info=info, reward=reward, eps_complete=(terminate or trunc))
                
                eps_reward += reward
                done = terminate
                truncated = trunc
                env.render()
                # add new obs to buffer
                obs_buffer.append(obs)
                
                if done or truncated:
                    obs_buffer.clear()
                    rewards_list.append(eps_reward)
                    break
            
        env.close()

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
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        bsz = trajectory.shape[0]
        # Sample a random timestep for each image
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, 
            (bsz,), device=trajectory.device
        ).long()
        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_trajectory = self.noise_scheduler.add_noise(
            trajectory, noise, timesteps)
        
        # compute loss mask
        loss_mask = ~condition_mask

        # apply conditioning
        noisy_trajectory[condition_mask] = cond_data[condition_mask]
        
        # Predict the noise residual
        pred_type = self.noise_scheduler.config.prediction_type 
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
            pred = self.model(noisy_trajectory, timesteps, 
                local_cond=local_cond, global_cond=global_cond)
            loss = F.mse_loss(pred, target, reduction='none')
            loss = loss * loss_mask.type(loss.dtype)
            loss = reduce(loss, 'b ... -> b (...)', 'mean')
            loss = loss.mean()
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
            chkpoint_dir="checkpoints"):
        """
        - sample_every : eval policy and look at the action preds
        Based on https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/workspace/train_diffusion_unet_image_workspace.py
        """
        os.makedirs(chkpoint_dir, exist_ok=True)
        print("batch size: ", batch_size)
        
        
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
                                        pin_memory=True)
        else:
            train_dataloader = DataLoader(dataset,
                                        batch_size=batch_size,
                                        num_workers=num_workers,
                                        shuffle=False,
                                        pin_memory=(self.device.type == 'cuda'))

        normalizer = dataset.get_normalizer()
        num_batches = len(train_dataloader)
        print(f"Number of batches with batch_size=64: {num_batches}")

        # config the validation set
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset,
                                    batch_size=batch_size,
                                    num_workers=num_workers,
                                    shuffle=False,
                                    pin_memory=(self.device.type == 'cuda'))
        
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
        
        
        # tensorboard logging and chk point dir
        run_name = datetime.now().strftime("%Y%m%d-%H%M")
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
        # best_val = float('inf')
            
        for epoch in range(num_epochs):
            self.model.train()
            self.obs_encoder.train()
            train_losses = []
            show_bar = (epoch % 10 == 0)
            if self.rank is not None:
                train_sampler.set_epoch(epoch)
            for batch_idx, batch in enumerate(train_dataloader):
                print("batch idx:", batch_idx)
                # device transfer
                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                if train_sampling_batch is None:
                    train_sampling_batch = batch
                
                # compute loss 
                loss = self.compute_loss(batch)
                loss.backward()
                
                # NOTE: did this to check if params were updating in the encoder, they are
                # def module_checksum(module):
                #     s = 0.0
                #     for p in module.parameters():
                #         with torch.no_grad():
                #             s += p.float().norm().cpu()
                #     return s

                # pre = module_checksum(self.obs_encoder)

                # step optimizer
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()
                
                # post = module_checksum(self.obs_encoder)
                # print("obs_encoder changed:", not (abs(post - pre) < 1e-12))
                
                # update ema 
                # only need one process to update ema
                if self.rank == 0:
                    ema.step(self.model.module)  # unwrap DDP
                else:
                    ema.step(self.model)
                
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
            
            if self.rank == 0 and show_bar:
                print(f"Epoch {epoch} Average Train loss: {train_loss:.4f}")
            elif self.rank is None and show_bar:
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
                        # ******* sampling metric on a val batch ********
                        if vbatch_idx == 0:
                            obs_dict = dict_apply(vbatch['obs'], lambda x: x.to(self.device))
                            expected_act = vbatch['action'].to(self.device)

                            pred = self.act(obs_dict)
                            pred_action = pred['action_pred']
                        
                            mse = F.mse_loss(pred_action, expected_act)
                            writer.add_scalar("val/action_mse", float(mse.detach().cpu()), epoch) 
                        
                        vbatch = dict_apply(vbatch, lambda x: x.to(self.device, non_blocking=True))
                        vloss_model = self.compute_loss(vbatch, model=self.model)
                        vloss_ema_model = self.compute_loss(vbatch, model=self.ema_model)
                        val_batch_losses.append(float(vloss_model.detach().cpu()))
                        val_ema_batch_losses.append(float(vloss_ema_model.detach().cpu()))
                    if val_batch_losses:
                        val_loss = np.mean(val_batch_losses, axis=0)
                        val_ema_loss = np.mean(val_ema_batch_losses, axis=0)
                        writer.add_scalar("val/avg_loss", val_loss, epoch)
                        writer.add_scalar("val/avg_loss_ema_model", val_ema_loss, epoch)
                        
                        if self.rank == 0:
                            print(f"Epoch {epoch} Average Val loss: {val_loss:.4f}, Average Val EMA loss: {val_ema_loss:.4f}")
                        elif self.rank is None:
                            print(f"Epoch {epoch} Average Val loss: {val_loss:.4f}, Average Val EMA loss: {val_ema_loss:.4f}")
                            
            # ******* sampling metric on a train batch ********
            if (epoch % sample_every) == 0 and train_sampling_batch:
                with torch.no_grad():
                    obs_dict = train_sampling_batch['obs']  # already on device (batch was moved)
                    expected_act = train_sampling_batch['action']
                    
                    pred = self.act(obs_dict) 
                    pred_action = pred['action_pred']
                    
                    mse = F.mse_loss(pred_action, expected_act)
                    writer.add_scalar("train/action_mse", float(mse.detach().cpu()), epoch)    
            
            # ****** checkpointing ***********
            if (epoch % chkpoint_every) == 0:
                ckpt_path = os.path.join(chkpoint_run_dir, f"epoch_{epoch:04d}.pt")
                
                # sync before and after a save
                if dist.is_available() and dist.is_initialized():
                    dist.barrier()
                
                if self.rank == 0 or self.rank is None:
                    # only save from one process (they share the same params across processes)
                    torch.save({
                        "epoch": epoch,
                        "global_step": global_step,
                        "model": self.model.state_dict(),
                        "ema_model": self.ema_model.state_dict(),
                        "obs_encoder": self.obs_encoder.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "normalizer": self.normalizer.state_dict(),
                    }, ckpt_path)
                
                if dist.is_available() and dist.is_initialized():
                    dist.barrier()
                    # then load this model across all processes (reduces write overhead)
                    acc = torch.accelerator.current_accelerator()
                    map_location = {f'{acc}:0': f'{acc}:{self.local_rank}'}
                    training_dict = torch.load(ckpt_path, map_location=map_location, weights_only=True)
                    self.model.load_state_dict(training_dict["model"])
                    self.obs_encoder.load_state_dict(training_dict["obs_encoder"])
                    self.ema_model.load_state_dict(training_dict["ema_model"])
                    self.optimizer.load_state_dict(training_dict["optimizer"])
                    self.normalizer.load_state_dict(training_dict["normalizer"])
