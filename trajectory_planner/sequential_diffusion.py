# from benchnpin.baselines.feature_extractors import ResNet18TemporalDiff
# import benchnpin.environments
import gymnasium as gym
import os
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from itertools import chain
from datetime import datetime
from dataclasses import dataclass

import copy
import argparse
from pathlib import Path
from typing import Dict, Tuple
from collections import deque
from diffusers import DDIMScheduler
from trajectory_planner.dataset import Dataset
from trajectory_planner.planner_components.normalizer import LinearNormalizer
from envs_training.training_offline_methods.utils.pytorch_util import dict_apply, optimizer_to
from einops import rearrange
from trajectory_planner.planner_components.ema_model import EMAModel
from trajectory_planner.planner_components.lr_scheduler import get_scheduler
from trajectory_planner.planner_components.trajectory_decoder import CausalTrajDecoder, log_cross_attention
# from baselines.common.metrics.task_driven_metric import TaskDrivenMetric
import torch.nn.functional as F
import spfa
from trajectory_planner.energy_functions import tweedie_x0, guidance_cost
from trajectory_planner.eval_config import EvalConfig

# from benchnpin.common.metrics.task_driven_metric import TaskDrivenMetric
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import matplotlib.pyplot as plt
from envs_training.training_offline_methods.utils.plotting_helpers import *

# skills
from skills.library.navigate_to import NavigateTo
from skills.library.push_box_to_goal import PushBoxToGoal
from skills.vocab import DEFAULT_SKILL_VOCAB


R = lambda theta: np.asarray([
    [np.cos(theta), -np.sin(theta)],
    [np.sin(theta), np.cos(theta)]
])


@dataclass
class DiffusionTrainConfig:
    zarr_path : Path = Path("data_diffusion_sam/area_clearing/processed.zarr")
    n_obs_steps : int = 2
    n_future_steps : int = 4
    num_epochs : int = 1000
    batch_size : int = 32
    num_workers : int = 4
    lr : float = 1.0e-4
    weight_decay : float = 1.0e-5
    # grad_clip : float = 1.0
    scheduler_type : str = "cosine"
    scheduler_warmup_ratio : float = 0.05
    log_dir : str = "runs_temporal_diff_planner"
    ckpt_dir : str = "checkpoints_temporal_diff_planner"
    ckpt_every : int = 10
    val_every : int = 10
    val_ratio : float = 0.15
    seed : int = 42
    num_train_timesteps : int = 1000
    beta_schedule : str = "squaredcos_cap_v2"
    pin_memory : bool = False  # ! may need to set as False for datasets > 1000 episodes


class TwoPhaseDiffusionPlanner:
    """
    # ! UPDATE this
    Based on: https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/policy/diffusion_unet_image_policy.py

    Denoises a pose sequence

    Observations that get encoded: Input channels per obs step (C=4)
        ch 0: static_map  (1 if occupied, 0 if empty)
        ch 1: movable_map  (1 if occupied, 0 if empty. Includes robot)
        ch 2: target_mask  (1 = target object cell, 0 = everything else). Small circular region w/ radius 5 px will be 1. This is done so downsampling doesn't kill this signal
        ch 3: goal_mask  (1 = goal region cell, 0 = everything else). Small circular region w/ radius 5 px will be 1

    Input/Output representation: denoised pose tensor of shape (T_future, K, 3).
        - Column j = (x, y, theta) of object j.
        - Column 0 is always the robot; columns 1..k_items-1 are the nearest objects.

    Skill token and diffusion time step are conditioned using FiLM
    Uses spatial cross-attention between obs and action embeddings 
    """

    def __init__(self,
                 noise_scheduler : DDIMScheduler,
                 n_future_steps,
                 n_obs_steps,
                 k_nearest=5,
                 num_inference_steps=100,
                 skill_vocab: list = None,  # list of skill name strings; defaults to DEFAULT_SKILL_VOCAB
                 rank=None,
                 local_rank=None,
                 embedding_dim=128,
                 dropout=0.1,
                 num_heads=4,
                 num_layers=2,
                 robot_pose_dim=4,
                 box_pose_dim=2,
                 goal_dim=2,
                 map_size=128,
                 map_n_channels=1,
                 guidance_scale: float = 2.0,
                 grad_max_norm: float = 1.0,
                 n_refine_steps: int = 5,
                 refine_t_frac: float = 0.1,
                 ddim_eta: float = 0.0,
                 seed=42,
                 **kwargs
                 ):
        super().__init__()

        # set device using local rank. multi-gpu vs single gpu setup
        if rank is not None and local_rank is not None:
            self.device = torch.device(f"cuda:{local_rank}")
            self.local_rank = local_rank
            self.rank = rank
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.rank = None
            self.local_rank = None

        self.seed = seed

        # # ! for debugging locally on CPU
        # self.device = torch.device("cpu")

        # for autocast
        if self.device.type == 'cuda':
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif self.device.type == 'mps':
            self.amp_dtype = torch.float16
        else:  # cpu
            self.amp_dtype = torch.bfloat16

        self.k_nearest = k_nearest
        self.robot_pose_dim = robot_pose_dim
        self.box_pose_dim = box_pose_dim
        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()
        self.n_future_steps = n_future_steps
        self.n_obs_steps = n_obs_steps
        self.horizon = self.n_obs_steps + self.n_future_steps
        self.guidance_scale = guidance_scale
        self.grad_max_norm = grad_max_norm
        self.n_refine_steps = n_refine_steps
        self.refine_t_frac = refine_t_frac
        self.ddim_eta = ddim_eta
        self.kwargs = kwargs

        # store architecture hyperparams for checkpoint reconstruction
        self._arch_hparams = {
            'embedding_dim': embedding_dim,
            'num_heads': num_heads,
            'num_layers': num_layers,
            'dropout': dropout,
            'n_obs_steps': n_obs_steps,
            'robot_pose_dim': robot_pose_dim,
            'box_pose_dim': box_pose_dim,
            'goal_dim': goal_dim,
            'k_nearest': k_nearest,
            'map_n_channels': map_n_channels,
            'map_size': map_size
        }

        # num of reverse process steps to do when denoising back to actions
        self.num_inference_steps = num_inference_steps

        # ** model setup
        skills = DEFAULT_SKILL_VOCAB if skill_vocab is None else skill_vocab
        n_skills = len(skills)

        model = CausalTrajDecoder(
            D=embedding_dim,
            robot_pose_dim=robot_pose_dim,
            box_pose_dim=box_pose_dim,
            goal_dim=goal_dim,
            N_boxes=k_nearest,
            map_n_channels=map_n_channels,
            map_size=map_size,
            num_heads=num_heads,
            num_layers=num_layers,
            n_obs_steps=n_obs_steps,
            n_future_steps=n_future_steps,
            num_skills=n_skills,
            K=2,
            dropout=dropout,
        )

        model = model.to(self.device)
        # obs_encoder = obs_encoder.to(self.device)
        ema_model = copy.deepcopy(model)
        self.ema_model = ema_model.to(self.device)
        
        # more multi-gpu setup  
        if rank is not None and local_rank is not None:
            # self.obs_encoder = DDP(obs_encoder, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
            self.model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
        else:
            # self.obs_encoder = obs_encoder
            self.model = model
        
        self.g = torch.Generator(device=str(self.device))
        self.g.manual_seed(self.seed + (self.rank or 0))

    @classmethod
    def from_checkpoint(cls,
                        diff_model_path: str,
                        eval_cfg: EvalConfig,
                        trained_DDP: bool = False
                        ):
        noise_scheduler = DDIMScheduler(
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
    
    def _build_history(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        batch['pose']: (B, T, K, 3) normalized poses for full horizon
        Returns pose history (B, To, K, 3)
        """
        return batch['pose'][:, :self.n_obs_steps]  # (B, To, K, 3)


    # ******* Inference ********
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
                            ):
        """
        args:
            robot_history_norm: (B, To, robot_pose_dim) normalized
            target_history_norm: (B, To, box_pose_dim) normalized
            target_pose_norm: (B, box_pose_dim) normalized target box pose at obs_step (adaLN cond)
            goal_pose_norm: (B, goal_dim) normalized
            movable_positions: (B, N_boxes, n_obs, box_pose_dim) normalized
            static_map: (B, 1, H, W)
            movable_map: (B, 1, H, W)
            box_mask: (B, N_boxes) bool
            skill_token: (B,)
            goal_unnorm: (B, 2) unnormalized
            target_current_unnorm: (B, 2) unnormalized
        Sequential sampling: fully denoise robot (Phase A), then fully denoise object (Phase B).
        Phase B always sees clean robot trajectory — matches teacher forcing.

        When goal_unnorm is provided, applies post-hoc refinement:
        updates robot traj via ∇_{τ^R_0} C(τ̂^O_0(τ^O_t, τ^R_0)) backpropped through Phase B,
        then re-runs Phase B with the refined robot.

        Returns: robot_future (B, Tp, robot_pose_dim), object_future (B, Tp, box_pose_dim) — normalized
        """
        device = self.device
        model = self.ema_model if use_ema else self.model
        B = robot_history_norm.shape[0]
        To, Tp = self.n_obs_steps, self.n_future_steps

        scheduler = self.noise_scheduler
        scheduler.set_timesteps(self.num_inference_steps, device=device)

        scene_tokens, scene_kpm = model.encoder_scene(movable_positions, static_map, movable_map, box_mask)

        # Phase A: fully denoise robot trajectory
        robot_future = torch.randn((B, Tp, self.robot_pose_dim), device=device, generator=generator)

        for t in scheduler.timesteps:
            timestep = int(t.item())
            t_batch = torch.full((B,), timestep, device=device, dtype=torch.long)

            robot_window = torch.cat([robot_history_norm, robot_future], dim=1)

            with torch.no_grad():
                with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                    robot_eps_full = model.forward_phase(
                        robot_window, t_batch, skill_token, goal_pose_norm,
                        target_pose_norm, scene_tokens, scene_kpm, phase="A")

            robot_eps = robot_eps_full[:, To:]  # (B, Tp, robot_pose_dim)
            robot_future = scheduler.step(robot_eps, timestep, robot_future, eta=self.ddim_eta).prev_sample

        # Phase B: fully denoise object trajectory
        robot_clean_window = torch.cat([robot_history_norm, robot_future], dim=1)
        object_future = torch.randn((B, Tp, self.box_pose_dim), device=device, generator=generator)

        for t in scheduler.timesteps:
            timestep = int(t.item())
            t_batch = torch.full((B,), timestep, device=device, dtype=torch.long)

            object_window = torch.cat([target_history_norm, object_future], dim=1)

            with torch.no_grad():
                with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                    object_eps_full = model.forward_phase(
                        object_window, t_batch, skill_token, goal_pose_norm,
                        target_pose_norm, scene_tokens, scene_kpm, phase="B",
                        robot_window=robot_clean_window)

            object_eps = object_eps_full[:, To:]
            object_future = scheduler.step(object_eps, timestep, object_future, eta=self.ddim_eta).prev_sample

        # update robot traj by guidance cost through Phase B -> post refinement
        do_guidance = (goal_unnorm is not None and target_current_unnorm is not None)
        if do_guidance:
            T_train = scheduler.config.num_train_timesteps
            refine_t = max(1, int(T_train * self.refine_t_frac))

            is_push = (skill_token != 0)

            if is_push.any():
                for _ in range(self.n_refine_steps):
                    robot_future = robot_future.detach().requires_grad_(True)
                    robot_clean_window = torch.cat([robot_history_norm, robot_future], dim=1)

                    # noise current obj estimate at moderate t
                    t_refine = torch.full((B,), refine_t, device=device, dtype=torch.long)
                    refine_noise = torch.randn_like(object_future)
                    obj_noised = scheduler.add_noise(object_future.detach(), refine_noise, t_refine)
                    obj_window = torch.cat([target_history_norm, obj_noised], dim=1)

                    # ! forward Phase B with grad — gradient flows through robot_window conditioning
                    with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                        obj_eps_full = model.forward_phase(
                            obj_window, t_refine, skill_token, goal_pose_norm,
                            target_pose_norm, scene_tokens, scene_kpm, phase="B",
                            robot_window=robot_clean_window)
                    obj_eps = obj_eps_full[:, To:].float()

                    alpha_bar_refine = scheduler.alphas_cumprod[refine_t].to(device)
                    obj_x0_hat = tweedie_x0(obj_noised, obj_eps, alpha_bar_refine)

                    # unnormalize for cost -> cost operates on world coords
                    obj_x0_unnorm = self.normalizer.unnormalize(
                        {'target_traj': obj_x0_hat})['target_traj']

                    cost = guidance_cost(
                        target_traj_unnorm=obj_x0_unnorm,
                        goal_unnorm=goal_unnorm,
                        target_current_unnorm=target_current_unnorm,
                    )

                    grad = torch.autograd.grad(cost, robot_future)[0]

                    # clip gradient norm per sample
                    gn = grad.reshape(B, -1).norm(dim=-1, keepdim=True).reshape(B, 1, 1)
                    grad = grad * torch.clamp(self.grad_max_norm / (gn + 1e-8), max=1.0)

                    push_mask = is_push.float()[:, None, None]  # (B, 1, 1)
                    robot_future = robot_future.detach() - self.guidance_scale * grad * push_mask

                # re-run Phase B with the refined robot trajectory
                # TODO: add some debugging plot to check that this is actually refined 
                robot_clean_window = torch.cat([robot_history_norm, robot_future.detach()], dim=1)
                object_future = torch.randn((B, Tp, self.box_pose_dim), device=device, generator=generator)

                for t in scheduler.timesteps:
                    timestep = int(t.item())
                    t_batch = torch.full((B,), timestep, device=device, dtype=torch.long)

                    object_window = torch.cat([target_history_norm, object_future], dim=1)

                    with torch.no_grad():
                        with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                            object_eps_full = model.forward_phase(
                                object_window, t_batch, skill_token, goal_pose_norm,
                                target_pose_norm, scene_tokens, scene_kpm, phase="B",
                                robot_window=robot_clean_window)

                    object_eps = object_eps_full[:, To:]
                    object_future = scheduler.step(object_eps, timestep, object_future, eta=self.ddim_eta).prev_sample

        return robot_future, object_future

    # TODO: update
    @torch.no_grad()
    def act(self,
            occ_maps : torch.Tensor,  # (1, 4, H, W)
            history : torch.Tensor,  # (1, To, K, 3)
            skill_token : torch.Tensor,  # (1,)
            skill,  # active Skill instance (provides lvl2_progress_metric and guidance_target_idx)
            debug: bool = True,   # ! CHANGE this later on
            use_ema : bool = True,
            generator=None
            ):
        """
        Use diffusion planner to sample future observations

        ! Currently returns only the first action
        ! Also, assumes using the "position" mode of operation in the env
        """
        device = self.device
        occ_maps = occ_maps.to(device=device)
        history = history.to(device=device)  # (1, To, K, 3) unnormalized
        history_unnorm = history.clone()

        # normalize: (1, To, K, 3) -> (1, To, K, 3)
        npose = self.normalizer.normalize({'pose': history})['pose']

        future = self.sample_future_poses(occ_maps, npose, skill_token, skill, use_ema=use_ema, debug=debug, generator=generator)
        # future: (1, n_future_steps, K, 3) normalized

        # unnormalize first future step: (1, K, 3)
        future_unnorm_0 = self.normalizer.unnormalize({'pose': future[:, 0]})['pose']

        obs_t = history_unnorm[:, -1]  # (1, K, 3): current state
        obs_tp1 = future_unnorm_0  # (1, K, 3): predicted next state

        def world_goal_to_local_position_index(goal_world_xy, robot_pos, robot_heading):
            """Convert world (x, y) goal to local pixel index."""
            N = self.local_map_pixel_width
            L = self.local_map_width
            ppm = self.local_map_pixels_per_meter

            goal = np.asarray(goal_world_xy, dtype=np.float32).reshape(2,)
            robot_xy = np.asarray([robot_pos[0], robot_pos[1]], dtype=np.float32)
            d_world = goal - robot_xy

            d_robot = R(-robot_heading) @ d_world
            forward = float(d_robot[0])
            left = float(d_robot[1])

            x_local = -left
            y_local = forward

            j_float = (x_local + L / 2.0) * ppm
            i_float = (L / 2.0 - y_local) * ppm

            j = int(np.clip(np.round(j_float), 0, N - 1))
            i = int(np.clip(np.round(i_float), 0, N - 1))
            return int(i * N + j)

        # obs_t[:, 0, :] is robot
        # obs_tp1[:, 0, :2] is robot's next (x, y)
        # Both are in anchor-relative frame, so displacement = goal - current gives correct local delta
        cur_robot_pos = obs_t[:, 0, 0:2].detach().cpu().numpy()  # (1, 2)
        cur_robot_head = obs_t[:, 0, 2].detach().cpu().numpy()  # (1,)
        next_robot_pos = obs_tp1[:, 0, 0:2].detach().cpu().numpy()  # (1, 2)

        # NOTE: currently processes only first batch element
        action_idx = world_goal_to_local_position_index(next_robot_pos[0], cur_robot_pos[0], cur_robot_head[0])

        return action_idx

    # ********* training *********
    def train_diffusion(self, cfg: DiffusionTrainConfig):
        """
        Based on https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/workspace/train_diffusion_unet_image_workspace.py
        """
        os.makedirs(cfg.ckpt_dir, exist_ok=True)
        
        horizon = cfg.n_obs_steps + cfg.n_future_steps
        train_ds = Dataset(
            cfg.zarr_path,
            horizon=horizon,
            n_obs=cfg.n_obs_steps,
            k_nearest=self.k_nearest,
            val_ratio=cfg.val_ratio,
            seed=cfg.seed,
        )
        val_ds = train_ds.get_validation_dataset()
        
        self.normalizer = train_ds.get_normalizer()
        self.normalizer.to(self.device)

        if self.rank is not None and self.local_rank is not None:
            train_sampler = torch.utils.data.distributed.DistributedSampler(train_ds,
                                                                            num_replicas=dist.get_world_size(),
                                                                            rank=self.rank,
                                                                            drop_last=True)
            train_dataloader = DataLoader(train_ds, 
                                        batch_size=cfg.batch_size,
                                        sampler=train_sampler,
                                        num_workers=cfg.num_workers,
                                        shuffle=False,
                                        pin_memory=cfg.pin_memory)
        else:
            train_dataloader = DataLoader(train_ds, 
                                        batch_size=cfg.batch_size,
                                        num_workers=cfg.num_workers,
                                        shuffle=True,
                                        pin_memory=cfg.pin_memory)
        
        params = self.model.parameters()
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.95, 0.999), weight_decay=cfg.weight_decay)
        optimizer_to(optimizer, self.device)
        
        val_dataloader = DataLoader(val_ds, 
                                    batch_size=cfg.batch_size,
                                    num_workers=cfg.num_workers,
                                    shuffle=False,
                                    pin_memory=cfg.pin_memory)
        
        assert len(val_dataloader.dataset) > 0, "Validation set is empty"
        
        # ! they used a last_epoch arg here
        # NOTE: num_training_steps is used to derive the learning rate schedule
        total_train_steps = len(train_dataloader) * cfg.num_epochs
        lr_scheduler = get_scheduler(
            cfg.scheduler_type, optimizer, num_warmup_steps=int(cfg.scheduler_warmup_ratio * total_train_steps), 
            num_training_steps=total_train_steps,
        )
        
        # config ema copy 
        ema = EMAModel(self.ema_model, power=2/3)
        
        # # config env 
        # # ? Is this needed? 
        # env = gym.make('area-clearing-v0')
        # env = env.unwrapped
     
        # tensorboard logging and chk point dir
        # generate run_name on rank 0 and broadcast to all ranks so checkpoint
        # paths are consistent across processes
        run_name = datetime.now().strftime("%Y%m%d-%H%M")
        run_name = f"{run_name}_{self.n_obs_steps}_ddim"
        if dist.is_available() and dist.is_initialized():
            name_list = [run_name] if self.rank == 0 else [None]
            dist.broadcast_object_list(name_list, src=0)
            run_name = name_list[0]
        writer = SummaryWriter(log_dir=os.path.join(cfg.log_dir, run_name))
        chkpoint_run_dir = os.path.join(cfg.ckpt_dir, run_name)
        os.makedirs(chkpoint_run_dir, exist_ok=True)
        
        device = self.device
        print(f"Using device: {device}")
        # self.model.to(device)
        # self.obs_encoder.to(device)
        # self.ema_model.to(device)
        # optimizer_to(self.optimizer, device)
        
        # save batch for sampling 
        global_step = 0
        # best_val = float('inf')
        
        for epoch in range(cfg.num_epochs):
            self.model.train()
            
            # if not self.occupancy_map_obs or self.obs_as_global_cond:
            #     self.obs_encoder.train()
            
            train_losses = []
            train_robot_losses = []
            train_obj_losses = []
            show_bar = (epoch % 10 == 0)

            # attention logging: enable on first batch every 10 epochs (rank 0 only)
            log_attn = show_bar and (self.rank in (0, None))
            raw_model = self.model.module if isinstance(self.model, DDP) else self.model
            if log_attn:
                for block in raw_model.blocks:
                    block._log_attn = True

            if self.rank is not None and self.local_rank is not None:
                train_sampler.set_epoch(epoch)

            for batch_idx, batch in enumerate(train_dataloader):
                # device transfer
                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))

                # compute loss
                loss, robot_loss, obj_loss = self.compute_loss(batch)

                # log cross-attention diagnostics after first batch
                if log_attn and batch_idx == 0:
                    log_cross_attention(raw_model, writer, epoch)
                    for block in raw_model.blocks:
                        block._log_attn = False
                    log_attn = False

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
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()
                
                # post = module_checksum(self.obs_encoder)
                # print("obs_encoder changed:", not (abs(post - pre) < 1e-12))
                
                # update ema 
                # only need one process to update ema
                if isinstance(self.model, DDP):
                    src = self.model.module  # unwrap DDP
                else:
                    src = self.model
                    
                if self.rank in (0, None):
                    ema.step(src)
                
                # logs
                loss_val = float(loss.detach().cpu())
                robot_loss_val = float(robot_loss.detach().cpu())
                obj_loss_val = float(obj_loss.detach().cpu())
                train_losses.append(loss_val)
                train_robot_losses.append(robot_loss_val)
                train_obj_losses.append(obj_loss_val)

                # per-step logging
                writer.add_scalar("train/batch_loss", loss_val, global_step)
                writer.add_scalar("train/phase_A_robot_loss", robot_loss_val, global_step)
                writer.add_scalar("train/phase_B_obj_loss", obj_loss_val, global_step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]['lr'], global_step)

                global_step += 1
            
            # epoch average 
            train_loss = np.mean(train_losses)
            writer.add_scalar("train/epoch_avg_loss", train_loss, epoch)
            
            train_robot_loss = np.mean(train_robot_losses)
            train_obj_loss = np.mean(train_obj_losses)
            writer.add_scalar("train/epoch_avg_phase_A_robot_loss", train_robot_loss, epoch)
            writer.add_scalar("train/epoch_avg_phase_B_obj_loss", train_obj_loss, epoch)

            if (self.rank == 0 or self.rank is None) and show_bar:
                print(f"Epoch {epoch} Average Train loss: {train_loss:.4f} "
                      f"(phase A: {train_robot_loss:.4f}, phase B: {train_obj_loss:.4f})")
            
            # ****** validation for the epoch ********
            val_loss = None
            self.model.eval()
            self.ema_model.eval()
            
            # if not self.occupancy_map_obs or self.obs_as_global_cond:
            #     self.obs_encoder.eval()
                
            if (epoch % cfg.val_every) == 0:
                with torch.no_grad():
                    val_batch_losses = []
                    val_ema_batch_losses = []
                    val_robot_losses = []
                    val_obj_losses = []
                    # ! increasing this from 4 to try to stabalize the reconstruction loss
                    sample_batches = 32  # average val metrics over this num of batches

                    T_max = self.noise_scheduler.config.num_train_timesteps
                    recon_t_values = [T_max // 10, T_max // 4, T_max // 2]
                    recon_mses_by_t = {t: [] for t in recon_t_values}
                    recon_ema_mses_by_t = {t: [] for t in recon_t_values}

                    for vbatch_idx, vbatch in enumerate(val_dataloader):
                        vbatch = dict_apply(vbatch, lambda x: x.to(device, non_blocking=True))

                        vloss_model, v_robot, v_obj = self.compute_loss(vbatch, model=self.model)
                        vloss_ema_model, _, _ = self.compute_loss(vbatch, model=self.ema_model)
                        val_batch_losses.append(float(vloss_model.detach().cpu()))
                        val_ema_batch_losses.append(float(vloss_ema_model.detach().cpu()))
                        val_robot_losses.append(float(v_robot.detach().cpu()))
                        val_obj_losses.append(float(v_obj.detach().cpu()))

                        # reconstruction MSE: one-step x0 prediction at multiple t values
                        if vbatch_idx < sample_batches:
                            robot_traj_v = vbatch['robot_traj'].float()              # (B, T, 4)
                            target_traj_v = vbatch['target_traj'].float()            # (B, T, 2)
                            goal_pose_v = vbatch['goal_pose'].float()                # (B, 2)
                            target_pose_v = vbatch['target_pose'].float()            # (B, 2)
                            movable_v = vbatch['movable_positions'].float()          # (B, K, n_obs, 2)
                            box_mask_v = vbatch['box_mask'].bool()                   # (B, K)
                            static_map_v = vbatch['static_map'].float()              # (B, 1, H, W)
                            movable_map_v = vbatch['movable_map'].float()            # (B, 1, H, W)
                            skill_tok_v = vbatch['skill_token'].long()               # (B,)
                            valid_len_v = vbatch['valid_len'].long()                 # (B,)

                            nvbatch = self.normalizer.normalize({
                                'robot_traj': robot_traj_v,
                                'target_traj': target_traj_v,
                                'goal_pose': goal_pose_v,
                                'target_pose': target_pose_v,
                                'movable_positions': movable_v,
                            })
                            robot_traj_v = nvbatch['robot_traj']                     # (B, T, 4)
                            target_traj_v = nvbatch['target_traj']                   # (B, T, 2)
                            goal_pose_v = nvbatch['goal_pose']
                            target_pose_v = nvbatch['target_pose']
                            movable_v = nvbatch['movable_positions']

                            To = self.n_obs_steps
                            robot_hist_v = robot_traj_v[:, :To]
                            robot_future_v = robot_traj_v[:, To:]    # (B, Ta, 4)
                            obj_hist_v = target_traj_v[:, :To]
                            obj_future_v = target_traj_v[:, To:]     # (B, Ta, 2)

                            B_v = robot_traj_v.shape[0]
                            Ta = robot_future_v.shape[1]

                            valid_future_len = (valid_len_v - To).clamp(min=0, max=Ta)
                            future_mask = (
                                torch.arange(Ta, device=device)[None, :] < valid_future_len[:, None]
                            ).float()

                            # mask out object recon for NavigateTo (skill 0), matching training loss
                            obj_skill_mask_v = (skill_tok_v != 0).float()[:, None]  # (B, 1)
                            obj_future_mask_v = future_mask * obj_skill_mask_v       # (B, Ta)

                            for t_int in recon_t_values:
                                t_bv = torch.full((B_v,), t_int, device=device, dtype=torch.long)

                                # noise robot and object futures
                                r_noise_v = torch.randn(robot_future_v.shape, device=device, dtype=robot_future_v.dtype, generator=self.g)
                                o_noise_v = torch.randn(obj_future_v.shape, device=device, dtype=obj_future_v.dtype, generator=self.g)
                                r_noised = self.noise_scheduler.add_noise(robot_future_v, r_noise_v, t_bv)
                                o_noised = self.noise_scheduler.add_noise(obj_future_v, o_noise_v, t_bv)

                                robot_win = torch.cat([robot_hist_v, r_noised], dim=1)
                                obj_win = torch.cat([obj_hist_v, o_noised], dim=1)
                                tf_noise_v = torch.randn(robot_traj_v.shape, device=device, dtype=robot_traj_v.dtype, generator=self.g)
                                robot_tf_v = robot_traj_v + 0.05 * tf_noise_v

                                for mdl, mse_dict in [(self.model, recon_mses_by_t),
                                                       (self.ema_model, recon_ema_mses_by_t)]:
                                    with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                                        r_eps, o_eps = mdl(
                                            robot_window=robot_win, obj_window=obj_win,
                                            diffusion_t=t_bv, skill_token=skill_tok_v,
                                            goal_pose=goal_pose_v, target_pose=target_pose_v,
                                            other_box_poses=movable_v,
                                            static_map=static_map_v, movable_map=movable_map_v,
                                            box_mask=box_mask_v,
                                            robot_window_for_phase_b=robot_tf_v)

                                    # one-step x0 prediction (direct inversion)
                                    abar = self.noise_scheduler.alphas_cumprod[t_int].to(device)
                                    r_eps_future = r_eps[:, To:]  # (B, Ta, 4)
                                    o_eps_future = o_eps[:, To:]
                                    r_x0 = (r_noised - (1 - abar).sqrt() * r_eps_future) / abar.sqrt()
                                    o_x0 = (o_noised - (1 - abar).sqrt() * o_eps_future) / abar.sqrt()
                                    robot_step_mse = ((r_x0 - robot_future_v) ** 2).mean(dim=-1)  # (B, Ta)
                                    obj_step_mse = ((o_x0 - obj_future_v) ** 2).mean(dim=-1)      # (B, Ta)

                                    robot_recon = (robot_step_mse * future_mask).sum() / future_mask.sum().clamp(min=1)
                                    obj_recon = (obj_step_mse * obj_future_mask_v).sum() / obj_future_mask_v.sum().clamp(min=1)
                                    masked_mse = robot_recon + obj_recon
                                    mse_dict[t_int].append(masked_mse.item())

                    # averaged sample metrics per t value
                    for t_int in recon_t_values:
                        if recon_mses_by_t[t_int]:
                            writer.add_scalar(f"val/recon_mse_t{t_int}", float(np.mean(recon_mses_by_t[t_int])), epoch)
                        if recon_ema_mses_by_t[t_int]:
                            writer.add_scalar(f"val/recon_mse_ema_t{t_int}", float(np.mean(recon_ema_mses_by_t[t_int])), epoch)
                    if recon_ema_mses_by_t[recon_t_values[0]] and (self.rank == 0 or self.rank is None):
                        parts = [f"t={t}: {float(np.mean(recon_ema_mses_by_t[t])):.4f}" for t in recon_t_values if recon_ema_mses_by_t[t]]
                        print(f"Epoch {epoch} Recon MSE (EMA): {' | '.join(parts)}")

                    if val_batch_losses:
                        val_loss = np.mean(val_batch_losses, axis=0)
                        val_ema_loss = np.mean(val_ema_batch_losses, axis=0)
                        if self.rank in (0, None):
                            writer.add_scalar("val/avg_loss", val_loss, epoch)
                            writer.add_scalar("val/avg_loss_ema_model", val_ema_loss, epoch)

                        val_robot_loss = np.mean(val_robot_losses)
                        val_obj_loss = np.mean(val_obj_losses)
                        if self.rank in (0, None):
                            writer.add_scalar("val/phase_A_robot_loss", val_robot_loss, epoch)
                            writer.add_scalar("val/phase_B_obj_loss", val_obj_loss, epoch)

                        if self.rank == 0 or self.rank is None:
                            print(f"Epoch {epoch} Average Val loss: {val_loss:.4f} "
                                f"(phase A: {val_robot_loss:.4f}, phase B: {val_obj_loss:.4f}), "
                                f"Average Val EMA loss: {val_ema_loss:.4f}")

            # ****** checkpointing ***********
            if (epoch % cfg.ckpt_every) == 0:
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
                        # "obs_encoder": self.obs_encoder.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "normalizer": self.normalizer.state_dict(),
                        "arch_hparams": self._arch_hparams,
                    }, ckpt_path)
                
                if dist.is_available() and dist.is_initialized():
                    dist.barrier()
                    # then load this model across all processes (reduces write overhead)
                    # acc = torch.accelerator.current_accelerator()
                    map_location = {f'cuda:0': f'cuda:{self.local_rank}'}
                    training_dict = torch.load(ckpt_path, map_location=map_location, weights_only=True)
                    self.model.load_state_dict(training_dict["model"])
                    # self.obs_encoder.load_state_dict(training_dict["obs_encoder"])
                    self.ema_model.load_state_dict(training_dict["ema_model"])
                    optimizer.load_state_dict(training_dict["optimizer"])
                    self.normalizer.load_state_dict(training_dict["normalizer"])
                
                    
            # # Track best
            # metric = val_loss
            # if metric < best_val:
            #     best_val = metric
            #     best_path = os.path.join(chkpoint_run_dir, "best.pt")
            #     torch.save({
            #         "epoch": epoch,
            #         "global_step": global_step,
            #         "model": self.model.state_dict(),
            #         "ema_model": self.ema_model.state_dict(),
            #         "obs_encoder": self.obs_encoder.state_dict(),
            #         "optimizer": self.optimizer.state_dict(),
            #         "normalizer": self.normalizer.state_dict(),
            #     }, best_path)
        
        writer.close()

    def set_normalizer(self, normalizer : LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())
    
    def compute_loss(self, batch, model=None):
        device = self.device
        if model is None:
            model = self.model

        # --- batch keys (from Dataset) ---
        robot_traj = batch['robot_traj'].float()               # (B, T, 4)
        target_traj = batch['target_traj'].float()             # (B, T, 2)
        goal_pose = batch['goal_pose'].float()                 # (B, 2)
        target_pose = batch['target_pose'].float()             # (B, 2)
        movable_positions = batch['movable_positions'].float() # (B, K, n_obs, 2)
        box_mask = batch['box_mask'].bool()                    # (B, K)
        static_map = batch['static_map'].float()               # (B, 1, H, W)
        movable_map = batch['movable_map'].float()             # (B, 1, H, W)
        skill_token = batch['skill_token'].long()              # (B,)
        valid_len = batch['valid_len'].long()                  # (B,)

        # --- normalize continuous inputs ---
        nbatch = self.normalizer.normalize({
            'robot_traj': robot_traj,
            'target_traj': target_traj,
            'goal_pose': goal_pose,
            'target_pose': target_pose,
            'movable_positions': movable_positions,
        })
        robot_traj = nbatch['robot_traj']                      # (B, T, 4)
        target_traj = nbatch['target_traj']                    # (B, T, 2)
        goal_pose = nbatch['goal_pose']                        # (B, 2)
        target_pose = nbatch['target_pose']                    # (B, 2)
        movable_positions = nbatch['movable_positions']        # (B, K, n_obs, 2)

        B = robot_traj.shape[0]
        To = self.n_obs_steps
        Ta = self.n_future_steps

        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (B,), device=device
        ).long()

        # split history and future
        robot_hist = robot_traj[:, :To]              # (B, To, 4)
        robot_future_clean = robot_traj[:, To:]      # (B, Ta, 4)
        obj_hist = target_traj[:, :To]               # (B, To, 2)
        obj_future_clean = target_traj[:, To:]       # (B, Ta, 2)

        # valid-step mask
        valid_future_len = (valid_len - To).clamp(min=0, max=Ta)
        future_mask = (
            torch.arange(Ta, device=device)[None, :] < valid_future_len[:, None]
        ).float()  # (B, Ta)

        # add noise independently to robot and object futures
        robot_eps = torch.randn(robot_future_clean.shape, device=device, dtype=robot_future_clean.dtype, generator=self.g)
        robot_noised = self.noise_scheduler.add_noise(robot_future_clean, robot_eps, timesteps)

        obj_eps = torch.randn(obj_future_clean.shape, device=device, dtype=obj_future_clean.dtype, generator=self.g)
        obj_noised = self.noise_scheduler.add_noise(obj_future_clean, obj_eps, timesteps)

        # build full windows: [clean history | noisy future]
        robot_window = torch.cat([robot_hist, robot_noised], dim=1)   # (B, T, 4)
        obj_window = torch.cat([obj_hist, obj_noised], dim=1)        # (B, T, 2)

        # teacher forcing for phase B: GT robot with small noise
        tf_noise_std = 0.05
        tf_noise = torch.randn(robot_traj.shape, device=device, dtype=robot_traj.dtype, generator=self.g)
        robot_tf = robot_traj + tf_noise_std * tf_noise

        with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
            robot_pred, obj_pred = model(
                robot_window=robot_window,
                obj_window=obj_window,
                diffusion_t=timesteps,
                skill_token=skill_token,
                goal_pose=goal_pose,
                target_pose=target_pose,
                other_box_poses=movable_positions,
                static_map=static_map,
                movable_map=movable_map,
                box_mask=box_mask,
                robot_window_for_phase_b=robot_tf,
            )  # robot_pred: (B, T, 4), obj_pred: (B, T, 2)

            # slice future portion only for loss
            robot_pred_future = robot_pred[:, To:]  # (B, Ta, 4)
            obj_pred_future = obj_pred[:, To:]      # (B, Ta, 2)

            # per-step MSE, masked by valid_len
            robot_mse = ((robot_pred_future - robot_eps) ** 2).mean(dim=-1)  # (B, Ta)
            obj_mse = ((obj_pred_future - obj_eps) ** 2).mean(dim=-1)        # (B, Ta)

            # zero out object loss for NavigateTo (token 0) — object is stationary
            obj_skill_mask = (skill_token != 0).float()[:, None]  # (B, 1)
            obj_future_mask = future_mask * obj_skill_mask        # (B, Ta)

            robot_loss = (robot_mse * future_mask).sum() / future_mask.sum().clamp(min=1)
            obj_loss = (obj_mse * obj_future_mask).sum() / obj_future_mask.sum().clamp(min=1)
            loss = robot_loss + obj_loss

        return loss, robot_loss, obj_loss
        
    
    # TODO: update everything below once the base_env for generalist_policy is done 
    # @classmethod
    # def evaluate(cls, 
    #              diff_model_path: str,
    #              skill: str,
    #              num_eps: int, 
    #              trained_DDP : bool,
    #              env_type="area-clearing-v0", 
    #              collect_metrics=True,
    #              rgb_workspace_obs=True,
    #              ddpm=False,
    #              config=None,
    #              eval_cfg=EvalConfigTemporal(),
    #              ):
                
    #     # set seeds
    #     np.random.seed(eval_cfg.seed)
    #     torch.manual_seed(eval_cfg.seed)
    #     torch.cuda.manual_seed_all(eval_cfg.seed)   
        
    #     # config env
    #     env = gym.make(env_type, config)
    #     env = env.unwrapped
    #     # env.configure_env_for_SAM()

    #     # old_action_type = env.cfg.agent.action_type
    #     # old_t_max = env.cfg.sim.t_max

    #     env.cfg.agent.action_type = 'position'
    #     env.capture_rgb_subframes = True
    #     # env.rgb_subframes_interval = 200  # bigger num -> larger jump in time between frames
    #     env.cfg.render.show = True
        
    #     # load policy
    #     policy = cls.from_checkpoint(
    #         diff_model_path=diff_model_path,
    #         eval_cfg=eval_cfg,
    #         trained_DDP=trained_DDP,
    #     )
    #     policy.model.eval()
    #     policy.ema_model.eval()

    #     def count_params(module : torch.nn.Module):
    #         total = sum(p.numel() for p in module.parameters() if p.requires_grad)
    #         return total
        
    #     print(f"Total number of params (Diffusion Traj Planner): {count_params(policy.model)}")
        
    #     if collect_metrics:
    #         if not ddpm:
    #             metric = TaskDrivenMetric(alg_name="VLM_and_Temporal_Diffusion_Planner", robot_mass=env.cfg.agent.mass)
    #         else:
    #             metric = TaskDrivenMetric(alg_name="VLM_and_DDPM_Planner", robot_mass=env.cfg.agent.mass)
        
    #     rewards_list = []
        
    #     # need to collect To observations first
    #     To = policy.n_obs_steps
    #     obs_buffer = deque(maxlen=To)
    #     ACTION_REUSE = 1
        
    #     env.cfg.sim.t_max = 100 * ACTION_REUSE 
        
    #     for eps in range(num_eps):
    #         print(f"Episode #{eps + 1}")
    #         obs, info = env.reset()
            
    #         if collect_metrics:
    #             metric.reset(info)
            
    #         done = truncated = False
    #         eps_reward = 0.0 
            
    #         # ! IMP: policy acts on these imgs, not the 4 channel obs 
    #         img = env.render(mode="rgb_array")
            
    #         # ! Just append the first obs To times (may need to change this?)
    #         # ! maybe do random walks To times in the beginning? 
    #         for _ in range(To):
    #             obs_buffer.append(img)  
            
    #         while True:
    #             obs_stack = np.stack(obs_buffer, axis=0)  # ! shape: (To, H, W, C) 
    #             obs_stack = torch.from_numpy(obs_stack).to(device=policy.device)
    #             obs_stack = rearrange(obs_stack, "t h w c -> t c h w")
    #             obs_stack = obs_stack / 255.0  # preprocessing step done in area_clearing_dataset
    #             obs_stack = obs_stack[None, ...]  # add batch axis since it's expected in model
                
    #             if bypass_inv_dyn:
    #                 H_img, W_img = img.shape[:2]
    #                 action = cls.heading_extraction_mode(policy, obs_stack, env, H_img, W_img, info)
    #             else:
    #                 # use inv dyn model to get action
    #                 with torch.no_grad():
    #                     action = policy.act(history=obs_stack, env=env, use_ema=True)
                
    #             if not bypass_inv_dyn: 
    #                 for _ in range(ACTION_REUSE):
    #                     obs, reward, terminate, trunc, info = env.step(action)

    #                     if collect_metrics:
    #                         metric.update(info=info, reward=reward, eps_complete=(terminate or trunc))
                        
    #                     eps_reward += reward
    #                     done = terminate
    #                     truncated = trunc
                    
    #                     # if env.cfg.show:
    #                     #     env.render()
    #                     next_img = env.render(mode="rgb_array")
    #                     obs_buffer.append(next_img)  
    #             else:
    #                 obs, reward, terminate, trunc, info = env.step(action)

    #                 if collect_metrics:
    #                     metric.update(info=info, reward=reward, eps_complete=(terminate or trunc))
                    
    #                 eps_reward += reward
    #                 done = terminate
    #                 truncated = trunc
                
    #                 # if env.cfg.show:
    #                 #     env.render()
    #                 next_img = env.render(mode="rgb_array")
    #                 obs_buffer.append(next_img)  
                    
    #             if done or truncated:
    #                 obs_buffer.clear()
    #                 rewards_list.append(eps_reward)
    #                 break
        
    #     env.close()
        
    #     if collect_metrics:
    #         metric.plot_scores(save_fig_dir=os.path.expanduser("~/BenchNPIN/benchnpin/baselines/area_clearing/diffusion_policies"))

    #         return metric.success_rates, metric.efficiency_scores, metric.effort_scores, metric.rewards, "InvDyn Temporal Diffusion Policy"
    #     else:
    #         return None
    

# def main():
#     import argparse, os
#     from pathlib import Path
    
#     default_ckpt_diff = os.path.expanduser(
#         "~/BenchNPIN/benchnpin/baselines/area_clearing/diffusion_policies/checkpoints_temporal_diff_rgb_workspace/20260206-1839_2_0.4/epoch_0290.pt"
#     )
#     default_ckpt_inv_dyn = os.path.expanduser(
#         "~/BenchNPIN/benchnpin/baselines/area_clearing/diffusion_policies/checkpoints_inv_dyn/invdyn_20251219-2038_finetunebackbone/invdyn_epoch_0200.pt"
#     )
#     parser = argparse.ArgumentParser()
#     # TODO: add the paths 
#     parser.add_argument("--diff_model_path", type=str, default=default_ckpt_diff)
#     parser.add_argument("--inv_dyn_model_path", type=str, default=default_ckpt_inv_dyn)
#     # parser.add_argument("--model_path", type=str, default=default_ckpt)
#     parser.add_argument("--num_eps", type=int, default=200)
#     parser.add_argument("--env_type", type=str, default="box-delivery-v0")
#     parser.add_argument("--zarr_path", type=str, default="data_all_npin/area_clearing/replay.zarr")
    
#     # ! Make sure these all match training
#     parser.add_argument("--num_train_timesteps", type=int, default=1000)
#     parser.add_argument("--num_inference_steps", type=int, default=100)
#     parser.add_argument("--scheduler_beta_schedule", type=str, default="squaredcos_cap_v2")
#     parser.add_argument("--seed", type=int, default=42)
#     parser.add_argument("--trained_ddp", action="store_true", default=True)
#     # TODO: make it so these are parsed from the ckpt name, which stores n_obs_steps and eta_gamma
#     parser.add_argument("--horizon", type=int, default=6)
#     parser.add_argument("--eta_gamma", type=float, default=0.4)
#     parser.add_argument("--n_obs_steps", type=int, default=2)
#     args = parser.parse_args()
    
#     eval_cfg = EvalConfigTemporal(
#         zarr_path=Path(os.path.expanduser(args.zarr_path)),
#         horizon=args.horizon,
#         n_obs_steps=args.n_obs_steps,
#         num_train_timesteps=args.num_train_timesteps,
#         num_inference_steps=args.num_inference_steps,
#         scheduler_beta_schedule=args.scheduler_beta_schedule,
#         eta_gamma=args.eta_gamma,
#         seed=args.seed,
#     )

#     AreaClearing_InvDyn_TemporalDiffusion.evaluate(
#         diff_model_path=os.path.expanduser(args.diff_model_path),
#         inv_dyn_model_path=os.path.expanduser(args.inv_dyn_model_path),
#         num_eps=args.num_eps,
#         trained_DDP=args.trained_ddp,
#         env_type=args.env_type,
#         config=None,
#         eval_cfg=eval_cfg,
#     )


# if __name__ == "__main__":
#     main()
