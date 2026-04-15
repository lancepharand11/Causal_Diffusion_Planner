from baselines.base_policy import BasePolicy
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
from data.area_clearing_dataset import AreaClearingDataset
from trajectory_planner.planner_components.normalizer import LinearNormalizer
from trajectory_planner.utils.pytorch_util import dict_apply, optimizer_to
from einops import rearrange
from trajectory_planner.planner_components.ema_model import EMAModel
from trajectory_planner.planner_components.lr_scheduler import get_scheduler
from trajectory_planner.planner_components.trajectory_decoder import CausalTrajDecoder
from baselines.common.metrics.task_driven_metric import TaskDrivenMetric
import torch.nn.functional as F
import spfa

# from benchnpin.common.metrics.task_driven_metric import TaskDrivenMetric
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import matplotlib.pyplot as plt
from trajectory_planner.utils.plotting_helpers import *

# skills
from skills.library.navigate_to import NavigateTo
from skills.library.push_box_to_goal import PushBoxToGoal
from skills.vocab import DEFAULT_SKILL_VOCAB


R = lambda theta: np.asarray([
    [np.cos(theta), -np.sin(theta)],
    [np.sin(theta), np.cos(theta)]
])

@dataclass
class EvalConfigTemporal:
    input_shape : Tuple[int, int, int]   # (H, W, C) of occ map
    k_items : int  # number of items to track (robot + k-1 objects)
    zarr_path : Path = Path("data_all_npin/area_clearing/replay.zarr")
    horizon : int = 6  # n_obs_steps + n_future_steps
    n_obs_steps : int = 2
    # obs_as_global_cond : bool = False
    # occupancy_map_obs : bool = True
    num_train_timesteps : int = 1000  # ! IMP: should match training
    num_inference_steps : int = 100
    scheduler_beta_schedule : str = "squaredcos_cap_v2"
    ddim_eta : float = 0.0
    seed : int = 42

@dataclass
class DiffusionTrainConfig:
    zarr_path : Path = Path("data_diffusion_sam/area_clearing/processed.zarr")
    n_obs_steps : int = 2
    n_future_steps : int = 4
    k_items : int = 5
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


class InterleaveDiffusionPlanner:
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
                 input_tensor_shape : Tuple[int, int, int],  # (H, W, C) occ map shape
                 noise_scheduler : DDIMScheduler,
                 n_future_steps,
                 n_obs_steps,
                 k_items,
                 num_inference_steps,
                 skill_vocab: list = None,  # list of skill name strings; defaults to DEFAULT_SKILL_VOCAB
                 rank=None,
                 local_rank=None,
                 embedding_dim=128,
                 dropout=0.1,
                 num_heads=4,
                 num_layers=4,
                 pose_dim=4,
                 goal_dim=4,
                 box_pose_dim=4,
                 N_boxes=None,
                 static_map_n_channels=1,
                 guidance_scale: float = 2.0,
                 ddim_eta: float = 0.0,
                 use_history=True,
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

        H, W, C = input_tensor_shape

        self.obs_shape = (int(C), int(H), int(W))
        self.k_items = k_items
        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()
        self.n_future_steps = n_future_steps
        self.n_obs_steps = n_obs_steps
        self.horizon = self.n_obs_steps + self.n_future_steps
        self.guidance_scale = guidance_scale
        self.ddim_eta = ddim_eta
        self.kwargs = kwargs

        if N_boxes is None:
            N_boxes = k_items - 2

        # store architecture hyperparams for checkpoint reconstruction
        self._arch_hparams = {
            'embedding_dim': embedding_dim,
            'num_heads': num_heads,
            'num_layers': num_layers,
            'dropout': dropout,
            'n_obs_steps': n_obs_steps,
            'pose_dim': pose_dim,
            'goal_dim': goal_dim,
            'box_pose_dim': box_pose_dim,
            'N_boxes': N_boxes,
            'static_map_n_channels': static_map_n_channels,
        }

        # num of reverse process steps to do when denoising back to actions
        self.num_inference_steps = num_inference_steps

        # ** model setup
        skills = DEFAULT_SKILL_VOCAB if skill_vocab is None else skill_vocab
        n_skills = len(skills)

        # K=2: robot + target only; remaining k_items-2 objects go into movable_positions
        model = CausalTrajDecoder(
            D=embedding_dim,
            pose_dim=pose_dim,
            goal_dim=goal_dim,
            box_pose_dim=box_pose_dim,
            N_boxes=N_boxes,
            static_map_n_channels=static_map_n_channels,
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
        self.g.manual_seed(self.seed)

    @classmethod
    def from_checkpoint(cls,
                        diff_model_path: str,
                        eval_cfg: EvalConfigTemporal,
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
            input_tensor_shape=eval_cfg.input_shape,
            noise_scheduler=noise_scheduler,
            n_future_steps=n_future_steps,
            n_obs_steps=eval_cfg.n_obs_steps,
            k_items=eval_cfg.k_items,
            num_inference_steps=eval_cfg.num_inference_steps,
            seed=eval_cfg.seed,
            ddim_eta=eval_cfg.ddim_eta,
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
    def _debug_plot_dist_field(self, occ_maps, dist_field, parents, b=0, save_path="debug_dist_field.png"):
        """
        Plots the spfa dist field as a heatmap and the shortest path from robot to goal 
        args: 
            - parents: parent array from spfa which are flat indexes of its parent cell 
        """
        static_np = occ_maps[b, 0].detach().cpu().numpy()
        movable_np = occ_maps[b, 1].detach().cpu().numpy()
        goal_np = occ_maps[b, 3].detach().cpu().numpy()
        df = dist_field[b, 0].detach().cpu().numpy()

        H, W = static_np.shape

        goal_ys, goal_xs = np.where(goal_np > 0)
        goal_row, goal_col = int(goal_ys.mean()), int(goal_xs.mean())

        robot_row, robot_col = H // 2, W // 2

        # trace path from robot to goal using prev pointers 
        path_rows, path_cols = [], []
        parents_ij = np.stack((parents // W, parents % W), axis=2)  # (H, W, 2), converting to ij from flat indexes
        r, c = robot_row, robot_col

        for _ in range(H * W): 
            path_rows.append(r)
            path_cols.append(c)

            if r == goal_row and c == goal_col:
                break

            pr, pc = parents_ij[r, c]
            if pr < 0:
                print("ISSUE: path hit unreachable cell before goal OR it can't reach the goal")
                break

            r, c = pr, pc

        # --- plot ---
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # left: distance field
        df_vis = np.where(df == 0, np.nan, df)  # mask out zero-distance goal cells for contrast
        im = axes[0].imshow(df_vis, origin='upper', cmap='plasma')
        plt.colorbar(im, ax=axes[0], label='dist to goal (m)')
        axes[0].contour(static_np, levels=[0.5], colors='white', linewidths=1)  # obstacle outlines
        axes[0].scatter(goal_col, goal_row, c='lime', s=80, marker='*', label='goal', zorder=5)
        if robot_row is not None:
            axes[0].scatter(robot_col, robot_row, c='cyan', s=60, marker='o', label='robot', zorder=5)
        axes[0].set_title('SPFA distance field')
        axes[0].legend(loc='upper right', fontsize=7)

        # right: path overlay on static map
        axes[1].imshow(static_np, origin='upper', cmap='gray_r')
        if path_rows:
            axes[1].plot(path_cols, path_rows, c='red', linewidth=1.5, label='shortest path')
        axes[1].scatter(goal_col, goal_row, c='lime', s=80, marker='*', label='goal', zorder=5)
        if robot_row is not None:
            axes[1].scatter(robot_col, robot_row, c='cyan', s=60, marker='o', label='robot', zorder=5)
        axes[1].set_title('SPFA path (robot → goal)')
        axes[1].legend(loc='upper right', fontsize=7)

        fig.tight_layout()
        plt.savefig(save_path, dpi=120)
        plt.close(fig)
        print(f"[debug] dist field plot saved to {save_path}")

    def sample_future_poses(self,
                            pose_history_norm: torch.Tensor,   # (B, To, 2, pose_dim) normalized
                            goal_pose: torch.Tensor,           # (B, goal_dim) normalized
                            movable_positions: torch.Tensor,   # (B, N_boxes, box_pose_dim) normalized
                            static_map: torch.Tensor,          # (B, 1, H, W) raw binary
                            target_pose: torch.Tensor,         # (B, box_pose_dim) normalized
                            skill_token: torch.Tensor,         # (B,)
                            use_ema: bool = True,
                            generator=None,
                            ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Interleaved denoising: models P(robot) and P(object | robot).
        At each DDIM step, denoise robot first, then denoise object
        conditioned on the robot's already-denoised state at this step.

        Returns: robot_future, object_future — both (B, Tp, pose_dim) normalized
        """
        device = self.device
        model = self.ema_model if use_ema else self.model
        B = pose_history_norm.shape[0]
        To, Tp = self.n_obs_steps, self.n_future_steps
        pose_dim = pose_history_norm.shape[-1]

        scheduler = self.noise_scheduler
        scheduler.set_timesteps(self.num_inference_steps, device=device)

        robot_prefix  = pose_history_norm[:, :, 0, :]       # (B, To, pose_dim)
        object_prefix = pose_history_norm[:, :, 1, :]       # (B, To, pose_dim)

        scene_tokens = model.encoder_scene(movable_positions, static_map, target_pose)

        robot_future = torch.randn((B, Tp, pose_dim), device=device, generator=generator)
        object_future = torch.randn((B, Tp, pose_dim), device=device, generator=generator)

        for t in scheduler.timesteps:
            timestep = int(t.item())
            t_batch = torch.full((B,), timestep, device=device, dtype=torch.long)

            # ── Phase A: denoise robot ──
            robot_window = torch.cat([robot_prefix, robot_future], dim=1)

            with torch.no_grad():
                with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                    robot_eps_full = model.forward_phase(
                        robot_window, t_batch, skill_token, goal_pose,
                        scene_tokens, phase="A")

            robot_eps = robot_eps_full[:, To:]
            robot_future = scheduler.step(robot_eps, timestep, robot_future, eta=self.ddim_eta).prev_sample

            # ── Phase B: denoise object, conditioned on robot at next noise level ──
            robot_cond_window = torch.cat([robot_prefix, robot_future], dim=1)
            object_window = torch.cat([object_prefix, object_future], dim=1)

            with torch.no_grad():
                with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                    object_eps_full = model.forward_phase(
                        object_window, t_batch, skill_token, goal_pose,
                        scene_tokens, phase="B",
                        robot_window=robot_cond_window)

            object_eps = object_eps_full[:, To:]
            object_future = scheduler.step(object_eps, timestep, object_future, eta=self.ddim_eta).prev_sample

        return robot_future, object_future  # both (B, Tp, pose_dim)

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
        train_ds = AreaClearingDataset(
            cfg.zarr_path,
            horizon=horizon,
            n_obs=cfg.n_obs_steps,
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
            
            if self.rank is not None and self.local_rank is not None:
                train_sampler.set_epoch(epoch)
            
            for batch_idx, batch in enumerate(train_dataloader):
                # device transfer
                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                
                # compute loss
                loss, robot_loss, obj_loss = self.compute_loss(batch)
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
                            pose_v = vbatch['pose'].float()                          # (B, T, 2, 4)
                            goal_pose_v = vbatch['goal_pose'].float()                # (B, 4)
                            movable_v = vbatch['movable_positions'].float()          # (B, K_extra, 4)
                            target_pose_v = vbatch['target_pose'].float()            # (B, 4)
                            static_map_v = vbatch['static_map'].float()              # (B, 1, H, W)
                            skill_tok_v = vbatch['skill_token'].long()               # (B,)
                            valid_len_v = vbatch['valid_len'].long()                 # (B,)

                            nvbatch = self.normalizer.normalize({
                                'pose': pose_v,
                                'goal_pose': goal_pose_v,
                                'movable_positions': movable_v,
                                'target_pose': target_pose_v,
                            })
                            npose_v = nvbatch['pose']                                # (B, T, 2, 4)
                            goal_pose_v = nvbatch['goal_pose']
                            movable_v = nvbatch['movable_positions']
                            target_pose_v = nvbatch['target_pose']

                            To = self.n_obs_steps
                            robot_v = npose_v[:, :, 0, :]     # (B, T, 4)
                            obj_v = npose_v[:, :, 1, :]       # (B, T, 4)
                            robot_hist_v = robot_v[:, :To]
                            robot_future_v = robot_v[:, To:]  # (B, Ta, 4)
                            obj_hist_v = obj_v[:, :To]
                            obj_future_v = obj_v[:, To:]      # (B, Ta, 4)

                            B_v = npose_v.shape[0]
                            Ta = robot_future_v.shape[1]
                            pose_dim = robot_future_v.shape[-1]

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
                                # Phase B conditioning: robot noised to next timestep
                                val_step_size = self.noise_scheduler.config.num_train_timesteps // self.num_inference_steps
                                t_next_int = max(t_int - val_step_size, 0)
                                t_next_bv = torch.full((B_v,), t_next_int, device=device, dtype=torch.long)
                                r_noised_next = self.noise_scheduler.add_noise(robot_future_v, r_noise_v, t_next_bv)
                                robot_cond_v = torch.cat([robot_hist_v, r_noised_next], dim=1)

                                for mdl, mse_dict in [(self.model, recon_mses_by_t),
                                                       (self.ema_model, recon_ema_mses_by_t)]:
                                    with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                                        r_eps, o_eps = mdl(
                                            robot_window=robot_win, obj_window=obj_win,
                                            diffusion_t=t_bv, skill_token=skill_tok_v,
                                            goal_pose=goal_pose_v, other_box_poses=movable_v,
                                            static_map=static_map_v, target_pose=target_pose_v,
                                            robot_window_for_phase_b=robot_cond_v)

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

        # --- batch keys ---
        pose = batch['pose'].float()                             # (B, T, 2, 4)
        goal_pose = batch['goal_pose'].float()                   # (B, 4)
        movable_positions = batch['movable_positions'].float()   # (B, K_extra, 4)
        target_pose = batch['target_pose'].float()               # (B, 4)
        static_map = batch['static_map'].float()                 # (B, 1, H, W)
        skill_token = batch['skill_token'].long()                # (B,)
        valid_len = batch['valid_len'].long()                    # (B,)

        # --- normalize continuous inputs (not static_map, skill_token) ---
        nbatch = self.normalizer.normalize({
            'pose': pose,
            'goal_pose': goal_pose,
            'movable_positions': movable_positions,
            'target_pose': target_pose,
        })
        npose = nbatch['pose']                                   # (B, T, 2, 4)
        goal_pose = nbatch['goal_pose']                          # (B, 4)
        movable_positions = nbatch['movable_positions']          # (B, K_extra, 4)
        target_pose = nbatch['target_pose']                      # (B, 4)
        B = npose.shape[0]
        pose_dim = npose.shape[-1]  # 4
        To = self.n_obs_steps
        Ta = self.n_future_steps

        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (B,), device=device
        ).long()

        # split robot (k=0) and object (k=1) trajectories
        robot_full = npose[:, :, 0, :]    # (B, T, 4)
        obj_full = npose[:, :, 1, :]      # (B, T, 4)

        robot_hist = robot_full[:, :To]   # (B, To, 4)
        robot_future_clean = robot_full[:, To:]  # (B, Ta, 4)
        obj_hist = obj_full[:, :To]       # (B, To, 4)
        obj_future_clean = obj_full[:, To:]  # (B, Ta, 4)

        # valid-step mask
        valid_future_len = (valid_len - To).clamp(min=0, max=Ta)
        future_mask = (
            torch.arange(Ta, device=device)[None, :] < valid_future_len[:, None]
        ).float()  # (B, Ta)

        # add noise independently to robot and object futures (standard DDIM forward process)
        robot_eps = torch.randn(robot_future_clean.shape, device=device, dtype=robot_future_clean.dtype, generator=self.g)
        robot_noised = self.noise_scheduler.add_noise(robot_future_clean, robot_eps, timesteps)

        obj_eps = torch.randn(obj_future_clean.shape, device=device, dtype=obj_future_clean.dtype, generator=self.g)
        obj_noised = self.noise_scheduler.add_noise(obj_future_clean, obj_eps, timesteps)

        # build full windows: [clean history | noisy future]
        robot_window = torch.cat([robot_hist, robot_noised], dim=1)  # (B, T, 4)
        obj_window = torch.cat([obj_hist, obj_noised], dim=1)       # (B, T, 4)

        # Phase B robot conditioning: robot noised to the next (more denoised) timestep.
        # Matches inference where Phase B sees robot after one DDIM step.
        step_size = self.noise_scheduler.config.num_train_timesteps // self.num_inference_steps
        timesteps_next = (timesteps - step_size).clamp(min=0)
        robot_noised_next = self.noise_scheduler.add_noise(robot_future_clean, robot_eps, timesteps_next)
        robot_cond_window = torch.cat([robot_hist, robot_noised_next], dim=1)  # (B, T, 4)

        with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
            robot_pred, obj_pred = model(
                robot_window=robot_window,
                obj_window=obj_window,
                diffusion_t=timesteps,
                skill_token=skill_token,
                goal_pose=goal_pose,
                other_box_poses=movable_positions,
                static_map=static_map,
                target_pose=target_pose,
                robot_window_for_phase_b=robot_cond_window,
            )  # both (B, T, 4) — noise preds for full window

            # slice future portion only for loss
            robot_pred_future = robot_pred[:, To:]  # (B, Ta, 4)
            obj_pred_future = obj_pred[:, To:]      # (B, Ta, 4)

            # per-step MSE, masked by valid_len
            robot_mse = ((robot_pred_future - robot_eps) ** 2).mean(dim=-1)  # (B, Ta)
            obj_mse = ((obj_pred_future - obj_eps) ** 2).mean(dim=-1)       # (B, Ta)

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
