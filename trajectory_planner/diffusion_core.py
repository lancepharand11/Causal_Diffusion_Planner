import os
import copy
import dataclasses
import numpy as np
import torch
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from diffusers import DDIMScheduler

from trajectory_planner.dataset import Dataset
from trajectory_planner.planner_components.normalizer import LinearNormalizer
from trajectory_planner.planner_components.ema_model import EMAModel
from trajectory_planner.planner_components.lr_scheduler import get_scheduler
from trajectory_planner.planner_components.trajectory_decoder import CausalTrajDecoder, log_cross_attention
from trajectory_planner.eval_config import EvalConfig
from trajectory_planner.energy_functions import (
    guidance_cost, bad_approach_indicator, already_placed_indicator,
    retreat_gate, build_sdf_robot_frame,
)
from envs_training.training_offline_methods.utils.pytorch_util import dict_apply, optimizer_to
from skills.vocab import DEFAULT_SKILL_VOCAB


R = lambda theta: np.asarray([
    [np.cos(theta), -np.sin(theta)],
    [np.sin(theta), np.cos(theta)]
])


@dataclass
class ModelConfig:
    """
    Architecture + diffusion-noise hyperparams. Used to reconstruct the model at eval time
    """
    # architecture
    embedding_dim: int = 512
    num_heads: int = 8
    num_layers: int = 6
    dropout: float = 0.1
    # horizon
    n_obs_steps: int = 4
    n_future_steps: int = 6
    # scene encoding
    k_nearest: int = 5
    static_map_n_channels: int = 2
    movable_map_n_channels: int = 3
    map_size: int = 128  # pixels
    no_scene_encoder: bool = False
    # pose dims
    robot_pose_dim: int = 4
    box_pose_dim: int = 2
    goal_dim: int = 2
    # interleave only: fade the phase B robot conditioning toward null_robot by alpha_bar(t)
    gate_robot_cond: bool = False
    # interleave only: DF-style training. phase A and phase B draw independent timesteps and
    # phase B is told phase A's level through adaLN, so it can learn how much to trust its
    # robot conditioning. 
    indep_phase_t: bool = True
    # noise scheduler (baked in at train time, must match at eval)
    num_train_timesteps: int = 1000
    beta_schedule: str = "squaredcos_cap_v2"
    # 'epsilon' or 'v_prediction'. ! mpgd guidance is epsilon-only
    prediction_type: str = "v_prediction"


@dataclass
class TrainConfig:
    zarr_path: Path = Path("data_diffusion_sam/area_clearing/processed.zarr")
    num_epochs: int = 1000
    batch_size: int = 32
    num_workers: int = 4
    lr: float = 1.0e-4
    weight_decay: float = 1.0e-5
    scheduler_type: str = "cosine"
    scheduler_warmup_ratio: float = 0.05
    log_dir: str = "runs_temporal_diff_planner"
    ckpt_dir: str = "checkpoints_temporal_diff_planner"
    ckpt_every: int = 10
    val_every: int = 10
    val_ratio: float = 0.15
    seed: int = 42
    pin_memory: bool = True  # ! may need to set as False for datasets > 1000 episodes

    # env yaml -> geometry for the segmented movable map (needs robot vertices, box size, occ map dims)
    # ! IMP: Required for the 3 channel segmented movable map
    #   - if None, Dataset falls back to the old binary movable map from zarr
    env_config_path: Optional[str] = "envs_training/training_offline_methods/config.yaml"
    # noise for sim2real
    pose_jitter_xy_std: float = 0.005  # meters
    pose_jitter_angle_std: float = 0.05  # radians
    morph_aug_prob: float = 0.4  # collector default
    morph_aug_kernel: int = 3
    # clears a free disk at the goal in the static map so placed-box c-space doesn't
    # read the target slot as blocked. ! ObsBuilder must use the same value at eval
    goal_exclusion_radius: float = 0.1
    # phase A isolation experiment: keep only NavigateTo (skill_token == 0) samples in the loss
    phase_a_only: bool = False


# back compat for callers that still import the old name
DiffusionTrainConfig = TrainConfig


class DiffusionPlannerBase:
    """
    Super class for two-phase causal diffusion planners.

    Phase A models P(robot trajectory) and Phase B models P(object trajectory | robot trajectory)
    Subclasses implement the inference time behavior (sample_future_poses) and the Phase B robot
    conditioning used during training (_phase_b_robot_window_for_loss)

    Observations encoded by the scene encoder (follows diffusion planner iclr 2025)
        - static_map: (B, 1, H, W) occupancy
        - movable_map: movable obstacles + robot(B, 1, H, W) OR (B, 4, H, W) depending on segmeneted map or not
        - per-box K-nearest history: (B, K, n_obs, 2) in obs-step robot frame

    adaLN conditioning terms: skill token + diffusion timestep + approach feature (see trajectory_decoder.py)
    """
    def __init__(self,
                 model_cfg: ModelConfig,
                 eval_cfg: EvalConfig,
                 *,
                 rank: Optional[int] = None,
                 local_rank: Optional[int] = None,
                 skill_vocab: Optional[List[str]] = None,
                 ):
        # set device using local rank. multi-gpu vs single gpu setup
        if rank is not None and local_rank is not None:
            self.device = torch.device(f"cuda:{local_rank}")
            self.local_rank = local_rank
            self.rank = rank
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.rank = None
            self.local_rank = None

        # # ! for debugging locally on CPU
        # self.device = torch.device("cpu")

        # for autocast
        if self.device.type == 'cuda':
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif self.device.type == 'mps':
            self.amp_dtype = torch.float16
        else:  # cpu
            self.amp_dtype = torch.bfloat16

        self.model_cfg = model_cfg
        self.eval_cfg = eval_cfg

        # convenience attrs (read-mostly mirrors of cfg fields, kept for call-site brevity)
        self.k_nearest = model_cfg.k_nearest
        self.robot_pose_dim = model_cfg.robot_pose_dim
        self.box_pose_dim = model_cfg.box_pose_dim
        self.n_future_steps = model_cfg.n_future_steps
        self.n_obs_steps = model_cfg.n_obs_steps
        self.horizon = self.n_obs_steps + self.n_future_steps
        self.no_scene_encoder = model_cfg.no_scene_encoder

        self.guidance_scale = eval_cfg.guidance_scale
        self.ddim_eta = eval_cfg.ddim_eta
        self.num_inference_steps = eval_cfg.num_inference_steps
        self.seed = eval_cfg.seed
        self.debug = getattr(eval_cfg, "debug", False)

        # phase_a_only is a training-only flag; train_diffusion sets it from TrainConfig.
        # default False so inference works without ever touching it.
        self.phase_a_only = False

        # noise scheduler is derived from ModelConfig (was previously caller-supplied)
        self.prediction_type = model_cfg.prediction_type
        self.noise_scheduler = DDIMScheduler(
            num_train_timesteps=model_cfg.num_train_timesteps,
            beta_schedule=model_cfg.beta_schedule,
            clip_sample=False,
            prediction_type=self.prediction_type,
        )

        self.normalizer = LinearNormalizer()

        # model setup
        skills = DEFAULT_SKILL_VOCAB if skill_vocab is None else skill_vocab
        n_skills = len(skills)

        model = CausalTrajDecoder(
            D=model_cfg.embedding_dim,
            robot_pose_dim=model_cfg.robot_pose_dim,
            box_pose_dim=model_cfg.box_pose_dim,
            goal_dim=model_cfg.goal_dim,
            N_boxes=model_cfg.k_nearest,
            static_map_n_channels=model_cfg.static_map_n_channels,
            movable_map_n_channels=model_cfg.movable_map_n_channels,
            map_size=model_cfg.map_size,
            num_heads=model_cfg.num_heads,
            num_layers=model_cfg.num_layers,
            n_obs_steps=model_cfg.n_obs_steps,
            n_future_steps=model_cfg.n_future_steps,
            num_skills=n_skills,
            K=2,
            dropout=model_cfg.dropout,
            no_scene_encoder=model_cfg.no_scene_encoder,
            gate_robot_cond=model_cfg.gate_robot_cond,
            indep_phase_t=model_cfg.indep_phase_t,
        )

        model = model.to(self.device)
        ema_model = copy.deepcopy(model)
        self.ema_model = ema_model.to(self.device)

        # multi-gpu setup
        if rank is not None and local_rank is not None:
            self.model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
        else:
            self.model = model

        self.g = torch.Generator(device=str(self.device))
        self.g.manual_seed(self.seed + (self.rank or 0))

    # ********* checkpointing *********
    @classmethod
    def from_checkpoint(cls,
                        diff_model_path: str,
                        eval_cfg: EvalConfig,
                        trained_DDP: bool = False,
                        ):
        diff_ckpt = torch.load(os.path.expanduser(diff_model_path), map_location="cpu")

        # new format: full ModelConfig dict under 'model_cfg'.
        # old format: arch_hparams subset (doesn't include num_train_timesteps, beta_schedule)
        if "model_cfg" in diff_ckpt:
            mc_dict = diff_ckpt["model_cfg"]
        elif "arch_hparams" in diff_ckpt:
            mc_dict = diff_ckpt["arch_hparams"]
        else:
            raise ValueError(f"Checkpoint {diff_model_path} has neither 'model_cfg' nor 'arch_hparams'")

        known = {f.name for f in dataclasses.fields(ModelConfig)}
        filtered = {k: v for k, v in mc_dict.items() if k in known}
        # ! a ckpt saved before indep_phase_t existed has no such key, and was by
        # definition trained without it -> honour that instead of the current default,
        # which would build a robot_t_embedder the weights don't have
        if "indep_phase_t" not in mc_dict:
            filtered["indep_phase_t"] = False
        model_cfg = ModelConfig(**filtered)

        # eval-time override: lets legacy checkpoints (no no_scene_encoder field saved)
        # specify the architecture explicitly without retraining
        if getattr(eval_cfg, "no_scene_encoder", None) is not None:
            model_cfg.no_scene_encoder = eval_cfg.no_scene_encoder

        # same escape hatch for ckpts saved before indep_phase_t existed
        if getattr(eval_cfg, "indep_phase_t", None) is not None:
            model_cfg.indep_phase_t = eval_cfg.indep_phase_t

        policy = cls(model_cfg=model_cfg, eval_cfg=eval_cfg)

        # for DDP training, there's a wrapper module. prefix to remove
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

    # ********* subclass hooks *********
    def sample_future_poses(self, *args, **kwargs):
        """Subclass implements the inference-time denoising policy."""
        raise NotImplementedError

    def _phase_b_robot_window_for_loss(self,
                                       robot_traj: torch.Tensor,
                                       robot_hist: torch.Tensor,
                                       robot_future_clean: torch.Tensor,
                                       robot_eps: torch.Tensor,
                                       timesteps: torch.Tensor) -> torch.Tensor:
        """
        Return the robot trajectory (B, T, robot_pose_dim) that Phase B sees while training
            - Subclass implements to match its inference-time conditioning
        """
        raise NotImplementedError
    
    # ********* shared methods *********
    USES_ROBOT_GATE = False

    def robot_gate(self, timesteps: torch.Tensor):
        """alpha_bar(t) -> fraction of true signal the phase B robot proxy carries"""
        # ! independent of indep_phase_t -> the gate is alpha_bar(t_A) either way, since t_A is
        #   the level the phase B robot conditioning actually carries
        if not (self.USES_ROBOT_GATE and self.model_cfg.gate_robot_cond):
            return None
        return self.noise_scheduler.alphas_cumprod.to(self.device)[timesteps]

    def tweedie_x0(self, x_t, eps, alpha_bar, v_pred=None):
        """
        Clean estimate of x_0 from whatever the model predicts
        """
        if self.prediction_type == "epsilon":
            return (x_t - (1.0 - alpha_bar).sqrt() * eps) / alpha_bar.sqrt()
        elif self.prediction_type == "v_prediction" and v_pred is not None:
            return alpha_bar.sqrt() * x_t - (1.0 - alpha_bar).sqrt() * v_pred
        raise ValueError(f"invalid v_pred for prediction_type={self.prediction_type!r}")

    def model_target(self, clean, eps, timesteps):
        """Training target: eps itself, or the velocity under v_prediction"""
        if self.prediction_type == "v_prediction":
            return self.noise_scheduler.get_velocity(clean, eps, timesteps)
        return eps

    def _phase_forward(self,
                       model,
                       phase: str,  # "A" or "B"
                       traj_window: torch.Tensor,  # (B, T, D)
                       t_batch: torch.Tensor,  # (B,)
                       skill_token: torch.Tensor,
                       goal_pose: torch.Tensor,
                       target_pose: torch.Tensor,
                       robot_pose: torch.Tensor,
                       scene_dict,
                       robot_window: torch.Tensor = None,  # required for phase "B"
                       robot_gate: torch.Tensor = None,
                       robot_t: torch.Tensor = None,  # phase "B" under indep_phase_t
                       ):
        """Single Phase A or Phase B noise prediction wrapped in autocast."""
        with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype):
            return model.forward_phase(
                traj_window, t_batch, skill_token, goal_pose,
                target_pose, robot_pose, scene_dict, phase=phase,
                robot_window=robot_window, robot_gate=robot_gate,
                robot_t=robot_t,
            )

    # def _clip_grad_per_sample(self, grad: torch.Tensor) -> torch.Tensor:
    #     """Per-sample L2-norm clip of a (B, Tp, D) gradient."""
    #     B = grad.shape[0]
    #     gn = grad.reshape(B, -1).norm(dim=-1, keepdim=True).reshape(B, 1, 1)
    #     return grad * torch.clamp(self.grad_max_norm / (gn + 1e-8), max=1.0)

    def _print_per_term_grads(self, term_costs: dict, leaf: torch.Tensor, tag: str = ""):
        """
        Debug helper: per-term gradient norm contribution. Runs autograd.grad once
        per term against `leaf` (typically robot_future) so we can see which cost
        is producing how much of the update.

        ! IMP: uses retain_graph=True so the final cost.backward still works after.
        """
        B = leaf.shape[0]
        for name, tc in term_costs.items():
            # tc is (B,) under reduce=False, a scalar under reduce=True
            cost_val = tc.mean()
            if not tc.requires_grad:
                print(f"  [grad-diag]{tag} {name}: cost={cost_val.item():.5f} |grad|=n/a (no grad_fn)")
                continue
            tg = torch.autograd.grad(cost_val, leaf, retain_graph=True, allow_unused=True)[0]
            gn = 0.0 if tg is None else tg.reshape(B, -1).norm(dim=-1).mean().item()
            print(f"  [grad-diag]{tag} {name}: cost={cost_val.item():.5f} |grad|={gn:.5f}")

    
    # def _anchor_first_waypoint(self,
    #                        noisy_future: torch.Tensor,
    #                        a_prev: torch.Tensor,
    #                        timesteps: torch.Tensor,
    #                        generator=None) -> tuple[torch.Tensor, torch.Tensor]:
    #     """
    #     boundary anchor -> overwrite slot 0 of noisy_future

    #     args:
    #         noisy_future: (B, Tp, D) current noisy trajectory at level t
    #         a_prev: (B, 1, D) the anchor (last observed robot pose, normalized)
    #         timesteps: (B,) per-sample timestep indices
    #     returns:
    #         anchored_future: (B, Tp, D) —> slot 0 replaced
    #         anchor_eps: (B, 1, D) —> the noise that was added at slot 0
    #                         (use this as the loss target at slot 0 during training)
    #     """
    #     abar = self.noise_scheduler.alphas_cumprod.to(noisy_future.device)[timesteps]
    #     abar = abar.view(-1, 1, 1)  # (B, 1, 1) broadcasts over (B, 1, D)
    #     anchor_eps = torch.randn(a_prev.shape, device=noisy_future.device,
    #                             dtype=noisy_future.dtype, generator=generator)
    #     anchor_noised = torch.sqrt(abar) * a_prev + torch.sqrt(1 - abar) * anchor_eps
    #     out = noisy_future.clone()
    #     out[:, :1] = anchor_noised
    #     return out, anchor_eps

    @torch.no_grad()
    def score_plans(self,
                    robot_future_norm: torch.Tensor,
                    object_future_norm: torch.Tensor,
                    *,
                    target_pose: torch.Tensor,
                    goal_pose: torch.Tensor,
                    robot_pose: torch.Tensor,
                    skill_token: torch.Tensor,
                    static_map: torch.Tensor,
                    sdf_field: Optional[torch.Tensor] = None,
                    m_retreat: Optional[torch.Tensor] = None,
                    fixed_d_hat: Optional[torch.Tensor] = None,
                    ) -> torch.Tensor:
        """
        Per-sample (B,) guidance cost of finished plans -> ranks a best-of-N batch
        """
        ec = self.eval_cfg
        B, Tp = robot_future_norm.shape[0], robot_future_norm.shape[1]
        is_push = (skill_token != 0)

        # push axis from plan-start geometry, same lock as the guidance path
        if fixed_d_hat is None:
            geom_delta = goal_pose[..., :2] - target_pose[..., :2]
            fixed_d_hat = geom_delta / geom_delta.norm(dim=-1, keepdim=True).clamp(min=1e-7)

        if m_retreat is None:
            b_bad = bad_approach_indicator(
                robot_pose, target_pose, goal_pose,
                c_align=ec.c_align, c_head=ec.c_head,
                r_g=ec.r_g, r_contact=ec.r_contact,
            )
            b_placed = already_placed_indicator(target_pose, goal_pose, r_placed=ec.r_placed)
            m_retreat = retreat_gate(b_bad, b_placed)

        if sdf_field is None:
            sdf_field = build_sdf_robot_frame(
                static_occ=static_map[:, 0],
                goal_world=goal_pose,
                robot_pose=robot_pose,
                occ_size=self.model_cfg.map_size,
                local_map_width=ec.local_map_width,
                goal_exclusion_radius=ec.goal_exclusion_radius,
            )

        # decode both futures -> unnormalized world frame
        if is_push.any():
            obj_unnorm = self.normalizer.unnormalize(
                {'target_traj': object_future_norm})['target_traj']
            obj_world = CausalTrajDecoder.from_robot_frame(
                obj_unnorm, robot_pose[:, None, :2], robot_pose[:, None, 2])
        else:
            # navigateTo so box doesn't move
            obj_world = target_pose[:, None, :].expand(B, Tp, self.box_pose_dim)

        robot_unnorm = self.normalizer.unnormalize(
            {'robot_traj': robot_future_norm})['robot_traj']
        robot_world = CausalTrajDecoder.from_robot_frame_4d(
            robot_unnorm, robot_pose[:, None, :2], robot_pose[:, None, 2])

        cost, term_costs = guidance_cost(
            target_traj_unnorm=obj_world,
            robot_traj_world_xy=robot_world[..., :2],
            goal_unnorm=goal_pose,
            target_current_unnorm=target_pose,
            robot_pose=robot_pose,
            m_retreat=m_retreat,
            is_push=is_push,
            occ_size=self.model_cfg.map_size,
            local_map_width=ec.local_map_width,
            d_margin=ec.d_margin,
            r_g=ec.r_g,
            alpha=ec.alpha,
            w_under=ec.w_under,
            delta=ec.delta,
            omega_c=ec.omega_c,
            r_clear=ec.r_clear,
            sdf_field=sdf_field,
            d_hat_override=fixed_d_hat,
            reduce=False,  # (B,) per sample so we can rank plans
            debug=self.debug,
        )

        if self.debug:
            best = int(torch.argmin(cost).item())
            print(f"  [bestN-diag] N={B} best={best} "
                  f"cost_min={cost.min().item():.5f} cost_max={cost.max().item():.5f} "
                  f"cost_std={(cost.std().item() if B > 1 else 0.0):.5f}")
            print("  [bestN-diag] best terms: " + " ".join(
                f"{k}={v[best].item():.5f}" for k, v in term_costs.items()))

        return cost

    def _denoise_object_full(self,
                             model,
                             target_history_norm: torch.Tensor,
                             robot_clean_window: torch.Tensor,
                             skill_token: torch.Tensor,
                             goal_pose: torch.Tensor,
                             target_pose: torch.Tensor,
                             robot_pose: torch.Tensor,
                             scene_dict,
                             generator=None,
                             ) -> torch.Tensor:
        """
        Full DDIM denoise of the object trajectory conditioned on a clean robot window
        """
        device = self.device
        B = target_history_norm.shape[0]
        To, Tp = self.n_obs_steps, self.n_future_steps
        scheduler = self.noise_scheduler

        object_future = torch.randn((B, Tp, self.box_pose_dim), device=device, generator=generator)

        for t in scheduler.timesteps:
            timestep = int(t.item())
            t_batch = torch.full((B,), timestep, device=device, dtype=torch.long)
            object_window = torch.cat([target_history_norm, object_future], dim=1)

            with torch.no_grad():
                object_eps_full = self._phase_forward(
                    model, "B", object_window, t_batch, skill_token, goal_pose,
                    target_pose, robot_pose, scene_dict,
                    robot_window=robot_clean_window,
                )

            object_eps = object_eps_full[:, To:]
            object_future = scheduler.step(object_eps, timestep, object_future, eta=self.ddim_eta).prev_sample

        return object_future

    # ********* loss *********
    def compute_loss(self, batch, model=None):
        device = self.device

        if model is None:
            model = self.model

        # robot_traj / target_traj / movable_positions are in obs-step robot frame.
        # goal_pose / target_pose / robot_pose are in WORLD frame 
        robot_traj = batch['robot_traj'].float()
        target_traj = batch['target_traj'].float()
        goal_pose = batch['goal_pose'].float()
        target_pose = batch['target_pose'].float()
        robot_pose = batch['robot_pose'].float()
        movable_positions = batch['movable_positions'].float()
        box_mask = batch['box_mask'].bool()
        static_map = batch['static_map'].float()
        movable_map = batch['movable_map'].float()
        skill_token = batch['skill_token'].long()
        valid_len = batch['valid_len'].long()

        # normalize model inputs that are in robot frame (skip world frame conditioning entries)
        nbatch = self.normalizer.normalize({
            'robot_traj': robot_traj,
            'target_traj': target_traj,
            'movable_positions': movable_positions,
        })
        robot_traj = nbatch['robot_traj']
        target_traj = nbatch['target_traj']
        movable_positions = nbatch['movable_positions']  # (B, K, n_obs, 2)

        B = robot_traj.shape[0]
        To = self.n_obs_steps
        Ta = self.n_future_steps

        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (B,), device=device).long()

        # DF-style: phase B draws its own timestep, independent of phase A's. the (t_A, t_B)
        # pair then spans the full grid -> phase B sees every conditioning quality at every
        # one of its own noise levels, and adaLN tells it which pair it is in
        indep_t = self.model_cfg.indep_phase_t
        obj_timesteps = (
            torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (B,), device=device).long()
            if indep_t else timesteps
        )

        robot_hist = robot_traj[:, :To]  # (B, To, 4)
        robot_future_clean = robot_traj[:, To:]  # (B, Ta, 4)
        obj_hist = target_traj[:, :To]  # (B, To, 2)
        obj_future_clean = target_traj[:, To:]  # (B, Ta, 2)

        # valid-step mask
        valid_future_len = (valid_len - To).clamp(min=0, max=Ta)
        future_mask = (
            torch.arange(Ta, device=device)[None, :] < valid_future_len[:, None]
        ).float()  # (B, Ta)

        # phase A isolation experiment -> keep only NavigateTo samples in the loss
        if self.phase_a_only:
            nav_mask = (skill_token == 0).float()[:, None]
            future_mask = future_mask * nav_mask

        # add noise independently to robot and object futures
        robot_eps = torch.randn(robot_future_clean.shape, device=device, dtype=robot_future_clean.dtype, generator=self.g)
        robot_noised = self.noise_scheduler.add_noise(robot_future_clean, robot_eps, timesteps)

        # # boundary anchor at slot 0 
        # a_prev = robot_hist[:, -1:]
        # robot_noised, anchor_eps = self._anchor_first_waypoint(
        #     robot_noised, a_prev, timesteps, generator=self.g
        # )

        # # loss target for slot 0 must match the noise actually applied 
        # robot_eps = robot_eps.clone()
        # robot_eps[:, :1] = anchor_eps

        obj_eps = torch.randn(obj_future_clean.shape, device=device, dtype=obj_future_clean.dtype, generator=self.g)
        obj_noised = self.noise_scheduler.add_noise(obj_future_clean, obj_eps, obj_timesteps)

        robot_window = torch.cat([robot_hist, robot_noised], dim=1)   # (B, T, 4)
        obj_window = torch.cat([obj_hist, obj_noised], dim=1)  # (B, T, 2)

        # Phase B robot conditioning differs by sampling strategy
        if indep_t:
            # phase B conditions on the same robot latent phase A is denoising, at t_A.
            # no one-step lookahead -> robot_t carries the level instead
            robot_cond_window = robot_window
        else:
            robot_cond_window = self._phase_b_robot_window_for_loss(
                robot_traj=robot_traj,
                robot_hist=robot_hist,
                robot_future_clean=robot_future_clean,
                robot_eps=robot_eps,
                timesteps=timesteps,
            )

        # # ! conditioning sanity test: permute adaLN conditioning across batch.
        # # If the model uses conditioning, loss should go UP (target trajectories no longer match the conditioning).
        # # If loss is unchanged, the model is ignoring conditioning.
        # perm = torch.randperm(B, device=device, generator=self.g)
        # target_pose = target_pose[perm]
        # goal_pose = goal_pose[perm]
        # robot_pose = robot_pose[perm]
        # skill_token = skill_token[perm]

        with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
            robot_pred, obj_pred = model(
                robot_window=robot_window,
                obj_window=obj_window,
                diffusion_t=timesteps,
                skill_token=skill_token,
                goal_pose=goal_pose,
                target_pose=target_pose,
                robot_pose=robot_pose,
                other_box_poses=movable_positions,
                static_map=static_map,
                movable_map=movable_map,
                box_mask=box_mask,
                robot_window_for_phase_b=robot_cond_window,
                robot_gate=self.robot_gate(timesteps),
                obj_diffusion_t=obj_timesteps if indep_t else None,
            )

            robot_pred_future = robot_pred[:, To:]
            obj_pred_future = obj_pred[:, To:]

            # eps under epsilon, velocity under v_prediction
            robot_target = self.model_target(robot_future_clean, robot_eps, timesteps)
            obj_target = self.model_target(obj_future_clean, obj_eps, obj_timesteps)

            # per-feature SE for robot (B, Ta, 4) -> kept un-reduced so can log per feature
            robot_se_per_feat = (robot_pred_future - robot_target) ** 2
            robot_mse = robot_se_per_feat.mean(dim=-1)  # (B, Ta)

            obj_mse = ((obj_pred_future - obj_target) ** 2).mean(dim=-1)  # (B, Ta)

            # zero out object loss for NavigateTo -> object is stationary so phase B not run in inference
            obj_skill_mask = (skill_token != 0).float()[:, None]  # (B, 1)
            obj_future_mask = future_mask * obj_skill_mask  # (B, Ta)

            robot_loss = (robot_mse * future_mask).sum() / future_mask.sum().clamp(min=1)
            obj_loss = (obj_mse * obj_future_mask).sum() / obj_future_mask.sum().clamp(min=1)
            loss = robot_loss + obj_loss

            # per-feature robot loss
            robot_loss_per_feat = (
                robot_se_per_feat * future_mask[..., None]
            ).sum(dim=(0, 1)) / future_mask.sum().clamp(min=1)

        return loss, robot_loss, obj_loss, robot_loss_per_feat

    # ********* training *********
    def train_diffusion(self, cfg: TrainConfig):
        """
        Based on https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/workspace/train_diffusion_unet_image_workspace.py
        """
        os.makedirs(cfg.ckpt_dir, exist_ok=True)

        self.phase_a_only = cfg.phase_a_only

        horizon = self.horizon

        # load env yaml for movable map geometry
        # ! if not given falls back to the old binary movable map from the zarr
        robot_body_polys = None
        box_half_extent = None
        occ_size = None
        local_map_width = None
        robot_radius_px = None
        if cfg.env_config_path is not None:
            import yaml
            with open(cfg.env_config_path, 'r') as f:
                env_cfg = yaml.safe_load(f)

            robot_body_polys = [env_cfg['robot']['vertices']]
            robot_body_polys.extend(env_cfg['robot']['wheel_vertices'])
            robot_body_polys.append(env_cfg['robot']['front_bumper_vertices'])
            box_half_extent = float(env_cfg['box']['length']) / 2.0
            occ_size = int(env_cfg['occ']['local_map_pixel_width'])
            local_map_width = float(env_cfg['occ']['local_map_width'])
            # match collector: robot radius = bumper_width / 2, in pixels
            occ_ppm = occ_size / local_map_width
            robot_radius_px = max(1, int(round(float(env_cfg['robot']['bumper_width']) / 2.0 * occ_ppm)))

        train_ds = Dataset(
            cfg.zarr_path,
            robot_radius_px=robot_radius_px,
            horizon=horizon,
            n_obs=self.n_obs_steps,
            k_nearest=self.k_nearest,
            val_ratio=cfg.val_ratio,
            seed=cfg.seed,
            robot_body_polys=robot_body_polys,
            box_half_extent=box_half_extent,
            goal_render_half=box_half_extent,
            occ_size=occ_size,
            local_map_width=local_map_width,
            morph_aug_prob=cfg.morph_aug_prob,
            morph_aug_kernel=cfg.morph_aug_kernel,
            pose_jitter_xy_std=cfg.pose_jitter_xy_std,
            pose_jitter_angle_std=cfg.pose_jitter_angle_std,
            goal_exclusion_radius=cfg.goal_exclusion_radius,
        )
        val_ds = train_ds.get_validation_dataset()

        self.normalizer = train_ds.get_normalizer()
        self.normalizer.to(self.device)

        if self.rank is not None and self.local_rank is not None:
            train_sampler = torch.utils.data.distributed.DistributedSampler(
                train_ds,
                num_replicas=dist.get_world_size(),
                rank=self.rank,
                drop_last=True,
            )
            train_dataloader = DataLoader(train_ds,
                                          batch_size=cfg.batch_size,
                                          sampler=train_sampler,
                                          num_workers=cfg.num_workers,
                                          shuffle=False,
                                          pin_memory=cfg.pin_memory)
        else:
            train_sampler = None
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

        global_step = 0

        for epoch in range(cfg.num_epochs):
            self.model.train()

            train_losses = []
            train_robot_losses = []
            train_obj_losses = []
            train_robot_per_feat = []  # (N, 4) — per-batch [x, y, sin, cos]
            show_bar = (epoch % 10 == 0)

            # attention logging: enable on first batch every 10 epochs (rank 0 only)
            raw_model = self.model.module if isinstance(self.model, DDP) else self.model
            log_attn = show_bar and (self.rank in (0, None))
            if log_attn:
                for block in raw_model.blocks:
                    block._log_attn = True

            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            for batch_idx, batch in enumerate(train_dataloader):
                # device transfer
                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))

                # compute loss
                loss, robot_loss, obj_loss, robot_loss_per_feat = self.compute_loss(batch)

                # log cross-attention diagnostics after first batch
                if log_attn and batch_idx == 0:
                    log_cross_attention(raw_model, writer, epoch)
                    for block in raw_model.blocks:
                        block._log_attn = False
                    log_attn = False

                loss.backward()

                # step optimizer
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()

                # update ema —> only need one process to update
                src = self.model.module if isinstance(self.model, DDP) else self.model
                if self.rank in (0, None):
                    ema.step(src)

                # logs
                loss_val = float(loss.detach().cpu())
                robot_loss_val = float(robot_loss.detach().cpu())
                obj_loss_val = float(obj_loss.detach().cpu())
                robot_per_feat_val = robot_loss_per_feat.detach().cpu().numpy()
                train_losses.append(loss_val)
                train_robot_losses.append(robot_loss_val)
                train_obj_losses.append(obj_loss_val)
                train_robot_per_feat.append(robot_per_feat_val)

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

            if (self.rank in (0, None)) and show_bar:
                train_robot_pf = np.mean(np.stack(train_robot_per_feat, axis=0), axis=0)  # (4,)
                print(f"Epoch {epoch} Average Train loss: {train_loss:.4f} "
                      f"(phase A: {train_robot_loss:.4f}, phase B: {train_obj_loss:.4f}) | "
                      f"phase A per-feat: x={train_robot_pf[0]:.4f} y={train_robot_pf[1]:.4f} "
                      f"sin={train_robot_pf[2]:.4f} cos={train_robot_pf[3]:.4f}")

            # ****** validation for the epoch ********
            self.model.eval()
            self.ema_model.eval()

            if (epoch % cfg.val_every) == 0:
                self._run_validation(epoch, val_dataloader, writer)

            # ****** checkpointing ***********
            if (epoch % cfg.ckpt_every) == 0:
                self._save_checkpoint(chkpoint_run_dir, epoch, global_step, optimizer)

        writer.close()

    def _save_checkpoint(self, chkpoint_run_dir, epoch, global_step, optimizer):
        ckpt_path = os.path.join(chkpoint_run_dir, f"epoch_{epoch:04d}.pt")

        # sync before and after a save
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        if self.rank in (0, None):
            # only save from one process (params are identical across processes)
            torch.save({
                "epoch": epoch,
                "global_step": global_step,
                "model": self.model.state_dict(),
                "ema_model": self.ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "normalizer": self.normalizer.state_dict(),
                "model_cfg": dataclasses.asdict(self.model_cfg),
            }, ckpt_path)

        if dist.is_available() and dist.is_initialized():
            dist.barrier()
            # then load this model across all processes (reduces write overhead)
            map_location = {f'cuda:0': f'cuda:{self.local_rank}'}
            training_dict = torch.load(ckpt_path, map_location=map_location, weights_only=True)
            self.model.load_state_dict(training_dict["model"])
            self.ema_model.load_state_dict(training_dict["ema_model"])
            optimizer.load_state_dict(training_dict["optimizer"])
            self.normalizer.load_state_dict(training_dict["normalizer"])

    def _run_validation(self, epoch, val_dataloader, writer):
        device = self.device

        with torch.no_grad():
            val_batch_losses = []
            val_ema_batch_losses = []
            val_robot_losses = []
            val_obj_losses = []
            val_robot_per_feat = []  # list of (4,) [x, y, sin, cos]
            # ! increasing this from 4 to try to stabalize the reconstruction loss
            sample_batches = 32  # average val metrics over this num of batches

            T_max = self.noise_scheduler.config.num_train_timesteps
            recon_t_values = [T_max // 10, T_max // 4, T_max // 2]
            recon_mses_by_t = {t: [] for t in recon_t_values}
            recon_ema_mses_by_t = {t: [] for t in recon_t_values}

            for vbatch_idx, vbatch in enumerate(val_dataloader):
                vbatch = dict_apply(vbatch, lambda x: x.to(device, non_blocking=True))

                vloss_model, v_robot, v_obj, v_robot_per_feat = self.compute_loss(vbatch, model=self.model)
                vloss_ema_model, _, _, _ = self.compute_loss(vbatch, model=self.ema_model)
                val_batch_losses.append(float(vloss_model.detach().cpu()))
                val_ema_batch_losses.append(float(vloss_ema_model.detach().cpu()))
                val_robot_losses.append(float(v_robot.detach().cpu()))
                val_obj_losses.append(float(v_obj.detach().cpu()))
                val_robot_per_feat.append(v_robot_per_feat.detach().cpu().numpy())

                # reconstruction MSE: one-step x0 prediction at multiple t values
                if vbatch_idx < sample_batches:
                    self._accumulate_recon_mse(vbatch, recon_t_values, recon_mses_by_t, recon_ema_mses_by_t)

            # averaged sample metrics per t value
            for t_int in recon_t_values:
                if recon_mses_by_t[t_int]:
                    writer.add_scalar(f"val/recon_mse_t{t_int}", float(np.mean(recon_mses_by_t[t_int])), epoch)
                if recon_ema_mses_by_t[t_int]:
                    writer.add_scalar(f"val/recon_mse_ema_t{t_int}", float(np.mean(recon_ema_mses_by_t[t_int])), epoch)
            if recon_ema_mses_by_t[recon_t_values[0]] and (self.rank in (0, None)):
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

                if self.rank in (0, None):
                    val_robot_pf = np.mean(np.stack(val_robot_per_feat, axis=0), axis=0)  # (4,)
                    print(f"Epoch {epoch} Average Val loss: {val_loss:.4f} "
                          f"(phase A: {val_robot_loss:.4f}, phase B: {val_obj_loss:.4f}), "
                          f"Average Val EMA loss: {val_ema_loss:.4f} | "
                          f"phase A per-feat: x={val_robot_pf[0]:.4f} y={val_robot_pf[1]:.4f} "
                          f"sin={val_robot_pf[2]:.4f} cos={val_robot_pf[3]:.4f}")

    def _accumulate_recon_mse(self, vbatch, recon_t_values, recon_mses_by_t, recon_ema_mses_by_t):
        """
        One-step x0 reconstruction MSE at fixed t values, averaged over a few val batches
        """
        device = self.device

        robot_traj_v = vbatch['robot_traj'].float()
        target_traj_v = vbatch['target_traj'].float()
        goal_pose_v = vbatch['goal_pose'].float()
        target_pose_v = vbatch['target_pose'].float()
        robot_pose_v = vbatch['robot_pose'].float()
        movable_v = vbatch['movable_positions'].float()
        box_mask_v = vbatch['box_mask'].bool()
        static_map_v = vbatch['static_map'].float()
        movable_map_v = vbatch['movable_map'].float()
        skill_tok_v = vbatch['skill_token'].long()
        valid_len_v = vbatch['valid_len'].long()

        nvbatch = self.normalizer.normalize({
            'robot_traj': robot_traj_v,
            'target_traj': target_traj_v,
            'movable_positions': movable_v,
        })
        robot_traj_v = nvbatch['robot_traj']
        target_traj_v = nvbatch['target_traj']
        movable_v = nvbatch['movable_positions']

        To = self.n_obs_steps
        robot_hist_v = robot_traj_v[:, :To]
        robot_future_v = robot_traj_v[:, To:]
        obj_hist_v = target_traj_v[:, :To]
        obj_future_v = target_traj_v[:, To:]

        B_v = robot_traj_v.shape[0]
        Ta = robot_future_v.shape[1]

        valid_future_len = (valid_len_v - To).clamp(min=0, max=Ta)
        future_mask = (
            torch.arange(Ta, device=device)[None, :] < valid_future_len[:, None]
        ).float()

        # phase A isolation experiment: keep only NavigateTo (skill_token == 0) samples
        if self.phase_a_only:
            nav_mask_v = (skill_tok_v == 0).float()[:, None]
            future_mask = future_mask * nav_mask_v

            # ! IMP: skip the recon batch entirely if no NavigateTo samples are present
            if future_mask.sum() == 0:
                return

        # mask out object recon for NavigateTo
        obj_skill_mask_v = (skill_tok_v != 0).float()[:, None]
        obj_future_mask_v = future_mask * obj_skill_mask_v  # (B, Ta)

        for t_int in recon_t_values:
            t_bv = torch.full((B_v,), t_int, device=device, dtype=torch.long)

            # noise robot and object futures
            r_noise_v = torch.randn(robot_future_v.shape, device=device, dtype=robot_future_v.dtype, generator=self.g)
            o_noise_v = torch.randn(obj_future_v.shape, device=device, dtype=obj_future_v.dtype, generator=self.g)
            r_noised = self.noise_scheduler.add_noise(robot_future_v, r_noise_v, t_bv)
            o_noised = self.noise_scheduler.add_noise(obj_future_v, o_noise_v, t_bv)

            # a_prev_v = robot_hist_v[:, -1:]
            # r_noised, r_anchor_eps = self._anchor_first_waypoint(
            #     r_noised, a_prev_v, t_bv, generator=self.g
            # )
            # r_noise_v = r_noise_v.clone()
            # r_noise_v[:, :1] = r_anchor_eps

            robot_win = torch.cat([robot_hist_v, r_noised], dim=1)
            obj_win = torch.cat([obj_hist_v, o_noised], dim=1)

            # ! under indep_phase_t this probes the DIAGONAL (t_A == t_B == t_int) so the
            #   numbers stay comparable to the shared-timestep runs
            if self.model_cfg.indep_phase_t:
                robot_cond_v = robot_win
            else:
                robot_cond_v = self._phase_b_robot_window_for_loss(
                    robot_traj=robot_traj_v,
                    robot_hist=robot_hist_v,
                    robot_future_clean=robot_future_v,
                    robot_eps=r_noise_v,
                    timesteps=t_bv,
                )

            for mdl, mse_dict in [(self.model, recon_mses_by_t),
                                   (self.ema_model, recon_ema_mses_by_t)]:
                with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                    r_eps, o_eps = mdl(
                        robot_window=robot_win, obj_window=obj_win,
                        diffusion_t=t_bv, skill_token=skill_tok_v,
                        goal_pose=goal_pose_v, target_pose=target_pose_v,
                        robot_pose=robot_pose_v,
                        other_box_poses=movable_v,
                        static_map=static_map_v, movable_map=movable_map_v,
                        box_mask=box_mask_v,
                        robot_window_for_phase_b=robot_cond_v,
                        robot_gate=self.robot_gate(t_bv),
                        obj_diffusion_t=t_bv if self.model_cfg.indep_phase_t else None)

                # one-step x0 prediction (direct inversion)
                abar = self.noise_scheduler.alphas_cumprod[t_int].to(device)
                r_out = r_eps[:, To:]
                o_out = o_eps[:, To:]
                if self.prediction_type == "v_prediction":
                    r_x0 = self.tweedie_x0(r_noised, None, abar, v_pred=r_out)
                    o_x0 = self.tweedie_x0(o_noised, None, abar, v_pred=o_out)
                else:
                    r_x0 = self.tweedie_x0(r_noised, r_out, abar)
                    o_x0 = self.tweedie_x0(o_noised, o_out, abar)
                robot_step_mse = ((r_x0 - robot_future_v) ** 2).mean(dim=-1)  # (B, Ta)
                obj_step_mse = ((o_x0 - obj_future_v) ** 2).mean(dim=-1)  # (B, Ta)

                robot_recon = (robot_step_mse * future_mask).sum() / future_mask.sum().clamp(min=1)
                obj_recon = (obj_step_mse * obj_future_mask_v).sum() / obj_future_mask_v.sum().clamp(min=1)
                masked_mse = robot_recon + obj_recon
                mse_dict[t_int].append(masked_mse.item())
