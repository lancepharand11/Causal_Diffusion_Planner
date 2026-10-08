import os
import copy
import dataclasses
import numpy as np
import torch
from datetime import datetime
from dataclasses import dataclass
from typing import Optional

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from diffusers import DDIMScheduler

from pusht.dataset import PushTDataset
from pusht.adaptive_DF_decoder import CausalTrajDecoder as PushTTrajDecoder
from trajectory_planner.planner_components.normalizer import LinearNormalizer
from trajectory_planner.planner_components.ema_model import EMAModel
from trajectory_planner.planner_components.lr_scheduler import get_scheduler
from envs_training.training_offline_methods.utils.pytorch_util import dict_apply, optimizer_to

T_OUTLINE = [0, 1, 2, 5, 6, 7, 4, 3]


@dataclass
class ModelConfig:
    """
    Architecture + diffusion-noise hyperparams. Used to reconstruct the model at eval time
    """
    # architecture
    embedding_dim: int = 256
    num_heads: int = 4  # prev: 8
    num_layers: int = 6  # prev: 4
    dropout: float = 0.1
    # horizon
    n_obs_steps: int = 2
    n_future_steps: int = 14
    # pose dims
    robot_pose_dim: int = 2  # holonomic agent -> no heading to predict
    t_pose_dim: int = 16

    # noise scheduler (baked in at train time, must match at eval)
    num_train_timesteps: int = 1000
    beta_schedule: str = "squaredcos_cap_v2"
    # ! lives here so it is SAVED with the weights and restored by from_checkpoint
    prediction_type: str = "v_prediction"


@dataclass
class PushTEvalConfig:
    """
    Inference-time guidance knobs. Mirrors InterleaveEvalConfig but in PIXELS
    -> the mobile-robot values are metres and do NOT carry over
    """
    # 'mpgd': grad wrt x_0, Phase A no_grad, MPGD Eq.8 rescale
    # 'dps': grad wrt x_t (Phase A WITH grad), scheduler.step then subtract the grad
    guidance_method: str = 'dps'

    # guidance window. Active for t in [end_t, start_t) under MPGD
    #   -> for DPS only the start gate is used
    guidance_start_frac: float = 0.05
    guidance_end_frac: float = 0.0

    guidance_scale: float = 0.001  # backup if a c_i is None
    cost_tol: float = 5e-4  # skip a term below this -> avoids normalizing pure noise
    debug: bool = True

    # user set tuning weights
    c_place: Optional[float] = 0.025  # prev: 0.025 centroid translation
    c_rot: Optional[float] = 0.0  # prev: 0.025 endpoint rotation
    c_pred: Optional[float] = 0.013  # prev: 0.013
    c_retreat: Optional[float] = 0.0  # prev: 0.051

    # ! all lengths in PIXELS. T extent = 141.5 px, agent radius = 15 px
    # placement (C_place)
    r_g: float = 80.0  # near-goal slot -> shaping switches on inside this
    alpha: float = 10.0
    w_under: float = 75.0
    delta: float = 38.0
    # rotation (C_rot)
    theta_g: float = 0.524  # 30 deg. beyond this a turn isn't reachable in one horizon
    # mode indicators
    c_align: float = 0.5  # ! NOT the mobile robots 0.866
    r_contact: float = 30.0  # agent within this of the T's surface counts as in contact
    # ! _closest_on_outline measures to the agent CENTRE. obj_lvl_floor subtracts this to
    # get the surface gap, otherwise phi is only 0.5 at real contact and floor never hits 0
    agent_radius: float = 15.0
    # ! how resolved an object token has to be to be worth returning. alpha_bar(k_o) is the
    # fraction of real signal in it -> 0.9 is about 6 px of leftover surface gap
    obj_resolve_min_alpha: float = 0.95
    # ! contact gate on the object schedule. Inference only, so both run off one checkpoint
    #   True  -> floor holds k_o at K-1 where no contact is predicted (the object is frozen)
    #   False -> no gate, k_o just tracks k_r
    contact_gate: bool = True
    # spec: "use the goal tolerance here". PushT's is coverage 0.95 = 1.88 px translation
    r_placed: float = 3.5  # prev: 1.88
    # retreat (C_retreat)
    r_clear: float = 75.0


@dataclass
class TrainConfig:
    npz_path: str = "pusht/data/pusht_data.npz"
    num_epochs: int = 500
    batch_size: int = 64
    num_workers: int = 4
    lr: float = 1.0e-4
    weight_decay: float = 1.0e-5
    scheduler_type: str = "cosine"
    scheduler_warmup_ratio: float = 0.05
    log_dir: str = "runs_pusht_diff"
    ckpt_dir: str = "checkpoints_pusht_diff"
    ckpt_every: int = 10
    val_every: int = 5
    val_ratio: float = 0.1
    seed: int = 42
    pin_memory: bool = True


class PushTAdaptiveDiffForce:
    """
    Everything the model consumes is prepared by the dataset (robot frame, unnormalized)
        - robot_traj: (T, 2) agent xy
        - target_traj: (T, 16) block keypoints -> the DIFFUSION TARGET
        - block_kp: (16,) block keypoints at obs_step -> conditioning, per keypoint
        - kp_disp: (16,) goal_kp - block_kp -> conditioning, per keypoint
        - dist: (1,) centroid distance

    Subclasses implement sample_future_poses and _phase_b_robot_window_for_loss
    """
    def __init__(self,
                 model_cfg: ModelConfig,
                 num_inference_steps: int = 100,
                 ddim_eta: float = 0.0,
                 seed: int = 42,
                 rank: Optional[int] = None,
                 local_rank: Optional[int] = None,
                 eval_cfg: Optional[PushTEvalConfig] = None,
                 ):
        # set device using local rank. multi-gpu vs single gpu setup
        if rank is not None and local_rank is not None:
            self.device = torch.device(f"cuda:{local_rank}")
            self.rank = rank
            self.local_rank = local_rank
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.rank = None
            self.local_rank = None

        # for autocast
        if self.device.type == 'cuda':
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.amp_dtype = torch.bfloat16

        self.model_cfg = model_cfg
        self.n_obs_steps = model_cfg.n_obs_steps
        self.n_future_steps = model_cfg.n_future_steps
        self.horizon = self.n_obs_steps + self.n_future_steps
        self.robot_pose_dim = model_cfg.robot_pose_dim
        self.t_pose_dim = model_cfg.t_pose_dim

        self.num_inference_steps = num_inference_steps
        self.ddim_eta = ddim_eta
        self.seed = seed
        
        self.prediction_type = model_cfg.prediction_type
        self.train_cfg = None
        
        # guidance or inference time knobs -> only read when sample_future_poses runs with apply_guidance
        self.eval_cfg = eval_cfg if eval_cfg is not None else PushTEvalConfig()
        self.guidance_scale = self.eval_cfg.guidance_scale
        self.guidance_start_frac = self.eval_cfg.guidance_start_frac
        self.debug = self.eval_cfg.debug
        self.r_contact = self.eval_cfg.r_contact
        self.agent_radius = self.eval_cfg.agent_radius
        self.obj_resolve_min_alpha = self.eval_cfg.obj_resolve_min_alpha
        self.contact_gate = self.eval_cfg.contact_gate

        self.noise_scheduler = DDIMScheduler(
            num_train_timesteps=model_cfg.num_train_timesteps,
            beta_schedule=model_cfg.beta_schedule,
            clip_sample=False,
            prediction_type=self.prediction_type,
        )

        self.normalizer = LinearNormalizer()

        model = PushTTrajDecoder(
            K=2,
            D=model_cfg.embedding_dim,
            num_heads=model_cfg.num_heads,
            num_layers=model_cfg.num_layers,
            n_obs_steps=model_cfg.n_obs_steps,
            n_future_steps=model_cfg.n_future_steps,
            robot_pose_dim=model_cfg.robot_pose_dim,
            t_pose_dim=model_cfg.t_pose_dim,
            dropout=model_cfg.dropout,
            # OLD: gate_robot_cond=... -> k_r carries this now, decoder no longer takes it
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
                        num_inference_steps: int = 100,
                        ddim_eta: float = 0.0,
                        trained_DDP: bool = False,
                        eval_cfg: Optional[PushTEvalConfig] = None,
                        ):
        diff_ckpt = torch.load(os.path.expanduser(diff_model_path), map_location="cpu")

        known = {f.name for f in dataclasses.fields(ModelConfig)}
        filtered = {k: v for k, v in diff_ckpt["model_cfg"].items() if k in known}
        model_cfg = ModelConfig(**filtered)

        policy = cls(model_cfg=model_cfg, num_inference_steps=num_inference_steps,
                     ddim_eta=ddim_eta, eval_cfg=eval_cfg)

        # for DDP training, there's a wrapper module. prefix to remove
        from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

        def _load(sd, module):
            sd = {k: v.to(policy.device) if isinstance(v, torch.Tensor) else v for k, v in sd.items()}
            if trained_DDP:
                consume_prefix_in_state_dict_if_present(sd, prefix="module.")
            module.load_state_dict(sd)

        _load(diff_ckpt["model"], policy.model)
        _load(diff_ckpt["ema_model"], policy.ema_model)

        if "normalizer" not in diff_ckpt:
            raise ValueError("Expected normalizer to be apart of dict")
        policy.normalizer.load_state_dict(diff_ckpt["normalizer"])
        policy.normalizer.to(policy.device)

        return policy


    # ********* shared methods *********
    # def robot_gate(self, timesteps: torch.Tensor):
    #     """
    #     alpha_bar(t) -> fraction of true signal the phase B robot proxy actually contains

    #     ! must be used during inference time too
    #     """
    #     if not self.model_cfg.gate_robot_cond:
    #         return None
    #     return self.noise_scheduler.alphas_cumprod.to(self.device)[timesteps]

    def ddim_step(self, x_t, v_pred, eps_pred, k, k_next, return_x0=False):
        """
        k, k_prev: (B, T)
        """
        alpha_t, alpha_prev = self._broad_sch(k), self._broad_sch(k_next) 
        
        if self.prediction_type == "v_prediction" and v_pred is not None:
            x_0 = self.tweedie_x0(x_t, None, alpha_t, v_pred)
            eps = alpha_t.sqrt() * v_pred + (1 - alpha_t).sqrt() * x_t
        elif self.prediction_type == "epsilon" and eps_pred is not None:
            x_0 = self.tweedie_x0(x_t, eps_pred, alpha_t, None)
            eps = eps_pred
        else:
            raise ValueError("Invalid v pred or pred type")

        next_sample = alpha_prev.sqrt() * x_0 + (1 - alpha_prev).sqrt() * eps
        
        if return_x0:
            return next_sample, x_0

        return next_sample

    
    def tweedie_x0(self, x_t, eps, alpha_bar, v_pred=None):
        """
        Clean estimate of x_0
        
        x_t : (B, T, 2)
        
        """
        if self.prediction_type == "epsilon":
            x_0 = (x_t - (1.0 - alpha_bar).sqrt() * eps) / alpha_bar.sqrt()
        elif self.prediction_type == "v_prediction" and v_pred is not None:
            x_0 = alpha_bar.sqrt() * x_t - (1.0 - alpha_bar).sqrt() * v_pred
        else:
            raise ValueError("Invalid v pred or pred type")
        
        return x_0


    def normalize_batch(self, batch):
        """
        Everything the model sees is normalized here
        """
        return self.normalizer.normalize({
            'robot_traj': batch['robot_traj'].float(),
            'target_traj': batch['target_traj'].float(),
            'block_kp': batch['block_kp'].float(),
            'kp_disp': batch['kp_disp'].float(),
            'dist': batch['dist'].float(),
            # ! adaptive_DF only -> the two phase planners never fit this key, so it must
            # NOT be added to pusht_diff_core.normalize_batch or their checkpoints KeyError
            'dist_rb': batch['dist_rb'].float(),
        })
        
    
    def _broad_sch(self, k):
        """
        args:
            - k: (B, T)
            
        returns: (B, T, 1)
        """ 
        return self.noise_scheduler.alphas_cumprod.to(k.device)[k].unsqueeze(-1)


    # ********* loss *********
    def compute_loss(self, batch, model=None, global_step: int = 0):
        device = self.device

        if model is None:
            model = self.model

        nbatch = self.normalize_batch(batch)
        robot_traj = nbatch['robot_traj']
        target_traj = nbatch['target_traj']
        block_kp = nbatch['block_kp']
        kp_disp = nbatch['kp_disp']
        dist = nbatch['dist']  # block centroid -> goal
        dist_rb = nbatch['dist_rb']  # agent -> block centroid

        B = robot_traj.shape[0]
        To = self.n_obs_steps
        Ta = self.n_future_steps
        
        T_train = self.noise_scheduler.config.num_train_timesteps
        k_r = torch.randint(0, T_train, (B, Ta), device=device).long()
        k_o = torch.randint(0, T_train, (B, Ta), device=device).long()
        
        robot_hist = robot_traj[:, :To]  # (B, To, 2)
        robot_future_clean = robot_traj[:, To:]  # (B, Ta, 2)
        obj_hist = target_traj[:, :To]  # (B, To, 16)
        obj_future_clean = target_traj[:, To:]  # (B, Ta, 16)

        # add noise independently to robot and object futures
        # ! unique alpha for each token
        alpha_r, alpha_o = self._broad_sch(k_r), self._broad_sch(k_o)  # (B, Ta, 1)
        
        robot_eps = torch.randn(robot_future_clean.shape, device=device, dtype=robot_future_clean.dtype, generator=self.g)
        robot_noised = alpha_r.sqrt() * robot_future_clean + (1 - alpha_r).sqrt() * robot_eps
        
        obj_eps = torch.randn(obj_future_clean.shape, device=device, dtype=obj_future_clean.dtype, generator=self.g)
        obj_noised = alpha_o.sqrt() * obj_future_clean + (1 - alpha_o).sqrt() * obj_eps

        robot_window = torch.cat([robot_hist, robot_noised], dim=1)  # (B, T, 2)
        obj_window = torch.cat([obj_hist, obj_noised], dim=1)  # (B, T, 16)
        
        with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
            robot_pred, obj_pred = model(
                robot_window=robot_window, 
                t_block_window=obj_window, 
                k_r=k_r, 
                k_o=k_o,
                kp_disp_vec=kp_disp,
                block_kp_rf=block_kp,
                dist_bg=dist,
                dist_rb=dist_rb,
            )

        with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
            if self.prediction_type == "v_prediction":
                robot_target = alpha_r.sqrt() * robot_eps - (1 - alpha_r).sqrt() * robot_future_clean
                obj_target = alpha_o.sqrt() * obj_eps - (1 - alpha_o).sqrt() * obj_future_clean
            else:
                robot_target = robot_eps
                obj_target = obj_eps
            
            robot_se_per_feat = (robot_pred[:, To:] - robot_target) ** 2
            obj_se_per_feat = (obj_pred[:, To:] - obj_target) ** 2

            robot_loss = robot_se_per_feat.mean()
            obj_loss = obj_se_per_feat.mean()
            loss = robot_loss + obj_loss

            robot_loss_per_feat = robot_se_per_feat.mean(dim=(0, 1))

        return loss, robot_loss, obj_loss, robot_loss_per_feat


    # ********* inference *********
    @staticmethod
    def _phi(e, r):
        """
        Soft linear. phi = 1 at e=0, ramps linearly to 0 at e=r.
        ! IMP: pass a detached tensor in
        """
        return torch.clamp(1.0 - e / r, min=0.0)


    @staticmethod
    def _closest_on_outline(kp_world: torch.Tensor,
                        pts: torch.Tensor):
        """
        Closest point on the T's boundary to each query point
        
        args:
            - kp_world: (B, M, Kp) T block keypoints, ONE POSE PER QUERY POINT
                        ! the block is PUSHED during the horizon, so measuring every step
                        against the obs_step pose reads as the robot retreating exactly
                        while it is pushing -> the gate must move with the block
            - pts: (B, M, 2) query points

        NOTE: M would be Tp in the case where the points are a future traj

        returns: q (B, M, 2) closest boundary points, d (B, M) distances
        """
        B, M, _ = pts.shape

        kp = kp_world.reshape(B, M, -1, 2)  # (B, M, N, 2)
        a_ = kp[:, :, T_OUTLINE]  # (B, M, N, 2)
        b_ = a_.roll(shifts=-1, dims=2)
        ab = b_ - a_  # edges as vectors
        p = pts.unsqueeze(2)  # (B, M, 1, 2)
        
        dot = ((p - a_) * ab).sum(dim=-1, keepdim=True)  # (B, M, N, 1)
        
        # normalize to a frac, which says how far along the edge r_Xy is
        t = dot / ab.pow(2).sum(-1, keepdim=True)
        q = a_ + t.clamp(0.0, 1.0) * ab
        d, closest_idx = (q - p).norm(dim=-1).min(dim=-1)  # (B, M)
        q = q.gather(2, closest_idx[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        
        return q, d


    def obj_lvl_floor(self, robot_x0, obj_pose, K):
        """
        robot_x0: (B, Tp, 2) denoised robot traj, UNNORMALIZED
        obj_pose: (B, Tp, Kp) denoised T block traj, UNNORMALIZED. PER horizon step, so the
                  gate follows the block as it is pushed rather than measuring to a pose
                  that goes stale the moment contact starts
        K: scalar, highest diffusion timestep

        ! both just have to be in the SAME frame. This is a distance and the agent frame is
        translation only, so world and agent frame give the identical number

        if the robot isn't in contact with the obj, then the obj isn't allowed 
        to be denoised
        
        NOTE: K = frozen/skipped and 0 = free to fully denoise
        """
        _, d_rb = self._closest_on_outline(obj_pose, robot_x0)
        gap = torch.clamp(d_rb - self.agent_radius, min=0.0)  # agent surf to block outline
        soft_gate = self._phi(gap, self.r_contact)  # (B, Tp)

        return ((K - 1) * (1 - soft_gate)).long()


    def next_obj_lvl(self, k_o, k_r_next, floor, rows_left):
        """
        args: all (B, Tp) except for step_size which is a constant
            - k_o: per token noise lvl for the object traj points 
            - k_r_next: next " " for the robot traj points 
            - floor: as low as the object can be denoised to, for now
            - rows_left: how many robot denoising steps are left, want the object denoising 
            to finish at the same time so we skip steps
                ! if issues, check this, could be a problem

        NOTE: 
            - k_r_next prevents the object from being denoised more than the robot 
            - floor prevents parts (or all) of the object traj from being denoised significantly 
            if the robot isnt in contact with the object -> soft gate is used so object traj can 
            start to be denoised once robot is within a margin (see obj_lvl_floor)
            - if theres an error in 1 tweedie est, dont want to commit to denoising the entire object 
            traj. 
            - should be guaranteed to reach 0, if there truly is contact between the robot and object
                - floor would consistently be 0 in this case, k_r_next will eventually reach 0, 
                so k_o - stride would then take k_o to 0 at the same time as the robot traj 
        """
        stride = k_o // max(1, rows_left)
        k_o_next = torch.maximum(k_o - stride, torch.maximum(floor, k_r_next))
        k_o_next = torch.minimum(k_o_next, k_o).clamp(min=0)  # monotone schedule req

        return k_o_next


    # ! IMP: remove if adding guidance
    @torch.no_grad
    def sample_future_poses(self,
                            robot_history_norm: torch.Tensor,
                            target_history_norm: torch.Tensor,
                            block_kp_norm: torch.Tensor,
                            kp_disp_norm: torch.Tensor,
                            dist_norm: torch.Tensor,
                            dist_rb_norm: torch.Tensor,
                            target_pose: torch.Tensor = None,
                            goal_pose: torch.Tensor = None,
                            robot_pose: torch.Tensor = None,
                            use_ema: bool = True,
                            apply_guidance: bool = False,
                            score_only: bool = False,
                            guidance_method: str = None,
                            generator=None,
                            ):
        """
        args: the *_norm ones are normalized and in the obs-step agent frame
            robot_history_norm: (B, To, robot_pose_dim)
            target_history_norm: (B, To, t_pose_dim)
            block_kp_norm: (B, t_pose_dim) block keypoints at obs_step
            kp_disp_norm: (B, t_pose_dim) goal_kp - block_kp
            dist_norm: (B, 1) block centroid -> goal distance
            dist_rb_norm: (B, 1) agent -> block centroid distance
            target_pose: (B, Kp) WORLD T block keypoints at obs_step. guidance only
            goal_pose: (B, Kp) WORLD goal keypoints. guidance only
            robot_pose: (B, 2) WORLD agent xy at obs_step. guidance only
            apply_guidance: needs the three WORLD args above
            score_only: cost is computed for RANKING the B draws but no gradient step is
                        applied -> plans stay on the model's own manifold. Isolates
                        best-of-N from DPS, which otherwise stack

        returns: robot_future (B, Tp, robot_pose_dim),
                 obj_future (B, Tp, t_pose_dim) or None if EVERY draw abstained,
                 valid (B,) bool -> which draws resolved and may be ranked,
                 None -> 4-tuple so the rollout unpacks the same shape as the others
        """
        device = self.device 
        
        model = self.ema_model if use_ema else self.model
        B = robot_history_norm.shape[0]
        To, Tp = self.n_obs_steps, self.n_future_steps
        scheduler = self.noise_scheduler
        scheduler.set_timesteps(self.num_inference_steps, device=device)
        
        robot_future = torch.randn((B, Tp, self.robot_pose_dim), device=device, generator=generator)
        obj_future = torch.randn((B, Tp, self.t_pose_dim), device=device, generator=generator)
        
        K = scheduler.config.num_train_timesteps
        step_size = K // self.num_inference_steps
        
        lag = K // (2 * Tp)  # lag applied per token over the future horizon (i.e later steps are noiser)
        # lag applied over the object traj, should be noised higher than its corresp robot token at step i 
        stream_lag = K // 4 
        max_lag = (Tp - 1) * lag + stream_lag
        n_rows = (K - 1 + max_lag) // step_size + 1
        
        offset_r = torch.arange(Tp, device=device) * lag
        offset_o = offset_r + stream_lag 
        
        # ! REM: 0, K - 1 for the alphas
        k_o = torch.full((B, Tp), K - 1, device=device, dtype=torch.long)
        k_r = torch.full((B, Tp), K - 1, device=device, dtype=torch.long)
        
        def levels(t):
            return ((t + offset_r).clamp(0, K - 1).expand(B, Tp), 
                    (t + offset_o).clamp(0, K - 1).expand(B, Tp))

        block_kp_px = self.normalizer.unnormalize({'block_kp': block_kp_norm})['block_kp']

        # n_rows = len(scheduler.timesteps)
        # for row, t in enumerate(scheduler.timesteps):
        for row in range(n_rows):
            # # ! INCLUDING this step -> hits 1 on the last one, where stride = k_o so a
            # # released token lands on 0 at the same step the robot does
            # rows_left = n_rows - row

            # t = int(t)
            # t_next = max(t - step_size, 0)

            # # k_r = torch.full((B, Tp), t, device=device, dtype=torch.long)
            # # k_r_next = torch.full((B, Tp), t_next, device=device, dtype=torch.long)
            # for i in Tp:
            #     k_r[:, i] = (t + i * lag)
            #     k_r[:, i].clamp_(max=K-1)
            #     k_o[:, i] = k_r[:, i] + stream_lag
            #     k_o[:, i].clamp_(max=K-1)

            # k_r_next = 
            t = (K - 1) - row * step_size  # will go - but it gets clamped
            k_r, k_o = levels(t)
            k_r_next, k_o_next = levels(t - step_size)
            
            # ! ONE pass, both streams at their own levels, both heads read out. The robot
            # token IS the stream being denoised, not a Tweedie mean used as conditioning
            robot_window = torch.cat([robot_history_norm, robot_future], dim=1)
            obj_window = torch.cat([target_history_norm, obj_future], dim=1)
            with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                robot_out, obj_out = model(
                    robot_window=robot_window,
                    t_block_window=obj_window,
                    k_r=k_r,
                    k_o=k_o,
                    kp_disp_vec=kp_disp_norm,
                    block_kp_rf=block_kp_norm,
                    dist_bg=dist_norm,
                    dist_rb=dist_rb_norm,
                )
            # both heads emit the FULL window -> keep the future half
            robot_out = robot_out[:, To:].float()
            obj_out = obj_out[:, To:].float()

            robot_x0 = None
            if self.prediction_type == "v_prediction":
                robot_future, robot_x0 = self.ddim_step(robot_future, v_pred=robot_out,
                                              eps_pred=None, k=k_r, k_next=k_r_next, return_x0=True)
            else:
                robot_future, robot_x0 = self.ddim_step(robot_future, v_pred=None,
                                            eps_pred=robot_out, k=k_r, k_next=k_r_next, return_x0=True)

            if self.contact_gate:
                alpha_o = self._broad_sch(k_o)
                if self.prediction_type == "v_prediction":
                    obj_x0 = self.tweedie_x0(obj_future, None, alpha_o, v_pred=obj_out)
                else:
                    obj_x0 = self.tweedie_x0(obj_future, obj_out, alpha_o)
                    
                # both are agent frame
                unnorm = self.normalizer.unnormalize
                robot_x0_px = unnorm({'robot_traj': robot_x0})['robot_traj']
                obj_x0_px = unnorm({'target_traj': obj_x0})['target_traj']
                
                # floor_static = self.obj_lvl_floor(robot_x0_px, block_kp_px[:, None, :].expand_as(obj_x0_px), K)
                # floor_moving = self.obj_lvl_floor(robot_x0_px, obj_x0_px, K)
                
                # w = self._broad_sch(k_r).sqrt().squeeze(-1)  # (B, Tp)
                # floor = ((1 - w) * floor_static + w * floor_moving).long()
                # # since tweedie est of obj at the beginning is inaccurate
                # # so blend with the static block pose
                # obj_x0_px = alpha_o.sqrt() * obj_x0_px + (1 - alpha_o.sqrt()) * block_kp_px[:, None, :]
                
                # floor = self.obj_lvl_floor(robot_x0_px, obj_x0_px, K)
                static_expanded = block_kp_px[:, None, :].expand_as(obj_x0_px)
                _, d_static = self._closest_on_outline(static_expanded, robot_x0_px)
                _, d_moving = self._closest_on_outline(obj_x0_px, robot_x0_px)
                
                d_rb = torch.minimum(d_static, d_moving)
                gap = torch.clamp(d_rb - self.agent_radius, min=0.0)  # agent surf to block outline
                
                floor = ((K - 1) * (1 - self._phi(gap, self.r_contact))).long()
            else:
                # ! no gate -> k_o falls to k_r_next and just tracks the robot
                floor = torch.zeros_like(k_o)

            # k_o_next = self.next_obj_lvl(k_o, k_r_next, floor, rows_left)

            if self.prediction_type == "v_prediction":
                obj_future = self.ddim_step(obj_future, v_pred=obj_out,
                                            eps_pred=None, k=k_o, k_next=k_o_next)
            else:
                obj_future = self.ddim_step(obj_future, v_pred=None,
                                            eps_pred=obj_out, k=k_o, k_next=k_o_next)

            # k_o = k_o_next

        if self.debug:
            print(f"[df-debug] object tokens at k_o=0: {int((k_o == 0).sum())}/{B * Tp}  "
                  f"mean k_o={float(k_o.float().mean()):.0f}")

        # ! judge on how much real signal is in the sample: alpha_bar(k_o) is that fraction
        resolved = self._broad_sch(k_o).squeeze(-1)  # (B, Tp) alpha_bar

        # ! per draw, and ALL tokens must resolve: the block is one rigid body, so 13 clean
        # tokens plus 1 noisy one is a broken traj, not a partially usable one
        valid = (resolved >= self.obj_resolve_min_alpha).all(dim=1)  # (B,)

        if not bool(valid.any()):
            # every draw is too noisy, dont return an object traj at all
            return robot_future, None, valid, None

        return robot_future, obj_future, valid, None


    # ********* training *********
    def train_diffusion(self, cfg: TrainConfig):
        os.makedirs(cfg.ckpt_dir, exist_ok=True)
        
        self.train_cfg = cfg
        global_step = 0 
        
        train_ds = PushTDataset(
            npz_path=cfg.npz_path,
            horizon=self.horizon,
            n_obs=self.n_obs_steps,
            seed=cfg.seed,
            val_ratio=cfg.val_ratio,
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

        val_dataloader = DataLoader(val_ds,
                                    batch_size=cfg.batch_size,
                                    num_workers=cfg.num_workers,
                                    shuffle=False,
                                    pin_memory=cfg.pin_memory)

        assert len(val_dataloader.dataset) > 0, "Validation set is empty"

        params = self.model.parameters()
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.95, 0.999), weight_decay=cfg.weight_decay)
        optimizer_to(optimizer, self.device)

        total_train_steps = len(train_dataloader) * cfg.num_epochs
        lr_scheduler = get_scheduler(
            cfg.scheduler_type, optimizer, num_warmup_steps=int(cfg.scheduler_warmup_ratio * total_train_steps),
            num_training_steps=total_train_steps,
        )

        # used 0.75 since that match DP pusht 
        ema = EMAModel(self.ema_model, power=0.75)

        run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        writer = None
        chkpoint_run_dir = os.path.join(cfg.ckpt_dir, run_name)
        if self.rank in (0, None):
            writer = SummaryWriter(os.path.join(cfg.log_dir, run_name))
            os.makedirs(chkpoint_run_dir, exist_ok=True)

        global_step = 0
        for epoch in range(cfg.num_epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            self.model.train()
            train_losses = []

            for batch in train_dataloader:
                batch = dict_apply(batch, lambda t: t.to(self.device, non_blocking=True))
                loss, robot_loss, obj_loss, robot_loss_per_feat = self.compute_loss(batch, global_step=global_step)

                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()

                src = self.model.module if isinstance(self.model, DDP) else self.model
                ema.step(src)

                loss_val = float(loss.detach().cpu())
                train_losses.append(loss_val)

                if writer is not None:
                    writer.add_scalar("train/batch_loss", loss_val, global_step)
                    writer.add_scalar("train/robot_loss", float(robot_loss.detach().cpu()), global_step)
                    writer.add_scalar("train/obj_loss", float(obj_loss.detach().cpu()), global_step)
                    writer.add_scalar("train/lr", optimizer.param_groups[0]['lr'], global_step)

                global_step += 1

            if writer is not None:
                epoch_loss = float(np.mean(train_losses))
                writer.add_scalar("train/epoch_loss", epoch_loss, epoch)
                print(f"[epoch {epoch:04d}] train loss {epoch_loss:.6f}", flush=True)

            if (epoch + 1) % cfg.val_every == 0:
                self._run_validation(epoch, val_dataloader, writer)

            if (epoch + 1) % cfg.ckpt_every == 0:
                self._save_checkpoint(chkpoint_run_dir, epoch, global_step, optimizer)

        self._save_checkpoint(chkpoint_run_dir, cfg.num_epochs - 1, global_step, optimizer)
        if writer is not None:
            writer.close()


    def _save_checkpoint(self, chkpoint_run_dir, epoch, global_step, optimizer):
        ckpt_path = os.path.join(chkpoint_run_dir, f"epoch_{epoch:04d}.pt")

        # sync before and after a save
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        if self.rank in (0, None):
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
            map_location = {'cuda:0': f'cuda:{self.local_rank}'}
            training_dict = torch.load(ckpt_path, map_location=map_location, weights_only=True)
            self.model.load_state_dict(training_dict["model"])
            self.ema_model.load_state_dict(training_dict["ema_model"])
            optimizer.load_state_dict(training_dict["optimizer"])
            self.normalizer.load_state_dict(training_dict["normalizer"])


    @torch.no_grad()
    def _run_validation(self, epoch, val_dataloader, writer):
        self.model.eval()
        self.ema_model.eval()

        val_losses = []
        val_ema_losses = []
        for vbatch in val_dataloader:
            vbatch = dict_apply(vbatch, lambda t: t.to(self.device, non_blocking=True))
            vloss, _, _, _ = self.compute_loss(vbatch, global_step=10**6)  # big num so not in warmup
            vloss_ema, _, _, _ = self.compute_loss(vbatch, model=self.ema_model, global_step=10**6)
            val_losses.append(float(vloss.detach().cpu()))
            val_ema_losses.append(float(vloss_ema.detach().cpu()))

        if writer is not None:
            val_loss = float(np.mean(val_losses))
            val_ema_loss = float(np.mean(val_ema_losses))
            writer.add_scalar("val/avg_loss", val_loss, epoch)
            writer.add_scalar("val/avg_loss_ema_model", val_ema_loss, epoch)
            print(f"[epoch {epoch:04d}] val loss {val_loss:.6f} | ema {val_ema_loss:.6f}", flush=True)

        self.model.train()
