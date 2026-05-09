import os
import copy
import dataclasses
import numpy as np
import torch
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from diffusers import DDPMScheduler

from baselines.CompDiffuser.dataset import Dataset, SKILL_TO_TOKEN
from baselines.CompDiffuser.model import CompDiffuserDiT
from baselines.CompDiffuser.eval_config import EvalConfig
from trajectory_planner.planner_components.normalizer import LinearNormalizer
from trajectory_planner.planner_components.ema_model import EMAModel
from trajectory_planner.planner_components.lr_scheduler import get_scheduler
from envs_training.training_offline_methods.utils.pytorch_util import dict_apply, optimizer_to


NAVIGATE_TO_TOKEN = SKILL_TO_TOKEN["NavigateTo"]
PUSH_TOKEN = SKILL_TO_TOKEN["PushBoxToGoal"]


@dataclass
class ModelConfig:
    """architecture + diffusion-noise hyperparams. used to reconstruct the model at eval time"""
    # state dim per frame: [robot_x, robot_y, sin, cos, box_x, box_y]
    transition_dim: int = 6
    # main DiT
    hidden_size: int = 512
    num_layers: int = 6
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.10
    # ovlp encoders (CLS-token summary, out_dim = ovlp_hidden_size)
    ovlp_hidden_size: int = 256
    ovlp_depth: int = 2
    ovlp_num_heads: int = 4
    # inpaint tokens
    inpaint_token_dim: int = 32
    inpaint_token_type: str = 'learn_if_inpt'
    # noise scheduler
    num_train_timesteps: int = 1000
    beta_schedule: str = "squaredcos_cap_v2"
    # chunking hyperparams
    K: int = 4
    h_o: int = 8
    t_max: Optional[int] = None  # filled by train from Dataset


@dataclass
class TrainConfig:
    zarr_path: Path = Path("data/training_episodes/combined_mark_390_418_427.zarr")
    num_epochs: int = 1000
    batch_size: int = 32
    num_workers: int = 4
    lr: float = 1.0e-4
    weight_decay: float = 1.0e-5
    scheduler_type: str = "cosine"
    scheduler_warmup_ratio: float = 0.05
    log_dir: str = "runs_compdiffuser"
    ckpt_dir: str = "checkpoints_compdiffuser"
    ckpt_every: int = 10
    val_every: int = 10
    val_ratio: float = 0.15
    seed: int = 42
    pin_memory: bool = True

    # CFG dropout -> per-side prob of dropping the ovlp signal during training
    cfg_drop_prob: float = 0.10


class CompDiffuser:
    """
    https://arxiv.org/abs/2503.05153
    
    Each training sample is one chunk tau_k of K composing one full trajectory. 
    Conditioning is done by:
        - left/right neighbor-overlap encoders (st_ovlp_model, end_ovlp_model)
        - inpaint flags / tokens for q_s, q_g at the boundary chunks (k=0, k=K-1)

    Autoregressive sampling at inference: for each diffusion timestep t,
    iterate k = 0..K-1 left-to-right, denoising tau_k conditioned on
    tau_{k-1}^(t-1) (just denoised) and tau_{k+1}^t (not yet denoised this step).
        - Same conditioning structure is used for training

    Box predictions are dropped (loss + sampling) for NavigateTo frames since
    box is stationary -> training on stationary box adds noise
        - For inference, sampling output for NavigateTo frames is overwritten with the chunk's initial box pos.
    """
    def __init__(self,
                 model_cfg: ModelConfig,
                 eval_cfg: EvalConfig,
                 *,
                 rank: Optional[int] = None,
                 local_rank: Optional[int] = None):
        # device + DDP setup
        if rank is not None and local_rank is not None:
            self.device = torch.device(f"cuda:{local_rank}")
            self.local_rank = local_rank
            self.rank = rank
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.rank = None
            self.local_rank = None

        # for autocast
        if self.device.type == 'cuda':
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif self.device.type == 'mps':
            self.amp_dtype = torch.float16
        else:  # cpu
            self.amp_dtype = torch.bfloat16

        self.model_cfg = model_cfg
        self.eval_cfg = eval_cfg

        self.K = model_cfg.K
        self.h_o = model_cfg.h_o
        self.t_max = model_cfg.t_max
        self.transition_dim = model_cfg.transition_dim
        self.robot_dim = 4  # [x, y, sin(theta), cos(theta)]
        self.box_dim = 2  # [box_x, box_y]
        assert self.robot_dim + self.box_dim == self.transition_dim

        self.num_inference_steps = eval_cfg.num_inference_steps
        self.seed = eval_cfg.seed

        # ! NOTE: compdiffuser mentions in the Appendix, they train on sample preds even though the algo shows noise preds?
        # so just going with the sample pred
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=model_cfg.num_train_timesteps,
            beta_schedule=model_cfg.beta_schedule,
            clip_sample=False,
            prediction_type="sample",
        )

        self.normalizer = LinearNormalizer()

        # ! model is constructed once t_max is known -> set as none for now
        self.model = None
        self.ema_model = None

        # only set True during the inner training loop -> compute_loss reads it
        self.training_mode = False
        self.cfg_drop_prob = 0.0

        self.g = torch.Generator(device=str(self.device))
        self.g.manual_seed(self.seed + (self.rank or 0))

    def _build_model(self, t_max: int):
        """build the CompDiffuserDiT once t_max is known"""
        mc = self.model_cfg
        model = CompDiffuserDiT(
            transition_dim=mc.transition_dim,
            t_max=t_max,
            h_o=mc.h_o,
            hidden_size=mc.hidden_size,
            num_layers=mc.num_layers,
            num_heads=mc.num_heads,
            mlp_ratio=mc.mlp_ratio,
            dropout=mc.dropout,
            ovlp_hidden_size=mc.ovlp_hidden_size,
            ovlp_depth=mc.ovlp_depth,
            ovlp_num_heads=mc.ovlp_num_heads,
            inpaint_token_dim=mc.inpaint_token_dim,
            inpaint_token_type=mc.inpaint_token_type,
        )
        model = model.to(self.device)
        ema_model = copy.deepcopy(model).to(self.device)

        if self.rank is not None and self.local_rank is not None:
            self.model = DDP(model, device_ids=[self.local_rank], output_device=self.local_rank)
        else:
            self.model = model
        self.ema_model = ema_model
        self.t_max = t_max
        self.model_cfg.t_max = t_max

    # ********* checkpointing *********
    @classmethod
    def from_checkpoint(cls, ckpt_path: str, eval_cfg: EvalConfig,
                        trained_DDP: bool = False):
        ckpt = torch.load(os.path.expanduser(ckpt_path), map_location="cpu")

        mc_dict = ckpt["model_cfg"]
        known = {f.name for f in dataclasses.fields(ModelConfig)}
        filtered = {k: v for k, v in mc_dict.items() if k in known}
        model_cfg = ModelConfig(**filtered)

        planner = cls(model_cfg=model_cfg, eval_cfg=eval_cfg)
        planner._build_model(t_max=model_cfg.t_max)

        from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
        def _strip(sd):
            consume_prefix_in_state_dict_if_present(sd, prefix="module.")
            return sd
        
        def _to_device(sd):
            return {k: v.to(planner.device) if isinstance(v, torch.Tensor) else v for k, v in sd.items()}

        m_state = _to_device(ckpt["model"])
        if trained_DDP:
            m_state = _strip(m_state)
        planner.model.load_state_dict(m_state)

        ema_state = _to_device(ckpt["ema_model"])
        if trained_DDP:
            ema_state = _strip(ema_state)
        planner.ema_model.load_state_dict(ema_state)

        if "normalizer" in ckpt:
            planner.normalizer.load_state_dict(ckpt["normalizer"])
        else:
            raise ValueError("expected normalizer in checkpoint dict")
        planner.normalizer.to(planner.device)
        return planner

    # ********* shared helpers *********
    def _split_robot_box(self, x):
        """(B, T, 6) -> (B, T, 4) robot, (B, T, 2) box"""
        return x[..., :self.robot_dim], x[..., self.robot_dim:]

    def _add_noise_at(self, x_clean, t):
        """
        add ddpm noise at level t
        
        returns (noisy, eps)
        """
        eps = torch.randn(x_clean.shape, dtype=x_clean.dtype, device=x_clean.device, generator=self.g)
        noisy = self.noise_scheduler.add_noise(x_clean, eps, t)
        return noisy, eps

    def _build_valid_mask(self, valid_len, t_max):
        """(B,) int -> (B, t_max) bool, True = real frame"""
        return torch.arange(t_max, device=valid_len.device)[None, :] < valid_len[:, None]

    def _slice_back_overlap(self, x_full, valid_len):
        """
        args:
            - x_full: (B, t_max, 6) 
        
        slice x_full -> (B, h_o, 6) of the last h_o valid frames per sample
        chunks are right-padded with zeros so gather based on valid_len
        """
        _, _, D = x_full.shape
        idx = (valid_len[:, None] - self.h_o + torch.arange(self.h_o, device=x_full.device)[None, :])  # (B, h_o) indices per sample
        idx_exp = idx[..., None].expand(-1, -1, D)  # (B, h_o, D)
        return torch.gather(x_full, 1, idx_exp)

    def _build_tj_cond(self, traj, t, t_prev, k_idx, valid_len, cfg_drop_prob=0.0):
        """
        Build the AR conditioning:
            st_ovlp = tau_hat^(t-1)[0:h_o] -> previous chunk at t-1
            end_ovlp = tau_hat^t[T-h_o:T] -> next chunk at t
        doesn't use the full traj chunk, just the overlapping part as mentioned in Appendix E1
    
        boundary handling (k=0 and k=K-1) flips inpaint flag + structurally drops the ovlp on that side
        """
        device = traj.device
        B = traj.shape[0]

        is_first = (k_idx == 0)
        is_last = (k_idx == self.K - 1)

        x_t_minus_1, _ = self._add_noise_at(traj, t_prev)
        x_t, _ = self._add_noise_at(traj, t)

        st_ovlp_traj = x_t_minus_1[:, :self.h_o]  # (B, h_o, 6)
        end_ovlp_traj = self._slice_back_overlap(x_t, valid_len)  # (B, h_o, 6)

        # CFG dropout on each side (random) + structural drop on no-neighbor side
        if cfg_drop_prob > 0:
            st_cfg_drop = torch.rand(B, device=device, generator=self.g) < cfg_drop_prob
            end_cfg_drop = torch.rand(B, device=device, generator=self.g) < cfg_drop_prob
        else:
            st_cfg_drop = torch.zeros(B, device=device, dtype=torch.bool)
            end_cfg_drop = torch.zeros(B, device=device, dtype=torch.bool)

        st_ovlp_is_drop = st_cfg_drop | is_first
        end_ovlp_is_drop = end_cfg_drop | is_last

        return {
            'st_ovlp_traj': st_ovlp_traj,
            'st_ovlp_t': t_prev.float(),
            'st_ovlp_is_drop': st_ovlp_is_drop,
            'end_ovlp_traj': end_ovlp_traj,
            'end_ovlp_t': t.float(),
            'end_ovlp_is_drop': end_ovlp_is_drop,
            'is_st_inpat': is_first,
            'is_end_inpat': is_last,
        }

    # ********* loss *********
    def compute_loss(self, batch, model=None):
        """
        denoising loss with AR-style conditioning. box loss is masked to
        PushBoxToGoal frames only.

        returns: total_loss, robot_loss, box_loss, robot_loss_per_feat (4,)
        """
        device = self.device
        if model is None:
            model = self.model

        traj = batch['traj'].float()                # (B, t_max, 6)
        valid_len = batch['valid_len'].long()       # (B,)
        k_idx = batch['k_idx'].long()               # (B,)
        skill_token = batch['skill_token'].long()   # (B, t_max)

        nbatch = self.normalizer.normalize({'traj': traj})
        traj = nbatch['traj']

        B, T_max, _ = traj.shape
        valid_mask = self._build_valid_mask(valid_len, T_max)

        # sample t in [1, T_max_diff) so t_prev = t-1 stays >= 0
        T_max_diff = self.noise_scheduler.config.num_train_timesteps
        t = torch.randint(1, T_max_diff, (B,), device=device).long()
        t_prev = t - 1

        # noise tau at level t -> denoising target
        x_t, _ = self._add_noise_at(traj, t)

        cfg_drop = self.cfg_drop_prob if self.training_mode else 0.0
        tj_cond = self._build_tj_cond(traj, t, t_prev, k_idx, valid_len, cfg_drop_prob=cfg_drop)

        with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
            x0_pred = model(x_t, t.float(), valid_mask, tj_cond)  # (B, t_max, 6)

            r_pred, b_pred = self._split_robot_box(x0_pred)
            r_target, b_target = self._split_robot_box(traj)

            robot_se = (r_pred - r_target) ** 2  # (B, t_max, 4)
            box_se = (b_pred - b_target) ** 2  # (B, t_max, 2)

            v_mask_f = valid_mask.float()  # (B, t_max)

            # box mask -> only PushBoxToGoal frames (box is stationary during navigateTo)
            box_skill_mask = (skill_token == PUSH_TOKEN).float()
            box_frame_mask = v_mask_f * box_skill_mask

            robot_mse_per_frame = robot_se.mean(dim=-1)
            box_mse_per_frame = box_se.mean(dim=-1)

            robot_loss = (robot_mse_per_frame * v_mask_f).sum() / v_mask_f.sum().clamp(min=1)
            box_loss = (box_mse_per_frame * box_frame_mask).sum() / box_frame_mask.sum().clamp(min=1)
            loss = robot_loss + box_loss

            robot_loss_per_feat = (
                robot_se * v_mask_f[..., None]
            ).sum(dim=(0, 1)) / v_mask_f.sum().clamp(min=1)  # (4,)

        return loss, robot_loss, box_loss, robot_loss_per_feat

    # ********* inference *********
    @torch.no_grad()
    def sample_future_poses(self, q_s, q_g, T_per_chunk, K=None, model=None,
                            cfg_scale: float = 0.0):
        """
        Generate K composed chunks w/ autoregressive sampling 
            - then merge into one trajectory (seen in Appendix E2 of the paper -> exponential blending)
            - force box predictions to chunk-start value during NavigateTo frames

        args:
            - q_s: (6,) full-plan start state in WORLD frame ! UNNORMALIZED
            - q_g: (6,) full-plan goal state in WORLD frame ! UNNORMALIZED
            - T_per_chunk: length per chunk (must be <= t_max)
            - K: # of chunks
            - cfg_scale: guidance weight

        returns:
            - tau_comp: (L_comp, 6) merged trajectory (world frame)
            - tau_chunks: (K, t_max, 6) raw per-chunk samples (world frame)
            - valid_lens: (K,) per-chunk valid length
        """
        device = self.device
        
        if model is None:
            model = self.ema_model
        model.eval()
        
        if K is None:
            K = self.K
        
        T = int(T_per_chunk)
        assert T <= self.t_max, f"T_per_chunk={T} > t_max={self.t_max}"
        assert T > self.h_o

        q_s_n = self._normalize_single_frame(q_s.to(device))
        q_g_n = self._normalize_single_frame(q_g.to(device))

        # init K chunks as Gaussian noise, padded to t_max
        x_chunks = torch.zeros(K, self.t_max, self.transition_dim, device=device)
        x_chunks[:, :T] = torch.randn(K, T, self.transition_dim, device=device, generator=self.g)
        valid_lens = torch.full((K,), T, device=device, dtype=torch.long)
        valid_mask = self._build_valid_mask(valid_lens, self.t_max)

        self.noise_scheduler.set_timesteps(self.num_inference_steps, device=device)

        for t_int in self.noise_scheduler.timesteps:
            t_int = int(t_int)
            t_prev = max(int(self.noise_scheduler.previous_timestep(t_int)), 0)

            # AR sampling
            for k in range(K):
                x_k = x_chunks[k:k+1]
                vm_k = valid_mask[k:k+1]

                # st_ovlp = tau_{k-1} at t_prev (already denoised this step) or zero+drop if k=0
                if k == 0:
                    st_ovlp_traj = torch.zeros(1, self.h_o, self.transition_dim, device=device)
                    is_st_inpat = torch.tensor([True], device=device)
                    st_ovlp_is_drop = torch.tensor([True], device=device)
                else:
                    st_ovlp_traj = self._slice_back_overlap(x_chunks[k-1:k], valid_lens[k-1:k])
                    is_st_inpat = torch.tensor([False], device=device)
                    st_ovlp_is_drop = torch.tensor([False], device=device)
                st_ovlp_t = torch.full((1,), float(t_prev), device=device)

                # end_ovlp = tau_{k+1} at t_int (not yet denoised) or zero+drop if k=K-1
                if k == K - 1:
                    end_ovlp_traj = torch.zeros(1, self.h_o, self.transition_dim, device=device)
                    is_end_inpat = torch.tensor([True], device=device)
                    end_ovlp_is_drop = torch.tensor([True], device=device)
                else:
                    end_ovlp_traj = x_chunks[k+1:k+2, :self.h_o]  # don't need to worry about padding since real data in chunk exists between 0, T_per_chunk
                    is_end_inpat = torch.tensor([False], device=device)
                    end_ovlp_is_drop = torch.tensor([False], device=device)
                end_ovlp_t = torch.full((1,), float(t_int), device=device)

                # inpaint q_s or q_g into the noisy chunk before forward
                if k == 0:
                    x_k = self._inpaint_at(x_k, q_s_n, t_int, slot=0, valid_lens=valid_lens[k:k+1])
                if k == K - 1:
                    x_k = self._inpaint_at(x_k, q_g_n, t_int, slot=-1, valid_lens=valid_lens[k:k+1])

                tj_cond = {
                    'st_ovlp_traj': st_ovlp_traj,
                    'st_ovlp_t': st_ovlp_t,
                    'st_ovlp_is_drop': st_ovlp_is_drop,
                    'end_ovlp_traj': end_ovlp_traj,
                    'end_ovlp_t': end_ovlp_t,
                    'end_ovlp_is_drop': end_ovlp_is_drop,
                    'is_st_inpat': is_st_inpat,
                    'is_end_inpat': is_end_inpat,
                }
                t_batch = torch.tensor([float(t_int)], device=device)
                eps_pred = self._cfg_forward(model, x_k, t_batch, vm_k, tj_cond, cfg_scale)

                step_out = self.noise_scheduler.step(eps_pred, t_int, x_k, generator=self.g)
                x_chunks[k] = step_out.prev_sample.squeeze(0)

        x_unnorm = self.normalizer.unnormalize({'traj': x_chunks})['traj']

        # mask box predictions during NavigateTo
        x_unnorm = self._mask_box_during_navigate_to(x_unnorm, valid_lens)

        # merge with exponential blending
        tau_comp = self._merge_chunks(x_unnorm, valid_lens)
        return tau_comp, x_unnorm, valid_lens

    def _normalize_single_frame(self, x):
        """(D,) -> normalized via 'traj' normalizer (treats as 1-frame traj)"""
        x_3d = x[None, None, :]
        return self.normalizer.normalize({'traj': x_3d})['traj'].squeeze(1).squeeze(0)

    def _inpaint_at(self, x, value, t_int, slot, valid_lens):
        """
        replace x at position slot (0 = first, -1 = last valid) with value + noise_at_t
            - handles padded chunks using valid_lens
        """
        device = x.device
        B = x.shape[0]
        
        eps = torch.randn(B, self.transition_dim, device=device, generator=self.g, dtype=x.dtype)
        t_batch = torch.full((B,), int(t_int), device=device, dtype=torch.long)
        v_noised = self.noise_scheduler.add_noise(
            value[None, :].expand(B, -1).unsqueeze(1),  # (B, 1, 6)
            eps.unsqueeze(1),
            t_batch,
        ).squeeze(1)  # (B, 6)

        x_out = x.clone()
        if slot == 0:
            x_out[:, 0, :] = v_noised
        elif slot == -1:
            for b in range(B):
                vl = int(valid_lens[b].item())
                x_out[b, vl - 1, :] = v_noised[b]
        else:
            raise ValueError(f"slot must be 0 or -1, got {slot}")
        return x_out

    def _cfg_forward(self, model, x, t, valid_mask, tj_cond, cfg_scale):
        """CFG forward. cfg_scale=0 -> just conditional"""
        pred_cond = model(x, t, valid_mask, tj_cond)
        if cfg_scale <= 0:
            return pred_cond
        
        tj_uncond = dict(tj_cond)
        tj_uncond['st_ovlp_is_drop'] = torch.ones_like(tj_cond['st_ovlp_is_drop'])
        tj_uncond['end_ovlp_is_drop'] = torch.ones_like(tj_cond['end_ovlp_is_drop'])
        pred_uncond = model(x, t, valid_mask, tj_uncond)
        return (1.0 + cfg_scale) * pred_cond - cfg_scale * pred_uncond

    def _mask_box_during_navigate_to(self, x, valid_lens, contact_thresh=0.1):
        """
        force box_xy to chunk-start value during NavigateTo
            - once contact is reached, keep model preds
        
        ! operates on UNNORMALIZED x (world frame, meters)
        """
        K, _, _ = x.shape
        out = x.clone()
        
        for k in range(K):
            vl = int(valid_lens[k].item())
            init_box = out[k, 0, 4:6].clone()
            for i in range(vl):
                d = torch.norm(out[k, i, :2] - init_box)
                if d > contact_thresh:
                    out[k, i, 4:6] = init_box
                else:
                    break  # contact reached -> trust the model from here on
        return out

    def _merge_chunks(self, x_chunks, valid_lens):
        """
        merge K chunks into one trajectory w/ exponential blending 
            - applied over the overlapping regions only
        
        chunks aligned with stride T - h_o so end of chunk_k overlaps front of chunk_{k+1}
        """
        K = x_chunks.shape[0]
        T = int(valid_lens[0].item())
        assert (valid_lens == T).all(), "merge expects uniform chunk length"
        
        stride = T - self.h_o
        L_comp = K * stride + self.h_o  # + self.h_o cuz the last chunk doesn't share any frames 

        # exponential blend weights
        beta = 2.0
        i = torch.arange(self.h_o, device=x_chunks.device, dtype=x_chunks.dtype)
        if self.h_o > 1:
            w = (torch.exp(-beta * i / (self.h_o - 1)) - torch.exp(torch.tensor(-beta))) \
                / (1.0 - torch.exp(torch.tensor(-beta)))
        else:
            w = torch.ones(1, device=x_chunks.device, dtype=x_chunks.dtype)
        w = w[:, None]  # (h_o, 1) -> w[0] = 1 (chunk_k dominates), w[-1] -> 0 (chunk_{k+1} dominates)

        out = torch.zeros(L_comp, self.transition_dim, device=x_chunks.device, dtype=x_chunks.dtype)
        out[:T] = x_chunks[0, :T]
        for k in range(1, K):
            base = k * stride
            ovlp_prev = out[base:base + self.h_o]
            ovlp_curr = x_chunks[k, :self.h_o]
            out[base : base + self.h_o] = w * ovlp_prev + (1.0 - w) * ovlp_curr
            out[base + self.h_o : base + T] = x_chunks[k, self.h_o:T]
        return out

    # ********* training *********
    def train_compdiffuser(self, cfg: TrainConfig):
        os.makedirs(cfg.ckpt_dir, exist_ok=True)
        self.cfg_drop_prob = cfg.cfg_drop_prob

        train_ds = Dataset(
            zarr_path=str(cfg.zarr_path),
            K=self.model_cfg.K,
            h_o=self.model_cfg.h_o,
            t_max=self.model_cfg.t_max,
            seed=cfg.seed,
            val_ratio=cfg.val_ratio,
        )
        val_ds = train_ds.get_validation_dataset()

        if self.model is None:
            self._build_model(t_max=train_ds.t_max)

        self.normalizer = train_ds.get_normalizer()
        self.normalizer.to(self.device)

        if self.rank is not None and self.local_rank is not None:
            train_sampler = torch.utils.data.distributed.DistributedSampler(
                train_ds, num_replicas=dist.get_world_size(), rank=self.rank, drop_last=True)
            train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                                      sampler=train_sampler, num_workers=cfg.num_workers,
                                      shuffle=False, pin_memory=cfg.pin_memory)
        else:
            train_sampler = None
            train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                                      num_workers=cfg.num_workers,
                                      shuffle=True, pin_memory=cfg.pin_memory)

        val_loader = DataLoader(val_ds, batch_size=cfg.batch_size,
                                num_workers=cfg.num_workers, shuffle=False,
                                pin_memory=cfg.pin_memory)
        assert len(val_loader.dataset) > 0, "validation set is empty"

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr,
                                      betas=(0.95, 0.999), weight_decay=cfg.weight_decay)
        optimizer_to(optimizer, self.device)

        total_train_steps = len(train_loader) * cfg.num_epochs
        lr_scheduler = get_scheduler(
            cfg.scheduler_type, optimizer,
            num_warmup_steps=int(cfg.scheduler_warmup_ratio * total_train_steps),
            num_training_steps=total_train_steps,
        )

        ema = EMAModel(self.ema_model, power=2/3)

        run_name = datetime.now().strftime("%Y%m%d-%H%M") + f"_K{self.K}_ho{self.h_o}"
        if dist.is_available() and dist.is_initialized():
            name_list = [run_name] if self.rank == 0 else [None]
            dist.broadcast_object_list(name_list, src=0)
            run_name = name_list[0]
        writer = SummaryWriter(log_dir=os.path.join(cfg.log_dir, run_name))
        ckpt_run_dir = os.path.join(cfg.ckpt_dir, run_name)
        os.makedirs(ckpt_run_dir, exist_ok=True)
        print(f"using device: {self.device}")

        global_step = 0
        for epoch in range(cfg.num_epochs):
            self.model.train()
            self.training_mode = True

            losses, robot_losses, box_losses, robot_pf = [], [], [], []
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            for batch in train_loader:
                batch = dict_apply(batch, lambda x: x.to(self.device, non_blocking=True))
                loss, r_loss, b_loss, r_pf = self.compute_loss(batch)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()

                src = self.model.module if isinstance(self.model, DDP) else self.model
                if self.rank in (0, None):
                    ema.step(src)

                losses.append(float(loss.detach().cpu()))
                robot_losses.append(float(r_loss.detach().cpu()))
                box_losses.append(float(b_loss.detach().cpu()))
                robot_pf.append(r_pf.detach().cpu().numpy())

                writer.add_scalar("train/batch_loss", losses[-1], global_step)
                writer.add_scalar("train/robot_loss", robot_losses[-1], global_step)
                writer.add_scalar("train/box_loss", box_losses[-1], global_step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]['lr'], global_step)
                global_step += 1

            writer.add_scalar("train/epoch_loss", float(np.mean(losses)), epoch)
            if (self.rank in (0, None)) and (epoch % 10 == 0):
                pf = np.mean(np.stack(robot_pf, axis=0), axis=0)
                print(f"Epoch {epoch} train loss={np.mean(losses):.4f} "
                      f"(robot={np.mean(robot_losses):.4f}, box={np.mean(box_losses):.4f}) | "
                      f"robot per-feat: x={pf[0]:.4f} y={pf[1]:.4f} sin={pf[2]:.4f} cos={pf[3]:.4f}")

            self.model.eval()
            self.ema_model.eval()
            self.training_mode = False
            if (epoch % cfg.val_every) == 0:
                self._run_validation(epoch, val_loader, writer)
            if (epoch % cfg.ckpt_every) == 0:
                self._save_checkpoint(ckpt_run_dir, epoch, global_step, optimizer)

        writer.close()

    def _save_checkpoint(self, ckpt_run_dir, epoch, global_step, optimizer):
        ckpt_path = os.path.join(ckpt_run_dir, f"epoch_{epoch:04d}.pt")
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
            map_location = {f'cuda:0': f'cuda:{self.local_rank}'}
            d = torch.load(ckpt_path, map_location=map_location, weights_only=True)
            self.model.load_state_dict(d["model"])
            self.ema_model.load_state_dict(d["ema_model"])
            optimizer.load_state_dict(d["optimizer"])
            self.normalizer.load_state_dict(d["normalizer"])

    def _run_validation(self, epoch, val_loader, writer):
        # ! NOTE: with x0-prediction, the val loss IS the recon MSE (in normalized
        # traj space), so we don't need a separate recon-MSE pass at fixed t values
        device = self.device
        with torch.no_grad():
            losses, losses_ema, robot_losses, box_losses = [], [], [], []

            for vb in val_loader:
                vb = dict_apply(vb, lambda x: x.to(device, non_blocking=True))
                vl, vr, vb_l, _ = self.compute_loss(vb, model=self.model)
                vl_ema, _, _, _ = self.compute_loss(vb, model=self.ema_model)
                losses.append(float(vl.detach().cpu()))
                losses_ema.append(float(vl_ema.detach().cpu()))
                robot_losses.append(float(vr.detach().cpu()))
                box_losses.append(float(vb_l.detach().cpu()))

            if self.rank in (0, None) and losses:
                writer.add_scalar("val/loss", float(np.mean(losses)), epoch)
                writer.add_scalar("val/loss_ema", float(np.mean(losses_ema)), epoch)
                writer.add_scalar("val/robot_loss", float(np.mean(robot_losses)), epoch)
                writer.add_scalar("val/box_loss", float(np.mean(box_losses)), epoch)
                print(f"Epoch {epoch} val loss={np.mean(losses):.4f} "
                      f"(EMA={np.mean(losses_ema):.4f}, robot={np.mean(robot_losses):.4f}, "
                      f"box={np.mean(box_losses):.4f})")
