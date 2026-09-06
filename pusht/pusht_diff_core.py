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
from pusht.pusht_traj_decoder import CausalTrajDecoder as PushTTrajDecoder
from trajectory_planner.planner_components.normalizer import LinearNormalizer
from trajectory_planner.planner_components.ema_model import EMAModel
from trajectory_planner.planner_components.lr_scheduler import get_scheduler
from envs_training.training_offline_methods.utils.pytorch_util import dict_apply, optimizer_to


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
    
    # ! NEW: phase B robot conditioning gate -> blends robot tokens toward null_robot by alpha_bar(t)
    gate_robot_cond: bool = True  # NOTE: only used in interleave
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
    
    # phase B conditioning schedule 
    # NOTE: annealing off's if p_hat_final = 0
    phase_b_cond_warmup_steps: int = 3000
    phase_b_cond_anneal_steps: int = 8000  # linear ramp of p_hat after warmup 
    phase_b_cond_p_hat_final: float = 0.0  # steady state prob of using x0_hat over proxy 


class PushTDiffusionBase:
    """
    Super class for the pusht diffusion planners

    Everything the model consumes is prepared by the dataset (robot frame, unnormalized)
        - robot_traj: (T, 2) agent xy
        - target_traj: (T, 16) block keypoints -> the DIFFUSION TARGET
        - block_kp: (16,) block keypoints at obs_step -> conditioning, per keypoint
        - kp_disp: (16,) goal_kp - block_kp -> conditioning, per keypoint
        - dist: (1,) centroid distance

    Subclasses implement sample_future_poses and _phase_b_robot_window_for_loss
    """
    JOINT = False  # joint planner flips this -> one joint pass instead of phase A/B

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

        # guidance knobs -> only read when sample_future_poses runs with apply_guidance
        self.eval_cfg = eval_cfg if eval_cfg is not None else PushTEvalConfig()
        self.guidance_scale = self.eval_cfg.guidance_scale
        self.guidance_start_frac = self.eval_cfg.guidance_start_frac
        self.debug = self.eval_cfg.debug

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
            gate_robot_cond=model_cfg.gate_robot_cond,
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

        # ! cond_fusion went 2*D -> 3*D when dist_rb joined the adaLN cond, so anything
        # trained before that will not load. Say why instead of dumping a shape mismatch
        # ! the normalizer state_dict flattens to 'params_dict.dist_rb.scale' etc, so a bare
        # membership test matches nothing and rejects VALID checkpoints too -> substring
        if not any("dist_rb" in k for k in diff_ckpt.get("normalizer", {})):
            raise ValueError(
                f"{diff_model_path} predates dist_rb conditioning -> its normalizer has no "
                "'dist_rb' key and cond_fusion is 2*D not 3*D. Retrain, or check out the "
                "commit before dist_rb was added to interleave/joint.")

        _load(diff_ckpt["model"], policy.model)
        _load(diff_ckpt["ema_model"], policy.ema_model)

        if "normalizer" not in diff_ckpt:
            raise ValueError("Expected normalizer to be apart of dict")
        policy.normalizer.load_state_dict(diff_ckpt["normalizer"])
        policy.normalizer.to(policy.device)

        return policy

    # ********* subclass hooks *********
    def sample_future_poses(self, *args, **kwargs):
        """Subclass implements the inference-time denoising policy."""
        raise NotImplementedError

    def _phase_b_robot_window_for_loss(self,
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
    def robot_gate(self, timesteps: torch.Tensor):
        """
        alpha_bar(t) -> fraction of true signal the phase B robot proxy actually contains

        ! must be used during inference time too
        """
        if not self.model_cfg.gate_robot_cond:
            return None
        return self.noise_scheduler.alphas_cumprod.to(self.device)[timesteps]


    def tweedie_x0(self, x_t, eps, alpha_bar, v_pred=None):
        """
        Clean estimate of x_0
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
            # ! NEW: agent -> block centroid, the second adaLN scalar
            'dist_rb': batch['dist_rb'].float(),
        })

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

        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (B,), device=device).long()

        robot_hist = robot_traj[:, :To]  # (B, To, 2)
        robot_future_clean = robot_traj[:, To:]  # (B, Ta, 2)
        obj_hist = target_traj[:, :To]  # (B, To, 16)
        obj_future_clean = target_traj[:, To:]  # (B, Ta, 16)

        # add noise independently to robot and object futures
        robot_eps = torch.randn(robot_future_clean.shape, device=device, dtype=robot_future_clean.dtype, generator=self.g)
        robot_noised = self.noise_scheduler.add_noise(robot_future_clean, robot_eps, timesteps)

        obj_eps = torch.randn(obj_future_clean.shape, device=device, dtype=obj_future_clean.dtype, generator=self.g)
        obj_noised = self.noise_scheduler.add_noise(obj_future_clean, obj_eps, timesteps)

        robot_window = torch.cat([robot_hist, robot_noised], dim=1)  # (B, T, 2)
        obj_window = torch.cat([obj_hist, obj_noised], dim=1)  # (B, T, 16)
        
        if self.JOINT:
            with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                robot_pred, obj_pred = model(
                    robot_window=robot_window,
                    t_block_window=obj_window,
                    diffusion_t=timesteps,
                    kp_disp_vec=kp_disp,
                    block_kp_rf=block_kp,
                    dist_bg=dist,
                    dist_rb=dist_rb,
                    robot_window_for_phase_b=None,
                    robot_gate=self.robot_gate(timesteps),
                    joint=self.JOINT
                )
        else:
            alpha_bar = self.noise_scheduler.alphas_cumprod.to(self.device)[timesteps].reshape(B, 1, 1)

            # ! DDP has wrapper
            core = model.module if isinstance(model, DDP) else model
            with torch.no_grad():
                with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                    robot_out = core.forward_phase(
                        robot_window, timesteps, kp_disp, block_kp, dist, dist_rb, phase="A",
                    )[:, To:].float()
                if self.prediction_type == "v_prediction":
                    robot_x0_hat = self.tweedie_x0(robot_noised, None, alpha_bar, v_pred=robot_out)
                else:
                    robot_x0_hat = self.tweedie_x0(robot_noised, robot_out, alpha_bar)

            robot_cond_window = self._phase_b_robot_window_for_loss(
                robot_hist=robot_hist,
                robot_future_clean=robot_future_clean,
                robot_eps=robot_eps,
                timesteps=timesteps,
                robot_x0_hat=robot_x0_hat,
                global_step=global_step
            )

            # one forward through the wrapper -> both phases, gradients synced
            with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
                robot_pred, obj_pred = model(
                    robot_window=robot_window,
                    t_block_window=obj_window,
                    diffusion_t=timesteps,
                    kp_disp_vec=kp_disp,
                    block_kp_rf=block_kp,
                    dist_bg=dist,
                    dist_rb=dist_rb,
                    robot_window_for_phase_b=robot_cond_window,
                    robot_gate=self.robot_gate(timesteps),
                    joint=False,
                )

        with torch.autocast(device_type=device.type, dtype=self.amp_dtype):
            if self.prediction_type == "v_prediction":
                robot_target = self.noise_scheduler.get_velocity(robot_future_clean, robot_eps, timesteps)
                obj_target = self.noise_scheduler.get_velocity(obj_future_clean, obj_eps, timesteps)
                
                robot_se_per_feat = (robot_pred[:, To:] - robot_target) ** 2
                obj_se_per_feat = (obj_pred[:, To:] - obj_target) ** 2

                robot_loss = robot_se_per_feat.mean()
                obj_loss = obj_se_per_feat.mean()
                loss = robot_loss + obj_loss

                robot_loss_per_feat = robot_se_per_feat.mean(dim=(0, 1))
            else:
                # per-feature SE for robot (B, Ta, 2) -> kept un-reduced so can log per feature
                robot_se_per_feat = (robot_pred[:, To:] - robot_eps) ** 2
                obj_se_per_feat = (obj_pred[:, To:] - obj_eps) ** 2

                robot_loss = robot_se_per_feat.mean()
                obj_loss = obj_se_per_feat.mean()
                loss = robot_loss + obj_loss

                robot_loss_per_feat = robot_se_per_feat.mean(dim=(0, 1))

        return loss, robot_loss, obj_loss, robot_loss_per_feat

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
