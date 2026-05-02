if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

from datetime import datetime
import os
import hydra
import torch
# from omegaconf import OmegaConf
import pathlib
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
import torch.distributed as dist
import torch.nn.functional as F
import copy
import random
import wandb
import tqdm
import numpy as np
import shutil
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.dataset.workspace_dataset import WorkspaceDataset
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.model.common.lr_scheduler import get_scheduler


# ********* training *********
def train(self, 
            dataset : WorkspaceDataset, 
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
                                    pin_memory=True)
        
    normalizer = dataset.get_normalizer()
        
    # config the validation set 
    val_dataset = dataset.get_validation_dataset()
    val_dataloader = DataLoader(val_dataset, 
                                batch_size=batch_size,
                                num_workers=num_workers,
                                shuffle=False,
                                pin_memory=True)
    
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
        train_sampler.set_epoch(epoch)
        
        for batch_idx, batch in enumerate(train_dataloader):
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
                        obs_dict = vbatch['obs']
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
                obs_dict = train_sampling_batch['obs']
                # obs_dict = dict_apply(obs_dict, lambda x: x.to(self.device, non_blocking=True))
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



# @hydra.main(
#     version_base=None,
#     config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")), 
#     config_name=pathlib.Path(__file__).stem)
# def main(cfg):
#     workspace = TrainDiffusionUnetImageWorkspace(cfg)
#     workspace.run()

# if __name__ == "__main__":
    # train()