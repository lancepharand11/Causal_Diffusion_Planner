import torch
import torch.nn as nn
import einops
from typing import Union

from trajectory_planner.planner_components.diffusion_components import *


class ConditionalUnet2D(nn.Module):
    """   
    Modified for 2D  
    From: https://github.com/real-stanford/diffusion_policy/blob/5ba07ac6661db573af695b419a7947ecb704690f/diffusion_policy/model/diffusion/conditional_unet1d.py
    """
    
    def __init__(self, 
                 in_channels : int,
                 out_channels : int, 
                 global_cond_dim=None, 
                 diffusion_step_embed_dim=256,
                 down_dims=[256, 512, 1024], 
                 kernel_size=3, 
                 n_groups=8, 
                 cond_predict_scale=False, 
                 device='cuda'):
        super().__init__()
        start_dim = down_dims[0]
        dsed = diffusion_step_embed_dim

        self.global_cond_dim = global_cond_dim

        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed)
        )

        # conditioning width configured at build time
        # zero-pad anything missing at run time 
        cond_dim = dsed + global_cond_dim if global_cond_dim is not None else dsed

        # project input channels -> UNet start dim
        self.input_proj = Conv2DBlock(in_channels, start_dim, kernel_size=kernel_size)

        # encoder
        all_dims = [start_dim] + list(down_dims)
        in_out = list(zip(all_dims[:-1], all_dims[1:]))

        self.down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = (ind == len(in_out) - 1)
            
            self.down_modules.append(nn.ModuleList([
                ConditionalResidualBlock2D(
                    dim_in, dim_out, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale
                ),
                ConditionalResidualBlock2D(
                    dim_out, dim_out, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale
                ),
                Downsample2D(dim_out) if not is_last else nn.Identity()
            ]))

        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock2D(mid_dim, mid_dim, cond_dim=cond_dim,
                kernel_size=kernel_size, n_groups=n_groups, cond_predict_scale=cond_predict_scale),
            ConditionalResidualBlock2D(mid_dim, mid_dim, cond_dim=cond_dim,
                kernel_size=kernel_size, n_groups=n_groups, cond_predict_scale=cond_predict_scale)
        ])

        # decoder
        pairs = list(reversed(in_out))
        self.up_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(pairs):
            is_last = (ind == len(pairs) - 1)
            
            self.up_modules.append(nn.ModuleList([
                ConditionalResidualBlock2D(
                    dim_out * 2, dim_in, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale
                ),
                ConditionalResidualBlock2D(
                    dim_in, dim_in, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    cond_predict_scale=cond_predict_scale
                ),
                Upsample2D(dim_in) if not is_last else nn.Identity()
            ]))

        self.final_conv = nn.Sequential(
            Conv2DBlock(start_dim, start_dim, kernel_size=kernel_size),
            nn.Conv2d(start_dim, out_channels, kernel_size=1),  # linear reduction to out_channels
        )
        self.device = device
        
    
    def forward(self, sample : torch.Tensor, timestep: Union[torch.Tensor, float, int],
                global_cond=None, **kwargs):
        """
        sample: (B, C_in, H, W)
        timestep: (B,) or int
        global_cond: (B, global_cond_dim) or None
        returns: (B, out_channels, H, W)
        """
        # time embedding
        timesteps = torch.as_tensor(timestep, dtype=torch.long, device=sample.device)
        if timesteps.numel() == 1:
            timesteps = timesteps.expand(sample.shape[0])

        t_feat = self.diffusion_step_encoder(timesteps)

        # ensure cond width matches what blocks expect
        if (self.global_cond_dim is not None) and (global_cond is None):
            # zero-pad when policy doesn’t provide global_cond
            global_cond = torch.zeros(sample.size(0), self.global_cond_dim,
                                      device=sample.device, dtype=t_feat.dtype)
        
        cond = torch.cat([t_feat, global_cond], dim=-1) if global_cond is not None else t_feat

        # forward pass through UNet
        x = self.input_proj(sample)
        skips = []
        for (resnet, resnet2, downsample) in self.down_modules:
            x = resnet(x, cond)
            x = resnet2(x, cond)
            skips.append(x)
            x = downsample(x)

        for block in self.mid_modules:
            x = block(x, cond)

        for (resnet, resnet2, upsample) in self.up_modules:
            x = torch.cat([x, skips.pop()], dim=1)
            x = resnet(x, cond)
            x = resnet2(x, cond)
            x = upsample(x)

        return self.final_conv(x)
