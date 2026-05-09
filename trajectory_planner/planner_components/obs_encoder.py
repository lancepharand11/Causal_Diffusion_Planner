import torch
import torch.nn as nn
import torch.nn.functional as F
# from torchvision.models import resnet18
from einops import rearrange
import numpy as np


class ResBlock(nn.Module):
    """
    Residual conv block
        - Final norm gamma is zero-init so the block starts as identity -> should be more stable i think 
        - GroupNorm should be better here for the 3 channel segmented movable_map -> avoids using batch norm on a bunch of sparse images 
            - i.e sparse signal should be more preserved 
    """
    def __init__(self, in_ch, out_ch, stride=1, groups=8):
        super().__init__()
        g = min(groups, out_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g, out_ch)
        nn.init.zeros_(self.norm2.weight)  # identity-at-init

        self.act = nn.GELU()

        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.GroupNorm(g, out_ch),
            )

    def forward(self, x):
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = self.act(out + self.shortcut(x))
        return out


class MixerBlock(nn.Module):
    """
    from: https://github.com/ZhengYinan-AIR/Diffusion-Planner/blob/main/diffusion_planner/model/module/mixer.py
    """
    def __init__(self, tokens_mlp_dim, channels_mlp_dim, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels_mlp_dim)
        self.channels_mlp = nn.Sequential(
            nn.Linear(channels_mlp_dim, channels_mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels_mlp_dim, channels_mlp_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(channels_mlp_dim)
        self.tokens_mlp = nn.Sequential(
            nn.Linear(tokens_mlp_dim, tokens_mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(tokens_mlp_dim, tokens_mlp_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # ! Come back and check shapes here
        y = self.norm1(x)
        y = y.permute(0, 2, 1)
        y = self.tokens_mlp(y)
        y = y.permute(0, 2, 1)
        x = x + y
        y = self.norm2(x)
        return x + self.channels_mlp(y)
    
    
class BoxPoseMixerEncoder(nn.Module):
    """
    Per box MLP projection + MLP-mixer for cross box reasoning 
    """
    def __init__(self, box_pose_dim, D, N_boxes, mixer_depth=2, dropout=0.1):
        super().__init__()
        self.per_box_proj = nn.Sequential(
            nn.Linear(box_pose_dim, D), 
            nn.GELU(), 
            nn.Dropout(dropout), 
            nn.Linear(D, D),
            nn.Dropout(dropout)
        )
        self.mixer_blocks = nn.ModuleList([
            MixerBlock(tokens_mlp_dim=N_boxes, channels_mlp_dim=D, dropout=dropout) for _ in range(mixer_depth)
        ])
        self.norm = nn.LayerNorm(D)
    
    def forward(self, box_poses, box_mask):
        """
        args:
            - box_poses: (B, N_boxes, n_obs_steps * box_pose_dim)
            - box_mask: (B, N_boxes) -> True for valid, False for an nan that was added for padding 
        # ! IMP: be sure to replace nans with 0s before passing the box poses in
        """

        x = self.per_box_proj(box_poses)
        x = x * box_mask.unsqueeze(-1)  # apply mask before and after each block 

        for block in self.mixer_blocks:
            x = block(x)
            x = x * box_mask.unsqueeze(-1)
        
        return self.norm(x)


class StaticMapEncoder(nn.Module):
    """
    encoder for the static occupancy map (occupancy + EDT, robot-centric).

    Output: (B, n_tokens, D) for cross-attention.

    "Patch size" is set by downsample in this verison

    Default downsample=2 matches the 2 cm goal tolerance so the cross-attn can
    distinguish "next to a placed box" from "off by half a box width"
    """
    def __init__(self, in_channels=2, D=256, map_size=128, downsample=2):
        super().__init__()
        assert map_size % downsample == 0, (
            f"map_size ({map_size}) must be divisible by downsample ({downsample})"
        )
        if downsample == 8:
            strides = [2, 2, 2]
        elif downsample == 4:
            strides = [2, 2, 1]
        elif downsample == 2:
            strides = [2, 1, 1]
        else:
            raise ValueError(f"unsupported downsample={downsample}, expected 2, 4, or 8")

        self.downsample = downsample
        self.net = nn.Sequential(
            ResBlock(in_channels, 32, stride=strides[0]),
            ResBlock(32, 64, stride=strides[1]),
            ResBlock(64, D, stride=strides[2]),
        )
        n_per_side = map_size // downsample
        self.n_per_side = n_per_side
        n_tokens = n_per_side ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, D))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        """
        args:
            - x: (B, C, H, W)
        returns:
            - (B, n_tokens, D)
        """
        x = self.net(x)
        x = rearrange(x, "B D H W -> B (H W) D")
        return x + self.pos_embed


class SegmentedMapEncoder(nn.Module):
    """
    encoder for the 3-channel segmented movable map [robot, target_box, goal_slot] (binary, robot-centric)

    Output: (B, n_tokens, D) for cross-attention
      - Strided convs only -> no max-pool which would erase the ~10 px goal blob.
      - Spatial precision is preserved when compared to the patch encoder (16x16 tokens still produced)
    """
    def __init__(self, in_channels=3, D=256, map_size=128):
        super().__init__()
        assert map_size % 8 == 0, "map_size must be divisible by 8"

        self.net = nn.Sequential(
            ResBlock(in_channels, 32, stride=2),  # feat map: 128 -> 64
            ResBlock(32, 64, stride=2),  # 64 -> 32
            ResBlock(64, D, stride=2),  # 32 -> 16, project to D channels
        )
        n_tokens = (map_size // 8) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, D))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        """
        args:
            - x: (B, C, H, W)
        returns:
            - (B, n_tokens, D)
        """
        x = self.net(x)
        x = rearrange(x, "B D H W -> B (H W) D")
        return x + self.pos_embed


class PatchObsEncoder(nn.Module):
    def __init__(self, in_channels, D, map_size=128, patch_size=8):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, D, kernel_size=patch_size, stride=patch_size)
        n_patches = (map_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, D))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        """
        args:
            - x: (B, C, H, W)
        """
        patches = self.patch_embed(x)
        patches = rearrange(patches, "B D H W -> B (H W) D")
        return patches + self.pos_embed

class SpatialSoftmax(nn.Module):
    """
    Spatial Softmax Layer.
    Based on Deep Spatial Autoencoders for Visuomotor Learning by Finn et al.
    https://rll.berkeley.edu/dsae/dsae.pdf
    """

    def __init__(
        self,
        input_shape,
        num_kp=None,
        temperature=1.0,
        learnable_temperature=False,
        output_variance=False,
        noise_std=0.0,
    ):
        """
        Args:
            input_shape (list): shape of the input feature (C, H, W)
            num_kp (int): number of keypoints (None for not use spatialsoftmax)
            temperature (float): temperature term for the softmax.
            learnable_temperature (bool): whether to learn the temperature
            output_variance (bool): treat attention as a distribution,
            and compute second-order statistics to return
            noise_std (float): add random spatial noise to the predicted keypoints
        """
        super(SpatialSoftmax, self).__init__()
        assert len(input_shape) == 3
        self._in_c, self._in_h, self._in_w = input_shape  # (C, H, W)

        if num_kp is not None:
            self.nets = nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._num_kp = num_kp
        else:
            self.nets = None
            self._num_kp = self._in_c
        self.learnable_temperature = learnable_temperature
        self.output_variance = output_variance
        self.noise_std = noise_std

        if self.learnable_temperature:
            # temperature will be learned
            temperature = nn.Parameter(torch.ones(1) * temperature, requires_grad=True)
            self.register_parameter("temperature", temperature)
        else:
            # temperature held constant after initialization
            temperature = nn.Parameter(torch.ones(1) * temperature, requires_grad=False)
            self.register_buffer("temperature", temperature)

        pos_x, pos_y = np.meshgrid(
            np.linspace(-1.0, 1.0, self._in_w), np.linspace(-1.0, 1.0, self._in_h)
        )
        pos_x = torch.from_numpy(pos_x.reshape(1, self._in_h * self._in_w)).float()
        pos_y = torch.from_numpy(pos_y.reshape(1, self._in_h * self._in_w)).float()
        self.register_buffer("pos_x", pos_x)
        self.register_buffer("pos_y", pos_y)

    def output_shape(self, input_shape):
        """
        Function to compute output shape from inputs to this module.
        Args:
            input_shape (iterable of int): shape of input. Does not include batch.
                Some modules may not need this argument, if their output does not depend
                on the size of the input, or if they assume fixed size input.
        Returns:
            out_shape ([int]): list of integers corresponding to output shape
        """
        assert len(input_shape) == 3
        assert input_shape[0] == self._in_c
        return [self._num_kp, 2]

    def forward(self, feature):
        """
        Forward pass through spatial softmax layer. For each keypoint, a 2D spatial
        probability distribution is created using a softmax, where the support is the
        pixel locations. This distribution is used to compute the expected value of
        the pixel location, which becomes a keypoint of dimension 2. K such keypoints
        are created.
        Returns:
            out (torch.Tensor or tuple): mean keypoints of shape [B, K, 2], and possibly
                keypoint variance of shape [B, K, 2, 2] corresponding to the covariance
                under the 2D spatial softmax distribution
        """
        assert feature.shape[1] == self._in_c
        assert feature.shape[2] == self._in_h
        assert feature.shape[3] == self._in_w
        if self.nets is not None:
            feature = self.nets(feature)

        # [B, K, H, W] -> [B * K, H * W] where K is number of keypoints
        feature = feature.reshape(-1, self._in_h * self._in_w)
        # 2d softmax normalization
        attention = torch.nn.functional.softmax(feature / self.temperature, dim=-1)
        # [1, H * W] x [B * K, H * W] -> [B * K, 1]
        # for spatial coordinate mean in x and y dimensions
        expected_x = torch.sum(self.pos_x * attention, dim=1, keepdim=True)
        expected_y = torch.sum(self.pos_y * attention, dim=1, keepdim=True)
        # stack to [B * K, 2]
        expected_xy = torch.cat([expected_x, expected_y], 1)
        # reshape to [B, K, 2]
        feature_keypoints = expected_xy.view(-1, self._num_kp, 2)

        if self.training:
            noise = torch.randn_like(feature_keypoints) * self.noise_std
            feature_keypoints += noise

        if self.output_variance:
            # treat attention as a distribution
            # and compute second-order statistics to return
            expected_xx = torch.sum(
                self.pos_x * self.pos_x * attention, dim=1, keepdim=True
            )
            expected_yy = torch.sum(
                self.pos_y * self.pos_y * attention, dim=1, keepdim=True
            )
            expected_xy = torch.sum(
                self.pos_x * self.pos_y * attention, dim=1, keepdim=True
            )
            var_x = expected_xx - expected_x * expected_x
            var_y = expected_yy - expected_y * expected_y
            var_xy = expected_xy - expected_x * expected_y
            # stack to [B * K, 4] and then reshape to [B, K, 2, 2]
            # where last 2 dims are covariance matrix
            feature_covar = torch.cat([var_x, var_xy, var_xy, var_y], 1).reshape(
                -1, self._num_kp, 2, 2
            )
            feature_keypoints = (feature_keypoints, feature_covar)

        return feature_keypoints


class ObsEncoder(nn.Module):
    def __init__(self, in_channels=1, D=256, num_kp=16, map_size=128):
        """
        Obs encoder applied to the static occupancy map.
        CNN -> SpatialSoftmax (num_kp keypoints) -> project to D.
        """
        super().__init__()
        cnn_ch = 128
        self.net = nn.Sequential(
            ResBlock(in_channels, 32, stride=2),  # map_size -> map_size/2
            ResBlock(32, 64, stride=2),  # -> map_size/4
            ResBlock(64, cnn_ch, stride=2),  # -> map_size/8
        )

        feat_h = map_size // 8
        feat_w = map_size // 8
        self.spatial_softmax = SpatialSoftmax(
            input_shape=(cnn_ch, feat_h, feat_w),
            num_kp=num_kp,
        )
        self.kp_proj = nn.Sequential(
            nn.Linear(2, D),
            nn.GELU(),
            nn.Linear(D, D),
        )

    def forward(self, x):
        # x: (B, 1, H, W)
        features = self.net(x)  # (B, cnn_ch, H/8, W/8)
        keypoints = self.spatial_softmax(features)  # (B, num_kp, 2)
        tokens = self.kp_proj(keypoints)  # (B, num_kp, D)
        return tokens




# class ResNet18:
#     """
#     modified from benchnpin feature_extractors.py
#     A custom feature extractor based on ResNet 18
#     """
#     def __init__(self, n_input_channels, features_dim: int, weights=None):
#         # load resnet-18 model
#         self.resnet = resnet18(weights=weights)

#         # modify the first conv layer to accept channels according to the environment
#         self.resnet.conv1 = nn.Conv2d(
#             in_channels=n_input_channels,  # Set the new input channels
#             out_channels=self.resnet.conv1.out_channels,  # Keep the same number of output channels
#             kernel_size=self.resnet.conv1.kernel_size,  # Keep kernel size
#             stride=self.resnet.conv1.stride,  # Keep stride
#             padding=self.resnet.conv1.padding,  # Keep padding
#             bias=self.resnet.conv1.bias is not None,  # Match bias usage
#         )

#         # remove the last fully connected layer, which was designed for classification
#         self.resnet = nn.Sequential(*list(self.resnet.children())[:-1])

#     def forward(self, x):
#         x = self.resnet(x)
#         x = torch.flatten(x, 1)
#         return x
