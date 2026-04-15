import torch.nn as nn
import torch.nn.functional as F
import torch


class PoseEncoder(nn.Module):
    """
    Projects poses to the D dimensional embedding
    """
    def __init__(self, in_dim, D):
        super().__init__()
        self.D = D
        self.net = nn.Sequential(
            nn.Linear(in_dim, D // 2),
            nn.LayerNorm(D // 2), 
            nn.GELU(),
            nn.Linear(D // 2, D),
            nn.LayerNorm(D)
        )
    
    def forward(self, x):
        return self.net(x)


class PoseDecoder(nn.Module):
    """
    Projects from D dimensional embedding to the pose dim
    """
    def __init__(self, D, out_dim):
        super().__init__()
        self.D = D
        self.net = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Linear(D // 2, out_dim)
        )

    def forward(self, x):
        return self.net(x)
