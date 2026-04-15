import torch.nn as nn
import torch
import torch.nn.functional as F
import math


class CausalSelfAttention(nn.Module):
    """
    based on: https://github.com/karpathy/nanoGPT/blob/master/model.py

    args:
        - D: embedding dimension
        - num_heads: num of attention heads
        - dropout
    """
    def __init__(self, D : int, num_heads : int, dropout : float):
        super().__init__()

        assert D % num_heads == 0

        self.c_attn = nn.Linear(D, 3 * D)

        # output projection
        self.c_proj = nn.Linear(D, D)

        # regularize
        self.resid_drop = nn.Dropout(dropout)
        self.num_heads = num_heads
        self.D = D
        self.dropout = dropout

    def forward(self, x : torch.Tensor):
        B, T, D = x.shape

        q, k, v = self.c_attn(x).split(self.D, dim=2)
        # (B, num heads, T, D per head)
        q = q.view(B, T, self.num_heads, D // self.num_heads).transpose(1, 2)
        k = k.view(B, T, self.num_heads, D // self.num_heads).transpose(1, 2)
        v = v.view(B, T, self.num_heads, D // self.num_heads).transpose(1, 2)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)

        y = y.transpose(1, 2).contiguous().view(B, T, D)  # re-assembles all head outputs side by side
        output = self.resid_drop(self.c_proj(y))
        return output


class Attention(nn.Module):
    """
    based on: https://github.com/karpathy/nanoGPT/blob/master/model.py

    args:
        - D: embedding dimension
        - num_heads: num of attention heads
        - block_size: max length of input seq 
        - dropout
    """
    def __init__(self, D : int, num_heads : int, dropout : float):
        super().__init__()

        assert D % num_heads == 0

        self.q_proj = nn.Linear(D, D)
        self.k_proj = nn.Linear(D, D)
        self.v_proj = nn.Linear(D, D)
        self.c_proj = nn.Linear(D, D)
        self.num_heads = num_heads
        self.D = D
        self.dropout = dropout
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x : torch.Tensor, context : torch.Tensor = None):
        """
        x is queries: (B, num_q, D) 
        context: keys and values (B, num_kv, D)
            - For self attention, use context=None   
        """
        if context is None:
            context = x

        B, num_q, D = x.shape
        num_kv = context.shape[1] # seq length of the keys

        
        q = self.q_proj(x).view(B, num_q, self.num_heads, D // self.num_heads).transpose(1, 2)
        k = self.k_proj(context).view(B, num_kv, self.num_heads, D // self.num_heads).transpose(1, 2)
        v = self.v_proj(context).view(B, num_kv, self.num_heads, D // self.num_heads).transpose(1, 2)

        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)

        y = y.transpose(1, 2).contiguous().view(B, num_q, D)  # re-assembles all head outputs side by side
        output = self.resid_drop(self.c_proj(y))
        return output
