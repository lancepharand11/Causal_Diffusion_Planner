import math
import torch
import torch.nn as nn
import numpy as np


"""
CompDiffuser denoiser. 1D DiT backbone over a single chunk tau.

adaLN cond: diffusion timestep + left/right neighbor-overlap
summaries (small DiT encoders) + inpaint tokens

Variable chunk length T per segment (because a "full traj" between box-placed
events varies in length and we set K, h_o as hyperparams -> T = (L + (K-1)*h_o)/K)
    - NOTE: CompDiffuser didn't specify how the do the overlapping of trajs so I did the above 

Pad to t_max and pass key_padding_mask to MHA so padded positions don't
contribute. Loss is computed only over valid positions (in planner.py just like in my traj planner)

Based on:
    - DiT: https://github.com/facebookresearch/DiT
    - CompDiffuser: https://comp-diffuser.github.io
"""


def modulate(x, shift, scale):
    """adaLN: x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)"""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def get_1d_sincos_pos_embed(D, length):
    """1D sin-cos positional embedding -> (length, D)"""
    assert D % 2 == 0
    pos = np.arange(length, dtype=np.float32)
    omega = np.arange(D // 2, dtype=np.float64) / (D / 2.)
    omega = 1. / 10000 ** omega
    out = np.einsum('m,d->md', pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


class TimestepEmbedder(nn.Module):
    """sinusoidal timestep embedding -> MLP. From DiT"""
    def __init__(self, D, freq_emb_size=256):
        super().__init__()
        self.freq_emb_size = freq_emb_size
        self.mlp = nn.Sequential(
            nn.Linear(freq_emb_size, D, bias=True),
            nn.SiLU(),
            nn.Linear(D, D, bias=True),
        )

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t, self.freq_emb_size))


class DiTBlock(nn.Module):
    """
    Standard DiT block w/ adaLN-zero. Uses nn.MultiheadAttention so we can
    pass key_padding_mask -> padded positions ignored in self-attn
    """
    def __init__(self, D, num_heads, mlp_ratio=4.0, cond_dim=None, dropout=0.0):
        super().__init__()
        cond_dim = D if cond_dim is None else cond_dim

        self.norm1 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(D, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)

        mlp_hidden = int(D * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(D, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, D),
        )

        # adaLN: 6 params per block (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * D, bias=True),
        )

    def forward(self, x, c, key_padding_mask=None):
        """
        x: (B, T, D)
        c: (B, cond_dim) -> adaLN signal
        key_padding_mask: (B, T) bool, True = ignore (padded part of the traj)
        """
        s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = self.adaLN_modulation(c).chunk(6, dim=1)

        x_norm = modulate(self.norm1(x), s_msa, sc_msa)
        attn_out = self.attn(
            x_norm, x_norm, x_norm,
            key_padding_mask=key_padding_mask, need_weights=False,
        )[0]
        x = x + g_msa.unsqueeze(1) * attn_out
        x = x + g_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), s_mlp, sc_mlp))
        return x


class FinalLayer(nn.Module):
    """final adaLN -> linear projection back to output dim"""
    def __init__(self, D, output_dim, cond_dim=None):
        super().__init__()
        cond_dim = D if cond_dim is None else cond_dim
        self.norm_final = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(D, output_dim, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * D, bias=True),
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class OvlpEncoder(nn.Module):
    """
    Small DiT encoder over a (B, h_o, transition_dim) overlap region + its
    diffusion timestep. 
  
    Prepends a learned CLS token and runs h_o+1 tokens
    through DiT blocks + a final adaLN layer. The CLS token's output is the
    encoder summary (out_dim = hidden_size).

    h_o is fixed across all samples so no padding here.
    """
    def __init__(self, transition_dim, h_o, hidden_size, depth, num_heads,
                 mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.x_embedder = nn.Linear(transition_dim, hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)

        # CLS token at position 0
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        nn.init.normal_(self.cls_token, std=0.02)

        self.register_buffer(
            'pos_embed',
            torch.from_numpy(get_1d_sincos_pos_embed(hidden_size, h_o + 1)).float().unsqueeze(0),
        )

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                     cond_dim=hidden_size, dropout=dropout)
            for _ in range(depth)
        ])
        # final_layer applied over ALL tokens -> then slice the CLS output
        self.final_layer = FinalLayer(hidden_size, output_dim=hidden_size, cond_dim=hidden_size)
        self.out_dim = hidden_size

    def forward(self, ovlp_traj, time):
        """
        ovlp_traj: (B, h_o, transition_dim)
        time: (B,) batch of diff timesteps
        returns: (B, hidden_size) -> CLS token output
        
        ! NOTE: didn't apply frame stacking in the encoder since the h_o is going to be small 
            -> so no efficency saving in our case
        """
        b = ovlp_traj.shape[0]
        x = self.x_embedder(ovlp_traj)  # (B, h_o, hidden)
        cls = self.cls_token.expand(b, -1, -1)  # (B, 1, hidden)
        
        x = torch.cat([cls, x], dim=1) + self.pos_embed  # (B, h_o+1, hidden)
        c = self.t_embedder(time)
        
        for block in self.blocks:
            x = block(x, c)  # no padding -> no mask needed here
        
        x = self.final_layer(x, c)
        cls_latents = x[:, 0, :]
        return cls_latents


class CompDiffuserDiT(nn.Module):
    """
    1D DiT denoiser for CompDiffuser

    forward inputs:
        - x: (B, t_max, transition_dim) noisy chunk, zero-padded after valid_len
        - time: (B,) diffusion timestep
        - valid_mask: (B, t_max) bool, True = real frame, False = padding
        - tj_cond: dict
            * st_ovlp_traj: (B, h_o, transition_dim) noisy left-neighbor ovlp
            * st_ovlp_t: (B,) noise level for st_ovlp_traj
            * st_ovlp_is_drop: (B,) bool, True -> zero out st_ovlp_feat (CFG)
            * end_ovlp_traj/end_ovlp_t/end_ovlp_is_drop: same on the right
            * is_st_inpat: (B,) bool, True -> q_s is inpainted at chunk[0]
            * is_end_inpat: (B,) bool, True -> q_g is inpainted at chunk[-1]

    returns:
        - eps: (B, t_max, transition_dim) noise pred over the full padded chunk
                (caller masks padded positions out of the loss via valid_mask)
                
    defaults match the DiT 64 tokens per head
    """
    def __init__(
        self,
        transition_dim,
        t_max,
        h_o,
        # main DiT
        hidden_size=512,
        num_layers=6,
        num_heads=8,
        mlp_ratio=4.0,
        dropout=0.10,
        # ovlp encoders (output dim = ovlp_hidden_size, CLS-token summary)
        ovlp_hidden_size=256,
        ovlp_depth=2,
        ovlp_num_heads=4,
        # inpaint tokens
        inpaint_token_dim=32,
        inpaint_token_type='learn_if_inpt',  # 'const' or 'learn_if_inpt'
    ):
        super().__init__()
        assert hidden_size % num_heads == 0
        assert ovlp_hidden_size % ovlp_num_heads == 0

        self.transition_dim = transition_dim
        self.t_max = t_max
        self.h_o = h_o
        self.hidden_size = hidden_size
        self.inpaint_token_dim = inpaint_token_dim
        self.inpaint_token_type = inpaint_token_type

        # input projection (transition_dim -> hidden) + pos embed (sin-cos, frozen)
        self.x_embedder = nn.Linear(transition_dim, hidden_size)
        self.register_buffer(
            'pos_embed',
            torch.from_numpy(get_1d_sincos_pos_embed(hidden_size, t_max)).float().unsqueeze(0),
        )

        # ovlp encoders (left/right have separate weights). out_dim = ovlp_hidden_size
        self.st_ovlp_model = OvlpEncoder(
            transition_dim=transition_dim, h_o=h_o,
            hidden_size=ovlp_hidden_size, depth=ovlp_depth,
            num_heads=ovlp_num_heads, mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.end_ovlp_model = OvlpEncoder(
            transition_dim=transition_dim, h_o=h_o,
            hidden_size=ovlp_hidden_size, depth=ovlp_depth,
            num_heads=ovlp_num_heads, mlp_ratio=mlp_ratio,
            dropout=dropout,
        )

        # inpaint tokens (flag embeddings for the model)
        self._init_inpaint_tokens()

        # adaLN cond_dim = ovlp encoder + inpaint tokens
        cond_dim = 2 * ovlp_hidden_size + 2 * inpaint_token_dim
        self.t_embedder = TimestepEmbedder(cond_dim)
        self.cond_dim = cond_dim

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                     cond_dim=cond_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.final_layer = FinalLayer(hidden_size, transition_dim, cond_dim=cond_dim)

        self._init_weights()

        n_params = sum(p.numel() for p in self.parameters())
        print(f"CompDiffuserDiT: {n_params:,} parameters")

    def _init_inpaint_tokens(self):
        """
        flag embeddings telling the model whether q_s / q_g is inpainted at the
        chunk boundary
        
        two strategies:
            - const: 1's vs 0's (fixed)
            - learn_if_inpt: learned vec when inpat, 0's when not
        """
        D = self.inpaint_token_dim
        
        if self.inpaint_token_type == 'const':
            self.register_buffer('st_use_inpaint_token', torch.ones(1, D))
            self.register_buffer('st_no_inpaint_token', torch.zeros(1, D))
            self.register_buffer('end_use_inpaint_token', torch.ones(1, D))
            self.register_buffer('end_no_inpaint_token', torch.zeros(1, D))
        elif self.inpaint_token_type == 'learn_if_inpt':
            # 0 for no inpaint, learned vec if do inpaint
            self.st_use_inpaint_token = nn.Parameter(torch.zeros(1, D))
            self.end_use_inpaint_token = nn.Parameter(torch.zeros(1, D))
            nn.init.normal_(self.st_use_inpaint_token, std=0.02)
            nn.init.normal_(self.end_use_inpaint_token, std=0.02)
            self.register_buffer('st_no_inpaint_token', torch.zeros(1, D))
            self.register_buffer('end_no_inpaint_token', torch.zeros(1, D))
        else:
            raise NotImplementedError(f"inpaint_token_type={self.inpaint_token_type}")

        # optional projection -> Identity by default since compdiff did that
        self.st_inpaint_proj = nn.Identity()
        self.end_inpaint_proj = nn.Identity()

    def _init_weights(self):
        def _basic(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.apply(_basic)

        # covers main DiT + ovlp encoders
        for m in self.modules():
            # t_embedder MLPs: small std (DiT default)
            if isinstance(m, TimestepEmbedder):
                nn.init.normal_(m.mlp[0].weight, std=0.02)
                nn.init.normal_(m.mlp[2].weight, std=0.02)
            # zero-init adaLN final-linear in every DiTBlock -> identity start
            elif isinstance(m, DiTBlock):
                nn.init.zeros_(m.adaLN_modulation[-1].weight)
                nn.init.zeros_(m.adaLN_modulation[-1].bias)
            # zero-init every FinalLayer adaLN + projection -> output starts at zero
            elif isinstance(m, FinalLayer):
                nn.init.zeros_(m.adaLN_modulation[-1].weight)
                nn.init.zeros_(m.adaLN_modulation[-1].bias)
                nn.init.zeros_(m.linear.weight)
                nn.init.zeros_(m.linear.bias)

    def _build_inpaint_token(self, is_inpat, use_token, no_token, proj):
        """
        args:
            - is_inpat: (B,) per sample flag on whether or not to use inpat
            - use_token: inpainting is active embedding
            - no_token: inpainting is NOT active embedding 
            - proj for now is just identity like in compdiffuser 
        """
        gate = is_inpat.to(use_token.dtype).unsqueeze(-1)  # (B, 1)
        token = gate * use_token + (1.0 - gate) * no_token  # (B, D)
        return proj(token)

    def forward(self, x, time, valid_mask, tj_cond):
        """
        x: (B, t_max, transition_dim)
            -> transition_dim: means state transition dim -> in our case, it's 6 [robot_x, robot_y, sin(theta), cos(theta), box_x, box_y]
        time: (B,)
        valid_mask: (B, t_max) bool, True = real frame
        tj_cond: dict (see above)

        returns: (B, t_max, transition_dim) noise pred
        """
        B, T = x.shape[:2]
        assert T == self.t_max
        assert valid_mask.shape == (B, T)

        # inpaint vs ovlp must be mutually exclusive on each side
        # -> you either have a chunk as a neighbor or a fixed boundary (start/end state)
        if self.training:
            assert not (tj_cond['is_st_inpat'] & ~tj_cond['st_ovlp_is_drop']).any(), \
                "is_st_inpat=True requires st_ovlp_is_drop=True (mutually exclusive)"
            assert not (tj_cond['is_end_inpat'] & ~tj_cond['end_ovlp_is_drop']).any(), \
                "is_end_inpat=True requires end_ovlp_is_drop=True (mutually exclusive)"

        # input projection + pos embed
        x_emb = self.x_embedder(x) + self.pos_embed[:, :T]  # (B, T, D)

        st_ovlp_feat = self.st_ovlp_model(tj_cond['st_ovlp_traj'], tj_cond['st_ovlp_t'])
        end_ovlp_feat = self.end_ovlp_model(tj_cond['end_ovlp_traj'], tj_cond['end_ovlp_t'])
        
        # CFG dropout -> zero out where flagged
        st_ovlp_feat = st_ovlp_feat.masked_fill(tj_cond['st_ovlp_is_drop'].unsqueeze(-1), 0.0)
        end_ovlp_feat = end_ovlp_feat.masked_fill(tj_cond['end_ovlp_is_drop'].unsqueeze(-1), 0.0)

        # inpaint tokens (B, inpaint_token_dim)
        st_token = self._build_inpaint_token(
            tj_cond['is_st_inpat'], self.st_use_inpaint_token,
            self.st_no_inpaint_token, self.st_inpaint_proj)
        end_token = self._build_inpaint_token(
            tj_cond['is_end_inpat'], self.end_use_inpaint_token,
            self.end_no_inpaint_token, self.end_inpaint_proj)

        # adaLN cond
        y_cat = torch.cat([st_ovlp_feat, end_ovlp_feat, st_token, end_token], dim=-1)
        c = self.t_embedder(time) + y_cat

        # mask for attn: valid_mask is True = valid -> invert for attn mask since True means ignore
        kpm = ~valid_mask  # (B, T)

        # denoising
        h = x_emb
        for block in self.blocks:
            h = block(h, c, key_padding_mask=kpm)
        eps = self.final_layer(h, c)  # (B, T, transition_dim)

        # zero out preds on padded positions -> will do this again in loss func anyways 
        eps = eps * valid_mask.unsqueeze(-1).to(eps.dtype)
        return eps
