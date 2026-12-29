from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.utils.checkpoint import checkpoint


class _Attention(nn.Module):

    def __init__(self, dim, num_heads, qkv_bias=True, qk_norm=True):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = int(num_heads)
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(b, n, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        x = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class _Mlp(nn.Module):

    def __init__(self, dim, hidden_dim, bias=True):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class DecoderBlock(nn.Module):

    class SelfAttnBlock(nn.Module):

        def __init__(self, dim, num_heads, qkv_bias=True, qk_norm=True):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.gs_self_attn = _Attention(dim, num_heads, qkv_bias, qk_norm)

        def forward(self, tokens, shift=None, scale=None):
            tokens = self.norm(tokens)
            return self.gs_self_attn(tokens)

    class MlpBlock(nn.Module):

        def __init__(self, dim, mlp_ratio, ffn_bias=True):
            super().__init__()
            self.norm = nn.LayerNorm(dim)
            self.mlp = _Mlp(dim, int(dim * mlp_ratio), ffn_bias)

        def forward(self, tokens, shift=None, scale=None):
            tokens = self.norm(tokens)
            return self.mlp(tokens)
