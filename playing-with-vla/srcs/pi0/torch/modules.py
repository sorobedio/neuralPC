# Copyright 2024 Big Vision Authors. Licensed under Apache-2.0.
# Modified: explicit PyTorch modules for teaching pi0; no LoRA or pi0.5.
"""Gemma building blocks. Attention tensors are [batch, tokens, heads, head_dim]."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def lecun_normal_(tensor, fan_in):
    """Truncated normal with variance 1/fan_in, as in the NNX teaching model."""
    std = 1 / math.sqrt(fan_in) / 0.8796256610342398
    return nn.init.trunc_normal_(tensor, std=std, a=-2 * std, b=2 * std)


def attention_mask(valid, groups):
    """A query may read valid keys in its own group or an earlier group."""
    return (groups[None, :] <= groups[:, None])[None] & valid[:, :, None] & valid[:, None, :]


def time_embedding(time, width):
    periods = 0.004 * (4.0 / 0.004) ** torch.linspace(0, 1, width // 2, dtype=torch.float32, device=time.device)
    angles = time.to(torch.float32)[:, None] * (2 * torch.pi / periods[None])
    return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)


def rope(x, positions):
    """Rotate pairs formed by the two halves of each head, as in Gemma."""
    frequencies = 10000.0 ** (-torch.arange(0, x.shape[-1], 2, dtype=torch.float32, device=x.device) / x.shape[-1])
    angle = positions[:, :, None, None] * frequencies[None, None, None, :]
    first, second = torch.chunk(x.to(torch.float32), 2, dim=-1)
    rotated = torch.cat((first * torch.cos(angle) - second * torch.sin(angle),
                               second * torch.cos(angle) + first * torch.sin(angle)), dim=-1)
    return rotated.to(x.dtype)


def attention(q, k, v, mask):
    """Explicit grouped-query attention; float32 scores and softmax."""
    groups = q.shape[2] // k.shape[2]
    q = q.reshape(*q.shape[:2], k.shape[2], groups, q.shape[-1])
    scores = torch.einsum("btkgd,bskd->bkgts", q.to(torch.float32), k.to(torch.float32))
    scores = scores * q.shape[-1] ** -0.5
    scores = torch.where(mask[:, None, None], scores, -2.3819763e38)
    weights = torch.softmax(scores, dim=-1).to(v.dtype)
    out = torch.einsum("bkgts,bskd->btkgd", weights, v)
    return out.reshape(*out.shape[:2], -1)


class Linear(nn.Module):
    """y = x W + b; float32 parameters with configurable compute precision."""
    def __init__(self, din, dout, *, bias=True, dtype=torch.float32):
        super().__init__()
        self.kernel = nn.Parameter(torch.empty(din, dout, dtype=torch.float32))
        lecun_normal_(self.kernel, din)
        self.bias = nn.Parameter(torch.zeros(dout, dtype=torch.float32)) if bias else None
        self.dtype = dtype

    def forward(self, x):
        y = x.to(self.dtype) @ self.kernel.to(self.dtype)
        return y if self.bias is None else y + self.bias.to(self.dtype)


class LayerNorm(nn.Module):
    """SigLIP normalization, with mean subtraction and learned shift."""
    def __init__(self, width):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(width, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(width, dtype=torch.float32))

    def forward(self, x):
        value = x.to(torch.float32)
        # This is the fast-variance convention used by Flax LayerNorm in OpenPI.
        mean = torch.mean(value, dim=-1, keepdim=True)
        variance = (torch.mean(value ** 2, dim=-1, keepdim=True) - mean ** 2).clamp_min(0)
        value = (value - mean) * torch.rsqrt(variance + 1e-6)
        return (value * self.scale + self.bias).to(x.dtype)


class RMSNorm(nn.Module):
    """Gemma normalization: no centering, and a zero-initialized residual scale."""
    def __init__(self, width):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(width, dtype=torch.float32))

    def forward(self, x):
        value = x.to(torch.float32)
        value = value * torch.rsqrt(torch.mean(value ** 2, dim=-1, keepdim=True) + 1e-6)
        return (value * (1 + self.scale)).to(x.dtype)


class GatedMLP(nn.Module):
    def __init__(self, width, hidden, *, dtype=torch.float32):
        super().__init__()
        self.gate = Linear(width, hidden, bias=False, dtype=dtype)
        self.up = Linear(width, hidden, bias=False, dtype=dtype)
        self.down = Linear(hidden, width, bias=False, dtype=dtype)

    def forward(self, x):
        return self.down(F.gelu(self.gate(x), approximate="tanh") * self.up(x))


class Expert(nn.Module):
    """One set of weights: VLM tokens and action tokens use different Experts."""
    def __init__(self, config, width, hidden, *, dtype=torch.float32):
        super().__init__()
        self.config = c = config
        self.attn_norm = RMSNorm(width)
        self.ffn_norm = RMSNorm(width)
        self.q = Linear(width, c.heads * c.head_dim, bias=False, dtype=dtype)
        self.k = Linear(width, c.kv_heads * c.head_dim, bias=False, dtype=dtype)
        self.v = Linear(width, c.kv_heads * c.head_dim, bias=False, dtype=dtype)
        self.out = Linear(c.heads * c.head_dim, width, bias=False, dtype=dtype)
        self.mlp = GatedMLP(width, hidden, dtype=dtype)

    def project(self, x, positions):
        c = self.config
        x = self.attn_norm(x)
        q = self.q(x).reshape(*x.shape[:2], c.heads, c.head_dim)
        k = self.k(x).reshape(*x.shape[:2], c.kv_heads, c.head_dim)
        v = self.v(x).reshape(*x.shape[:2], c.kv_heads, c.head_dim)
        return rope(q, positions), rope(k, positions), v

    def finish(self, x, attended):
        x = x + self.out(attended)
        return x + self.mlp(self.ffn_norm(x))


class JointBlock(nn.Module):
    def __init__(self, config, *, dtype=torch.float32):
        super().__init__()
        c = config
        self.vlm = Expert(c, c.vlm_width, c.vlm_mlp, dtype=dtype)
        self.action = Expert(c, c.action_width, c.action_mlp, dtype=dtype)

    def forward(self, prefix, suffix, positions, mask):
        """Project separately, concatenate Q/K/V, attend jointly, split outputs."""
        n = prefix.shape[1]
        pq, pk, pv = self.vlm.project(prefix, positions[:, :n])
        sq, sk, sv = self.action.project(suffix, positions[:, n:])
        q = torch.cat((pq, sq), dim=1)
        k = torch.cat((pk, sk), dim=1)
        v = torch.cat((pv, sv), dim=1)
        attended = attention(q, k, v, mask)  # One output for EVERY query token.
        prefix_attended = attended[:, :n]
        suffix_attended = attended[:, n:]
        # Both slices are used. Each finish adds its own original input residual.
        prefix_out = self.vlm.finish(prefix, prefix_attended)
        suffix_out = self.action.finish(suffix, suffix_attended)
        return prefix_out, suffix_out  # Both streams enter the next joint layer.

    def prefill(self, prefix, positions, mask):
        q, k, v = self.vlm.project(prefix, positions)
        return self.vlm.finish(prefix, attention(q, k, v, mask)), (k, v)

    def decode(self, suffix, positions, mask, cache):
        q, k, v = self.action.project(suffix, positions)
        k = torch.cat((cache[0], k), dim=1)
        v = torch.cat((cache[1], v), dim=1)
        return self.action.finish(suffix, attention(q, k, v, mask))
