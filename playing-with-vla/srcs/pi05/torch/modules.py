# Adapted from Physical Intelligence OpenPI / Big Vision under Apache-2.0.
"""The pi0.5 changes: adaptive normalization and gated action residuals."""

import torch
from torch import nn

from srcs.pi0.torch.modules import Linear, GatedMLP, Expert, attention, rope


class AdaptiveRMSNorm(nn.Module):
    def __init__(self, width, *, dtype=torch.float32):
        super().__init__()
        self.modulation = Linear(width, 3 * width, dtype=dtype)
        # OpenPI initializes both kernel and bias to zero. Gates are raw values.
        nn.init.zeros_(self.modulation.kernel)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x, condition):
        value = x.to(torch.float32)
        value = value * torch.rsqrt(torch.mean(value ** 2, dim=-1, keepdim=True) + 1e-6)
        scale, shift, gate = torch.chunk(self.modulation(condition)[:, None], 3, dim=-1)
        normalized = value * (1 + scale) + shift
        return normalized.to(x.dtype), gate


class ActionExpert(nn.Module):
    def __init__(self, config, *, dtype=torch.float32):
        super().__init__()
        self.config = c = config
        self.attn_norm = AdaptiveRMSNorm(c.action_width, dtype=dtype)
        self.ffn_norm = AdaptiveRMSNorm(c.action_width, dtype=dtype)
        self.q = Linear(c.action_width, c.heads * c.head_dim, bias=False, dtype=dtype)
        self.k = Linear(c.action_width, c.kv_heads * c.head_dim, bias=False, dtype=dtype)
        self.v = Linear(c.action_width, c.kv_heads * c.head_dim, bias=False, dtype=dtype)
        self.out = Linear(c.heads * c.head_dim, c.action_width, bias=False, dtype=dtype)
        self.mlp = GatedMLP(c.action_width, c.action_mlp, dtype=dtype)

    def project(self, x, positions, condition):
        c = self.config
        x, gate = self.attn_norm(x, condition)
        q = self.q(x).reshape(*x.shape[:2], c.heads, c.head_dim)
        k = self.k(x).reshape(*x.shape[:2], c.kv_heads, c.head_dim)
        v = self.v(x).reshape(*x.shape[:2], c.kv_heads, c.head_dim)
        return rope(q, positions), rope(k, positions), v, gate

    def finish(self, x, attended, gate, condition):
        x = x + gate * self.out(attended)
        normalized, ffn_gate = self.ffn_norm(x, condition)
        return x + ffn_gate * self.mlp(normalized)


class JointBlock(nn.Module):
    def __init__(self, config, *, dtype=torch.float32):
        super().__init__()
        c = config
        self.vlm = Expert(c, c.vlm_width, c.vlm_mlp, dtype=dtype)
        self.action = ActionExpert(c, dtype=dtype)

    def forward(self, prefix, suffix, positions, mask, condition):
        n = prefix.shape[1]
        pq, pk, pv = self.vlm.project(prefix, positions[:, :n])
        sq, sk, sv, gate = self.action.project(suffix, positions[:, n:], condition)
        q, k, v = (torch.cat(pair, dim=1) for pair in ((pq, sq), (pk, sk), (pv, sv)))
        attended = attention(q, k, v, mask)
        prefix_out = self.vlm.finish(prefix, attended[:, :n])
        suffix_out = self.action.finish(suffix, attended[:, n:], gate, condition)
        return prefix_out, suffix_out

    def prefill(self, prefix, positions, mask):
        q, k, v = self.vlm.project(prefix, positions)
        return self.vlm.finish(prefix, attention(q, k, v, mask)), (k, v)

    def decode(self, suffix, positions, mask, cache, condition):
        q, k, v, gate = self.action.project(suffix, positions, condition)
        k = torch.cat((cache[0], k), dim=1)
        v = torch.cat((cache[1], v), dim=1)
        return self.action.finish(suffix, attention(q, k, v, mask), gate, condition)
