# Copyright 2024 Big Vision Authors. Licensed under Apache-2.0.
# Modified: explicit NNX modules for teaching pi0; no LoRA or pi0.5.
"""Gemma building blocks. Attention tensors are [batch, tokens, heads, head_dim]."""

from flax import nnx
import jax
import jax.numpy as jnp

def attention_mask(valid, groups):
    """A query may read valid keys in its own group or an earlier group."""
    return (groups[None, :] <= groups[:, None])[None] & valid[:, :, None] & valid[:, None, :]


def time_embedding(time, width):
    periods = 0.004 * (4.0 / 0.004) ** jnp.linspace(0, 1, width // 2, dtype=jnp.float32)
    angles = time.astype(jnp.float32)[:, None] * (2 * jnp.pi / periods[None])
    return jnp.concatenate((jnp.sin(angles), jnp.cos(angles)), axis=-1)


def rope(x, positions):
    """Rotate pairs formed by the two halves of each head, as in Gemma."""
    frequencies = 10000.0 ** (-jnp.arange(0, x.shape[-1], 2, dtype=jnp.float32) / x.shape[-1])
    angle = positions[:, :, None, None] * frequencies[None, None, None, :]
    first, second = jnp.split(x.astype(jnp.float32), 2, axis=-1)
    rotated = jnp.concatenate((first * jnp.cos(angle) - second * jnp.sin(angle),
                               second * jnp.cos(angle) + first * jnp.sin(angle)), axis=-1)
    return rotated.astype(x.dtype)


def attention(q, k, v, mask):
    """Explicit grouped-query attention; float32 scores and softmax."""
    groups = q.shape[2] // k.shape[2]
    q = q.reshape(*q.shape[:2], k.shape[2], groups, q.shape[-1])
    scores = jnp.einsum("btkgd,bskd->bkgts", q.astype(jnp.float32), k.astype(jnp.float32))
    scores = scores * q.shape[-1] ** -0.5
    scores = jnp.where(mask[:, None, None], scores, -2.3819763e38)
    weights = jax.nn.softmax(scores, axis=-1).astype(v.dtype)
    out = jnp.einsum("bkgts,bskd->btkgd", weights, v)
    return out.reshape(*out.shape[:2], -1)


class Linear(nnx.Module):
    """y = x W + b; float32 parameters with configurable compute precision."""
    def __init__(self, din, dout, *, rngs, bias=True, dtype=jnp.float32):
        self.kernel = nnx.Param(jax.nn.initializers.lecun_normal()(rngs.params(), (din, dout), jnp.float32))
        self.bias = nnx.Param(jnp.zeros(dout, dtype=jnp.float32)) if bias else None
        self.dtype = dtype

    def __call__(self, x):
        y = x.astype(self.dtype) @ self.kernel[...].astype(self.dtype)
        return y if self.bias is None else y + self.bias[...].astype(self.dtype)


class LayerNorm(nnx.Module):
    """SigLIP normalization, with mean subtraction and learned shift."""
    def __init__(self, width):
        self.scale = nnx.Param(jnp.ones(width, dtype=jnp.float32))
        self.bias = nnx.Param(jnp.zeros(width, dtype=jnp.float32))

    def __call__(self, x):
        value = x.astype(jnp.float32)
        # This is the fast-variance convention used by Flax LayerNorm in OpenPI.
        mean = jnp.mean(value, axis=-1, keepdims=True)
        variance = jnp.maximum(jnp.mean(value ** 2, axis=-1, keepdims=True) - mean ** 2, 0)
        value = (value - mean) * jax.lax.rsqrt(variance + 1e-6)
        return (value * self.scale[...] + self.bias[...]).astype(x.dtype)


class RMSNorm(nnx.Module):
    """Gemma normalization: no centering, and a zero-initialized residual scale."""
    def __init__(self, width):
        self.scale = nnx.Param(jnp.zeros(width, dtype=jnp.float32))

    def __call__(self, x):
        value = x.astype(jnp.float32)
        value = value * jax.lax.rsqrt(jnp.mean(value ** 2, axis=-1, keepdims=True) + 1e-6)
        return (value * (1 + self.scale[...])).astype(x.dtype)


class GatedMLP(nnx.Module):
    def __init__(self, width, hidden, *, rngs, dtype=jnp.float32):
        self.gate = Linear(width, hidden, bias=False, dtype=dtype, rngs=rngs)
        self.up = Linear(width, hidden, bias=False, dtype=dtype, rngs=rngs)
        self.down = Linear(hidden, width, bias=False, dtype=dtype, rngs=rngs)

    def __call__(self, x):
        return self.down(jax.nn.gelu(self.gate(x), approximate=True) * self.up(x))


class Expert(nnx.Module):
    """One set of weights: VLM tokens and action tokens use different Experts."""
    def __init__(self, config, width, hidden, *, rngs, dtype=jnp.float32):
        self.config = c = config
        self.attn_norm = RMSNorm(width)
        self.ffn_norm = RMSNorm(width)
        self.q = Linear(width, c.heads * c.head_dim, bias=False, dtype=dtype, rngs=rngs)
        self.k = Linear(width, c.kv_heads * c.head_dim, bias=False, dtype=dtype, rngs=rngs)
        self.v = Linear(width, c.kv_heads * c.head_dim, bias=False, dtype=dtype, rngs=rngs)
        self.out = Linear(c.heads * c.head_dim, width, bias=False, dtype=dtype, rngs=rngs)
        self.mlp = GatedMLP(width, hidden, dtype=dtype, rngs=rngs)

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


class JointBlock(nnx.Module):
    def __init__(self, config, *, rngs, dtype=jnp.float32):
        c = config
        self.vlm = Expert(c, c.vlm_width, c.vlm_mlp, dtype=dtype, rngs=rngs)
        self.action = Expert(c, c.action_width, c.action_mlp, dtype=dtype, rngs=rngs)

    def __call__(self, prefix, suffix, positions, mask):
        """Project separately, concatenate Q/K/V, attend jointly, split outputs."""
        n = prefix.shape[1]
        pq, pk, pv = self.vlm.project(prefix, positions[:, :n])
        sq, sk, sv = self.action.project(suffix, positions[:, n:])
        q = jnp.concatenate((pq, sq), axis=1)
        k = jnp.concatenate((pk, sk), axis=1)
        v = jnp.concatenate((pv, sv), axis=1)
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
        k = jnp.concatenate((cache[0], k), axis=1)
        v = jnp.concatenate((cache[1], v), axis=1)
        return self.action.finish(suffix, attention(q, k, v, mask))
