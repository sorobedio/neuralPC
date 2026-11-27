# Adapted from Physical Intelligence OpenPI / Big Vision under Apache-2.0.
"""The pi0.5 changes: adaptive normalization and gated action residuals."""

from flax import nnx
import jax
import jax.numpy as jnp

from srcs.pi0.jax.modules import Linear, GatedMLP, Expert, attention, rope


class AdaptiveRMSNorm(nnx.Module):
    def __init__(self, width, *, rngs, dtype=jnp.float32):
        self.modulation = Linear(width, 3 * width, rngs=rngs, dtype=dtype)
        # OpenPI initializes both kernel and bias to zero. Gates are raw values.
        self.modulation.kernel[...] = jnp.zeros_like(self.modulation.kernel[...])
        self.modulation.bias[...] = jnp.zeros_like(self.modulation.bias[...])

    def __call__(self, x, condition):
        value = x.astype(jnp.float32)
        value = value * jax.lax.rsqrt(jnp.mean(value ** 2, axis=-1, keepdims=True) + 1e-6)
        scale, shift, gate = jnp.split(self.modulation(condition)[:, None], 3, axis=-1)
        normalized = value * (1 + scale) + shift
        return normalized.astype(x.dtype), gate


class ActionExpert(nnx.Module):
    def __init__(self, config, *, rngs, dtype=jnp.float32):
        self.config = c = config
        self.attn_norm = AdaptiveRMSNorm(c.action_width, rngs=rngs, dtype=dtype)
        self.ffn_norm = AdaptiveRMSNorm(c.action_width, rngs=rngs, dtype=dtype)
        self.q = Linear(c.action_width, c.heads * c.head_dim, bias=False, rngs=rngs, dtype=dtype)
        self.k = Linear(c.action_width, c.kv_heads * c.head_dim, bias=False, rngs=rngs, dtype=dtype)
        self.v = Linear(c.action_width, c.kv_heads * c.head_dim, bias=False, rngs=rngs, dtype=dtype)
        self.out = Linear(c.heads * c.head_dim, c.action_width, bias=False, rngs=rngs, dtype=dtype)
        self.mlp = GatedMLP(c.action_width, c.action_mlp, rngs=rngs, dtype=dtype)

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


class JointBlock(nnx.Module):
    def __init__(self, config, *, rngs, dtype=jnp.float32):
        c = config
        self.vlm = Expert(c, c.vlm_width, c.vlm_mlp, rngs=rngs, dtype=dtype)
        self.action = ActionExpert(c, rngs=rngs, dtype=dtype)

    def __call__(self, prefix, suffix, positions, mask, condition):
        n = prefix.shape[1]
        pq, pk, pv = self.vlm.project(prefix, positions[:, :n])
        sq, sk, sv, gate = self.action.project(suffix, positions[:, n:], condition)
        q, k, v = (jnp.concatenate(pair, axis=1) for pair in ((pq, sq), (pk, sk), (pv, sv)))
        attended = attention(q, k, v, mask)
        prefix_out = self.vlm.finish(prefix, attended[:, :n])
        suffix_out = self.action.finish(suffix, attended[:, n:], gate, condition)
        return prefix_out, suffix_out

    def prefill(self, prefix, positions, mask):
        q, k, v = self.vlm.project(prefix, positions)
        return self.vlm.finish(prefix, attention(q, k, v, mask)), (k, v)

    def decode(self, suffix, positions, mask, cache, condition):
        q, k, v, gate = self.action.project(suffix, positions, condition)
        k = jnp.concatenate((cache[0], k), axis=1)
        v = jnp.concatenate((cache[1], v), axis=1)
        return self.action.finish(suffix, attention(q, k, v, mask), gate, condition)
