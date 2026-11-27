# Adapted from Physical Intelligence OpenPI under Apache-2.0.
# Modified: standalone NNX modules, explicit masks and a fixed-step sampler.
"""Original pi0: SigLIP + Gemma + continuous state/action expert."""

from flax import nnx
import jax
import jax.numpy as jnp

from .modules import Linear, RMSNorm, JointBlock, attention_mask, time_embedding
from .vision import VisionEncoder


class Pi0(nnx.Module):
    def __init__(self, config, *, rngs, dtype=jnp.float32):
        self.config = c = config
        self.dtype = dtype
        self.vision = VisionEncoder(c, dtype=dtype, rngs=rngs)
        self.embedding = nnx.Param(
            jax.random.normal(rngs.params(), (c.vocab_size, c.vlm_width), dtype=jnp.float32) * 0.01
        )
        self.blocks = nnx.List([JointBlock(c, dtype=dtype, rngs=rngs) for _ in range(c.depth)])
        self.vlm_norm, self.action_norm = RMSNorm(c.vlm_width), RMSNorm(c.action_width)
        # OpenPI's robotics projections compute in float32, including under bf16.
        self.state_proj = Linear(c.action_dim, c.action_width, rngs=rngs)
        self.action_in = Linear(c.action_dim, c.action_width, rngs=rngs)
        self.time_in = Linear(2 * c.action_width, c.action_width, rngs=rngs)
        self.time_out = Linear(c.action_width, c.action_width, rngs=rngs)
        self.action_out = Linear(c.action_width, c.action_dim, rngs=rngs)

    def embed_prefix(self, observation):
        c = self.config
        # Missing cameras are zero-filled and masked. Camera order is fixed by the caller.
        images = jnp.where(observation["image_mask"][:, :, None, None, None], observation["images"], 0)
        image_tokens = self.vision(images)
        image_mask = jnp.repeat(observation["image_mask"], c.patches, axis=1)
        ids = jnp.where(observation["token_mask"], observation["token_ids"], 0)
        text_tokens = (self.embedding[...][ids] * c.vlm_width ** 0.5).astype(self.dtype)
        tokens = jnp.concatenate((image_tokens, text_tokens), axis=1)
        valid = jnp.concatenate((image_mask, observation["token_mask"]), axis=1)
        return tokens, valid

    def embed_suffix(self, state, noisy_actions, time):
        c = self.config
        state_token = self.state_proj(state)[:, None]
        actions = self.action_in(noisy_actions)
        time_tokens = jnp.broadcast_to(time_embedding(time, c.action_width)[:, None], actions.shape)
        action_time = jnp.concatenate((actions, time_tokens), axis=-1)
        actions = self.time_in(action_time)
        actions = jax.nn.silu(actions)
        actions = self.time_out(actions)
        return jnp.concatenate((state_token, actions), axis=1).astype(self.dtype)

    def __call__(self, observation, noisy_actions, time):
        """Predict dx/dt in OpenPI time: t=1 is noise, t=0 is clean action."""
        prefix, prefix_valid = self.embed_prefix(observation)
        suffix = self.embed_suffix(observation["state"], noisy_actions, time)
        valid = jnp.concatenate((prefix_valid, jnp.ones(suffix.shape[:2], dtype=bool)), axis=1)
        groups = jnp.concatenate((jnp.zeros(prefix.shape[1], dtype=jnp.int32),
                                  jnp.ones(1, dtype=jnp.int32),
                                  jnp.full(self.config.horizon, 2, dtype=jnp.int32)))
        mask = attention_mask(valid, groups)
        positions = jnp.cumsum(valid, axis=1) - 1
        for block in self.blocks:
            prefix, suffix = block(prefix, suffix, positions, mask)
        # A language head/final VLM output is not needed for an action-only loss.
        return self.action_out(self.action_norm(suffix[:, 1:]))

    def prefill(self, observation):
        """Cache image/text keys and values once, one pair per transformer layer."""
        prefix, valid = self.embed_prefix(observation)
        mask = attention_mask(valid, jnp.zeros(prefix.shape[1], dtype=jnp.int32))
        positions = jnp.cumsum(valid, axis=1) - 1
        cache = []
        for block in self.blocks:
            prefix, kv = block.prefill(prefix, positions, mask)
            cache.append(kv)
        return tuple(cache), valid

    def decode(self, observation, noisy_actions, time, cache, prefix_valid):
        suffix = self.embed_suffix(observation["state"], noisy_actions, time)
        valid = jnp.ones(suffix.shape[:2], dtype=bool)
        groups = jnp.concatenate((jnp.ones(1, dtype=jnp.int32),
                                  jnp.full(self.config.horizon, 2, dtype=jnp.int32)))
        prefix_mask = jnp.broadcast_to(prefix_valid[:, None], (*suffix.shape[:2], prefix_valid.shape[1]))
        mask = jnp.concatenate((prefix_mask, attention_mask(valid, groups)), axis=-1)
        positions = jnp.sum(prefix_valid, axis=1)[:, None] + jnp.arange(suffix.shape[1])[None]
        for block, kv in zip(self.blocks, cache):
            suffix = block.decode(suffix, positions, mask, kv)
        return self.action_out(self.action_norm(suffix[:, 1:]))


def flow_inputs(actions, noise, time):
    """Linear interpolation and its derivative with respect to OpenPI time t."""
    t = time[:, None, None]
    return (1 - t) * actions + t * noise, noise - actions


def sample_training_time(key, batch_size):
    # If U is uniform, U**(1/1.5) is exactly Beta(1.5, 1).
    # Inverse CDF avoids a general-purpose gamma sampler and is easy to port.
    uniform = jax.random.uniform(key, (batch_size,), dtype=jnp.float32)
    return 0.001 + 0.999 * uniform ** (1 / 1.5)


def flow_loss(model, batch, key, noise=None, time=None):
    """Mean over B,H,D, including zero-padded action coordinates, as in OpenPI."""
    actions = batch["actions"].astype(jnp.float32)
    noise_key, time_key = jax.random.split(key)
    if noise is None:
        noise = jax.random.normal(noise_key, actions.shape, dtype=jnp.float32)
    if time is None:
        time = sample_training_time(time_key, actions.shape[0])
    noisy, target = flow_inputs(actions, noise, time)
    prediction = model(batch, noisy, time)
    return jnp.mean((prediction.astype(jnp.float32) - target.astype(jnp.float32)) ** 2)


def sample_actions(model, observation, key, *, num_steps=10, noise=None, use_cache=True):
    """Euler integration from noise to actions; no environment or robot calls."""
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    c = model.config
    b = observation["state"].shape[0]
    if noise is None:
        x = jax.random.normal(key, (b, c.horizon, c.action_dim), dtype=jnp.float32)
    else:
        x = noise.astype(jnp.float32)
    if use_cache:
        cache, valid = model.prefill(observation)

    def step(i, x):
        time = jnp.full((b,), 1 - i / num_steps, dtype=jnp.float32)
        if use_cache:
            velocity = model.decode(observation, x, time, cache, valid)
        else:
            velocity = model(observation, x, time)
        return x - velocity / num_steps

    return jax.lax.fori_loop(0, num_steps, step, x)
