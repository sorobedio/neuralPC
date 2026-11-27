# Adapted from Physical Intelligence OpenPI under Apache-2.0.
# Modified: standalone PyTorch modules, explicit masks and a fixed-step sampler.
"""Original pi0: SigLIP + Gemma + continuous state/action expert."""

import torch
from torch import nn
from torch.nn import functional as F

from .modules import Linear, RMSNorm, JointBlock, attention_mask, time_embedding
from .vision import VisionEncoder


class Pi0(nn.Module):
    def __init__(self, config, *, dtype=torch.float32):
        super().__init__()
        self.config = c = config
        self.dtype = dtype
        self.vision = VisionEncoder(c, dtype=dtype)
        self.embedding = nn.Parameter(
            torch.randn(c.vocab_size, c.vlm_width, dtype=torch.float32) * 0.01
        )
        self.blocks = nn.ModuleList([JointBlock(c, dtype=dtype) for _ in range(c.depth)])
        self.vlm_norm, self.action_norm = RMSNorm(c.vlm_width), RMSNorm(c.action_width)
        # OpenPI's robotics projections compute in float32, including under bf16.
        self.state_proj = Linear(c.action_dim, c.action_width)
        self.action_in = Linear(c.action_dim, c.action_width)
        self.time_in = Linear(2 * c.action_width, c.action_width)
        self.time_out = Linear(c.action_width, c.action_width)
        self.action_out = Linear(c.action_width, c.action_dim)

    def embed_prefix(self, observation):
        c = self.config
        # Missing cameras are zero-filled and masked. Camera order is fixed by the caller.
        images = torch.where(observation["image_mask"][:, :, None, None, None], observation["images"], 0)
        image_tokens = self.vision(images)
        image_mask = torch.repeat_interleave(observation["image_mask"], c.patches, dim=1)
        ids = torch.where(observation["token_mask"], observation["token_ids"], 0)
        text_tokens = (self.embedding[ids] * c.vlm_width ** 0.5).to(self.dtype)
        tokens = torch.cat((image_tokens, text_tokens), dim=1)
        valid = torch.cat((image_mask, observation["token_mask"]), dim=1)
        return tokens, valid

    def embed_suffix(self, state, noisy_actions, time):
        c = self.config
        state_token = self.state_proj(state)[:, None]
        actions = self.action_in(noisy_actions)
        time_tokens = torch.broadcast_to(time_embedding(time, c.action_width)[:, None], actions.shape)
        action_time = torch.cat((actions, time_tokens), dim=-1)
        actions = self.time_in(action_time)
        actions = F.silu(actions)
        actions = self.time_out(actions)
        return torch.cat((state_token, actions), dim=1).to(self.dtype)

    def forward(self, observation, noisy_actions, time):
        """Predict dx/dt in OpenPI time: t=1 is noise, t=0 is clean action."""
        prefix, prefix_valid = self.embed_prefix(observation)
        suffix = self.embed_suffix(observation["state"], noisy_actions, time)
        valid = torch.cat((prefix_valid, torch.ones(suffix.shape[:2], dtype=torch.bool, device=suffix.device)), dim=1)
        groups = torch.cat((torch.zeros(prefix.shape[1], dtype=torch.int64, device=prefix.device),
                                  torch.ones(1, dtype=torch.int64, device=prefix.device),
                                  torch.full((self.config.horizon,), 2, dtype=torch.int64, device=prefix.device)))
        mask = attention_mask(valid, groups)
        positions = torch.cumsum(valid, dim=1) - 1
        for block in self.blocks:
            prefix, suffix = block(prefix, suffix, positions, mask)
        # A language head/final VLM output is not needed for an action-only loss.
        return self.action_out(self.action_norm(suffix[:, 1:]))

    def prefill(self, observation):
        """Cache image/text keys and values once, one pair per transformer layer."""
        prefix, valid = self.embed_prefix(observation)
        mask = attention_mask(valid, torch.zeros(prefix.shape[1], dtype=torch.int64, device=prefix.device))
        positions = torch.cumsum(valid, dim=1) - 1
        cache = []
        for block in self.blocks:
            prefix, kv = block.prefill(prefix, positions, mask)
            cache.append(kv)
        return tuple(cache), valid

    def decode(self, observation, noisy_actions, time, cache, prefix_valid):
        suffix = self.embed_suffix(observation["state"], noisy_actions, time)
        valid = torch.ones(suffix.shape[:2], dtype=torch.bool, device=suffix.device)
        groups = torch.cat((torch.ones(1, dtype=torch.int64, device=suffix.device),
                                  torch.full((self.config.horizon,), 2, dtype=torch.int64, device=suffix.device)))
        prefix_mask = torch.broadcast_to(prefix_valid[:, None], (*suffix.shape[:2], prefix_valid.shape[1]))
        mask = torch.cat((prefix_mask, attention_mask(valid, groups)), dim=-1)
        positions = torch.sum(prefix_valid, dim=1)[:, None] + torch.arange(suffix.shape[1], device=suffix.device)[None]
        if len(cache) != len(self.blocks):
            raise ValueError("Expected one cache entry per joint layer")
        for block, kv in zip(self.blocks, cache):
            suffix = block.decode(suffix, positions, mask, kv)
        return self.action_out(self.action_norm(suffix[:, 1:]))


def flow_inputs(actions, noise, time):
    """Linear interpolation and its derivative with respect to OpenPI time t."""
    t = time[:, None, None]
    return (1 - t) * actions + t * noise, noise - actions


def sample_training_time(batch_size, device):
    uniform = torch.rand(batch_size, dtype=torch.float32, device=device)
    return 0.001 + 0.999 * uniform ** (1 / 1.5)


def flow_loss(model, batch, noise=None, time=None):
    """Mean over B,H,D, including padded action coordinates, as in OpenPI."""
    actions = batch["actions"].float()
    if noise is None:
        noise = torch.randn_like(actions)
    if time is None:
        time = sample_training_time(actions.shape[0], actions.device)
    noisy, target = flow_inputs(actions, noise, time)
    prediction = model(batch, noisy, time)
    return ((prediction.float() - target.float()) ** 2).mean()


@torch.no_grad()
def sample_actions(model, observation, *, num_steps=10, noise=None, use_cache=True):
    """Euler integration from noise to actions; caches belong to these weights."""
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    c = model.config
    b = observation["state"].shape[0]
    device = observation["state"].device
    if noise is None:
        x = torch.randn(b, c.horizon, c.action_dim, device=device, dtype=torch.float32)
    else:
        x = noise.to(device=device, dtype=torch.float32)
    if use_cache:
        cache, valid = model.prefill(observation)
    for i in range(num_steps):
        # Evaluate the clock in float32, as in the JAX loop (not Python float64).
        time = 1 - torch.full((b,), i, device=device, dtype=torch.float32) / num_steps
        if use_cache:
            velocity = model.decode(observation, x, time, cache, valid)
        else:
            velocity = model(observation, x, time)
        x = x - velocity / num_steps
    return x
