"""Paper-level discrete prediction, reusing the same vision/VLM parameters.

The public OpenPI action-policy forward only computes the flow branch.
These explicit teaching helpers add teacher forcing, CE and greedy decoding.
"""

import jax
import jax.numpy as jnp

from srcs.pi0.jax.modules import attention_mask
from .model import flow_loss


def token_logits(model, observation, response_ids, response_mask):
    prefix, prefix_valid = model.embed_prefix(observation)
    ids = jnp.where(response_mask, response_ids, 0)
    response = (model.embedding[...][ids] * model.config.vlm_width ** 0.5).astype(model.dtype)
    x = jnp.concatenate((prefix, response), axis=1)
    valid = jnp.concatenate((prefix_valid, response_mask), axis=1)
    groups = jnp.concatenate((jnp.zeros(prefix.shape[1], jnp.int32),
                              1 + jnp.arange(response_ids.shape[1], dtype=jnp.int32)))
    mask = attention_mask(valid, groups)
    positions = jnp.cumsum(valid, axis=1) - 1
    for block in model.blocks:
        x, _ = block.prefill(x, positions, mask)
    x = model.vlm_norm(x[:, prefix.shape[1]:])
    # Tied language head: the same table used for token input embeddings.
    return x.astype(jnp.float32) @ model.embedding[...].T


def token_loss(model, batch, key=None):
    logits = token_logits(model, batch, batch["response_ids"], batch["response_mask"])
    labels = jnp.where(batch["response_mask"], batch["response_labels"], 0)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(log_probs, labels[..., None], axis=-1)[..., 0]
    valid = batch["response_mask"].astype(jnp.float32)
    return jnp.sum(nll * valid) / jnp.maximum(jnp.sum(valid), 1)


def joint_loss(model, batch, key, alpha=10.0, noise=None, time=None):
    """CE + alpha*flow. Separate passes prevent discrete-action target leakage."""
    ce = token_loss(model, batch)
    if alpha == 0:
        return ce  # Discrete pretraining need not supply continuous actions.
    return ce + alpha * flow_loss(model, batch, key, noise, time)


def generate_tokens(model, observation, *, length, bos_id, eos_id, pad_id=0):
    """Fixed-length greedy decoder; includes EOS and masks everything after it."""
    if length < 1:
        raise ValueError("length must be positive")
    b = observation["token_ids"].shape[0]
    inputs = jnp.full((b, length), pad_id, jnp.int32).at[:, 0].set(bos_id)
    outputs = jnp.full_like(inputs, pad_id)
    output_mask = jnp.zeros((b, length), bool)
    finished = jnp.zeros((b,), bool)
    for i in range(length):
        visible = jnp.broadcast_to(jnp.arange(length) <= i, inputs.shape)
        logits = token_logits(model, observation, inputs, visible)
        token = jnp.argmax(logits[:, i], axis=-1).astype(jnp.int32)
        token = jnp.where(finished, pad_id, token)
        outputs = outputs.at[:, i].set(token)
        output_mask = output_mask.at[:, i].set(~finished)
        finished = finished | (token == eos_id)
        if i + 1 < length:
            inputs = inputs.at[:, i + 1].set(token)
    return outputs, output_mask
