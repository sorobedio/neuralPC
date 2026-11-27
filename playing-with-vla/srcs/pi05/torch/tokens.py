"""Discrete prediction helpers for the paper's token and combined objectives."""

import torch
from torch.nn import functional as F

from srcs.pi0.torch.modules import attention_mask
from .model import flow_loss


def token_logits(model, observation, response_ids, response_mask):
    prefix, prefix_valid = model.embed_prefix(observation)
    ids = torch.where(response_mask, response_ids, 0)
    response = (model.embedding[ids] * model.config.vlm_width ** 0.5).to(model.dtype)
    x = torch.cat((prefix, response), dim=1)
    valid = torch.cat((prefix_valid, response_mask), dim=1)
    groups = torch.cat((torch.zeros(prefix.shape[1], dtype=torch.long, device=x.device),
                        1 + torch.arange(response_ids.shape[1], device=x.device)))
    mask = attention_mask(valid, groups)
    positions = torch.cumsum(valid, dim=1) - 1
    for block in model.blocks:
        x, _ = block.prefill(x, positions, mask)
    x = model.vlm_norm(x[:, prefix.shape[1]:])
    return x.float() @ model.embedding.T


def token_loss(model, batch):
    logits = token_logits(model, batch, batch["response_ids"], batch["response_mask"])
    labels = torch.where(batch["response_mask"], batch["response_labels"], 0).long()
    nll = -F.log_softmax(logits, dim=-1).gather(-1, labels[..., None])[..., 0]
    valid = batch["response_mask"].float()
    return (nll * valid).sum() / valid.sum().clamp_min(1)


def joint_loss(model, batch, alpha=10.0, noise=None, time=None):
    """CE + alpha*flow. Separate passes prevent discrete-action target leakage."""
    ce = token_loss(model, batch)
    if alpha == 0:
        return ce
    return ce + alpha * flow_loss(model, batch, noise, time)


@torch.no_grad()
def generate_tokens(model, observation, *, length, bos_id, eos_id, pad_id=0):
    """Fixed-length greedy decoder; includes EOS and masks everything after it."""
    if length < 1:
        raise ValueError("length must be positive")
    b = observation["token_ids"].shape[0]
    device = observation["token_ids"].device
    inputs = torch.full((b, length), pad_id, dtype=torch.long, device=device)
    inputs[:, 0] = bos_id
    outputs = torch.full_like(inputs, pad_id)
    output_mask = torch.zeros_like(inputs, dtype=torch.bool)
    finished = torch.zeros(b, dtype=torch.bool, device=device)
    for i in range(length):
        visible = (torch.arange(length, device=device) <= i).expand(b, -1)
        logits = token_logits(model, observation, inputs, visible)
        token = logits[:, i].argmax(dim=-1)
        token = torch.where(finished, pad_id, token)
        outputs[:, i] = token
        output_mask[:, i] = ~finished
        finished = finished | (token == eos_id)
        if i + 1 < length:
            inputs[:, i + 1] = token
    return outputs, output_mask
