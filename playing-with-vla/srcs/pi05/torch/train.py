"""Explicit autograd, clipping, AdamW and EMA for a single native torch device."""

from dataclasses import dataclass
import math

import torch

from .model import flow_loss
from srcs.pi0.torch.runtime import seed_everything, to_device, compile_loss


@dataclass(frozen=True)
class TrainConfig:
    peak_lr: float = 2.5e-5
    final_lr: float = 2.5e-6
    warmup_steps: int = 1000
    total_steps: int = 30000
    weight_decay: float = 1e-10
    clip_norm: float = 1.0
    ema_decay: float = 0.99

    def __post_init__(self):
        if not 0 <= self.warmup_steps < self.total_steps:
            raise ValueError("Require 0 <= warmup_steps < total_steps")
        if not 0 <= self.ema_decay < 1 or self.clip_norm <= 0:
            raise ValueError("Invalid EMA decay or gradient clip norm")
        if self.peak_lr <= 0 or self.final_lr < 0 or self.weight_decay < 0:
            raise ValueError("Learning rates and weight decay must be nonnegative")


def learning_rate(step, config):
    c = config
    initial = c.peak_lr / (c.warmup_steps + 1)
    if step < c.warmup_steps:
        return initial + (c.peak_lr - initial) * step / c.warmup_steps
    progress = min(1.0, (step - c.warmup_steps) / (c.total_steps - c.warmup_steps))
    return c.final_lr + 0.5 * (c.peak_lr - c.final_lr) * (1 + math.cos(math.pi * progress))


def make_optimizer(model, config):
    return torch.optim.AdamW(model.parameters(), lr=learning_rate(0, config),
                             betas=(0.9, 0.95), eps=1e-8,
                             weight_decay=config.weight_decay, foreach=False)


def make_ema(model):
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}


def train_step(model, optimizer, ema, batch, config, step, *, loss_fn=flow_loss):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = loss_fn(model, batch)
    loss.backward()
    # JAX produces zeros for disconnected parameters. Torch normally uses None,
    # which would skip AdamW decay; explicit zeros preserve the NNX behavior.
    for parameter in model.parameters():
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm, foreach=False)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(step, config)
    optimizer.step()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            ema[name].mul_(config.ema_decay).add_(parameter, alpha=1 - config.ema_decay)
    return {"loss": loss.detach(), "grad_norm": norm.detach()}


def train(model, batches, config=TrainConfig(), *, seed=0, compiled=False, loss_fn=flow_loss):
    device = next(model.parameters()).device
    seed_everything(seed, device)
    optimizer = make_optimizer(model, config)
    ema = make_ema(model)
    loss_fn = compile_loss(loss_fn, device, compiled)
    batches = iter(batches)
    losses = []
    for step in range(config.total_steps):
        batch = to_device(next(batches), device)
        metrics = train_step(model, optimizer, ema, batch, config, step, loss_fn=loss_fn)
        losses.append(metrics["loss"])
        if step == 0 or (step + 1) % 100 == 0:
            print(f"step={step + 1} loss={metrics['loss'].item():.5f} lr={learning_rate(step, config):.3g}")
    # One final transfer; avoid synchronizing the accelerator on every step.
    history = torch.stack(losses).cpu().tolist()
    return {"optimizer": optimizer, "ema": ema, "step": config.total_steps}, history
