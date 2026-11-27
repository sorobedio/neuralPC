"""A small training loop: fresh flow targets, autodiff, clipping, AdamW, EMA."""

from dataclasses import dataclass

from flax import nnx
import jax
import jax.numpy as jnp
import optax

from .model import flow_loss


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


def make_optimizer(config):
    c = config
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=c.peak_lr / (c.warmup_steps + 1), peak_value=c.peak_lr,
        warmup_steps=c.warmup_steps, decay_steps=c.total_steps, end_value=c.final_lr,
    )
    tx = optax.chain(optax.clip_by_global_norm(c.clip_norm),
                     optax.adamw(schedule, b1=0.9, b2=0.95, eps=1e-8, weight_decay=c.weight_decay))
    return tx, schedule


def make_train_step(tx, ema_decay=0.99, loss_fn=flow_loss):
    """Optax owns optimizer state; NNX owns model parameters. No hidden RNG."""
    @nnx.jit
    def train_step(model, opt_state, ema, batch, key):
        loss, grads = nnx.value_and_grad(loss_fn)(model, batch, key)
        params = nnx.state(model, nnx.Param)
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        nnx.update(model, params)
        ema = jax.tree.map(lambda old, new: ema_decay * old + (1 - ema_decay) * new, ema, params)
        metrics = {"loss": loss, "grad_norm": optax.tree.norm(grads)}
        return opt_state, ema, metrics
    return train_step


def train(model, batches, config=TrainConfig(), *, seed=0, loss_fn=flow_loss):
    """Consume exactly total_steps batches. Finite iterators fail if exhausted."""
    tx, schedule = make_optimizer(config)
    params = nnx.state(model, nnx.Param)
    opt_state, ema = tx.init(params), params
    step_fn = make_train_step(tx, config.ema_decay, loss_fn)
    key = jax.random.PRNGKey(seed)
    batches = iter(batches)
    history = []
    for step in range(config.total_steps):
        key, step_key = jax.random.split(key)
        batch = jax.tree.map(jnp.asarray, next(batches))
        opt_state, ema, metrics = step_fn(model, opt_state, ema, batch, step_key)
        history.append(float(metrics["loss"]))
        if step == 0 or (step + 1) % 100 == 0:
            print(f"step={step + 1} loss={history[-1]:.5f} lr={float(schedule(step)):.3g}")
    # Keep both the trained model and EMA: callers explicitly choose evaluation weights.
    return {"opt_state": opt_state, "ema": ema, "key": key, "step": config.total_steps}, history
