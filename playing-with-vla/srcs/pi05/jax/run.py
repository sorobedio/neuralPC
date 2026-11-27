"""Run a small demonstration or train on a prepared NPZ file."""

import argparse
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from ..config import Config
from srcs.pi0.data import synthetic_batch, validate_batch, minibatches
from .model import Pi05, sample_actions
from .train import TrainConfig, train
from srcs.pi0.jax.checkpoint import save_checkpoint, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="NPZ containing normalized model-ready arrays")
    parser.add_argument("--full", action="store_true", help="Allocate the full ~3.3B model; default is tiny")
    parser.add_argument("--weights", type=Path, help="Weights-only checkpoint in this implementation's format")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("outputs/pi05"))
    args = parser.parse_args()
    config = Config() if args.full else Config.tiny()
    if args.data:
        with np.load(args.data, allow_pickle=False) as data:
            arrays = dict(data)
    else:
        arrays = synthetic_batch(config, batch_size=max(8, args.batch_size), seed=args.seed)
    validate_batch(arrays, config)
    model = Pi05(config, rngs=nnx.Rngs(args.seed), dtype=jnp.bfloat16 if args.bf16 else jnp.float32)
    if args.weights:
        load_checkpoint(args.weights, model)
    training = TrainConfig(total_steps=args.steps, warmup_steps=min(1000, args.steps // 10))
    batches = minibatches(arrays, args.batch_size, args.seed)
    state, history = train(model, batches, training, seed=args.seed)
    save_checkpoint(args.output / "training.npz", model, state)
    save_checkpoint(args.output / "weights.npz", model)
    nnx.update(model, state["ema"])
    save_checkpoint(args.output / "ema_weights.npz", model)
    observation = jax.tree.map(jnp.asarray, next(batches))
    actions = sample_actions(model, observation, jax.random.PRNGKey(args.seed + 1))
    np.save(args.output / "sampled_actions.npy", np.asarray(actions))
    print(f"Wrote checkpoints and actions to {args.output}; final training loss={history[-1]:.5f}")


if __name__ == "__main__":
    main()
