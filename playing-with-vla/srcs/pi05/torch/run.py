"""Train and sample original pi05 using native TorchTPU, CUDA, or CPU."""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..config import Config
from srcs.pi0.data import synthetic_batch, validate_batch, minibatches
from .model import Pi05, sample_actions
from srcs.pi0.torch.runtime import select_device, seed_everything, to_device
from .train import TrainConfig, train
from srcs.pi0.torch.checkpoint import save_checkpoint, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, tpu, cuda, or cpu")
    parser.add_argument("--compile", action="store_true", help="Compile the loss/forward with the device backend")
    parser.add_argument("--bf16", action="store_true", help="BF16 transformer compute, FP32 parameters/reductions")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/pi05_torch"))
    args = parser.parse_args()
    device = select_device(args.device)
    seed_everything(args.seed, device)
    config = Config() if args.full else Config.tiny()
    if args.data:
        with np.load(args.data, allow_pickle=False) as data:
            arrays = dict(data)
    else:
        arrays = synthetic_batch(config, batch_size=max(8, args.batch_size), seed=args.seed)
    validate_batch(arrays, config)
    model = Pi05(config, dtype=torch.bfloat16 if args.bf16 else torch.float32).to(device)
    if args.weights:
        load_checkpoint(args.weights, model)
    training = TrainConfig(total_steps=args.steps, warmup_steps=min(1000, args.steps // 10))
    batches = minibatches(arrays, args.batch_size, args.seed)
    state, history = train(model, batches, training, seed=args.seed, compiled=args.compile)
    save_checkpoint(args.output / "training.pt", model, state, training)
    save_checkpoint(args.output / "weights.pt", model)
    model.load_state_dict(state["ema"])
    model.eval()
    save_checkpoint(args.output / "ema_weights.pt", model)
    actions = sample_actions(model, to_device(next(batches), device))
    np.save(args.output / "sampled_actions.npy", actions.cpu().numpy())
    print(f"device={device}; final loss={history[-1]:.5f}; saved to {args.output}")


if __name__ == "__main__":
    main()
