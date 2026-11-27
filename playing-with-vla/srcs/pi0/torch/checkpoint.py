"""Explicit model, optimizer, EMA and device RNG checkpoints."""

from dataclasses import asdict
from pathlib import Path

import torch

from .runtime import capture_rng, restore_rng


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return value


def save_checkpoint(path, model, training=None, train_config=None):
    payload = {"config": asdict(model.config), "model": cpu_tree(model.state_dict())}
    if training is not None:
        if train_config is None:
            raise ValueError("Training checkpoints require the original schedule configuration")
        device = next(model.parameters()).device
        payload["training"] = {
            "optimizer": cpu_tree(training["optimizer"].state_dict()),
            "ema": cpu_tree(training["ema"]), "step": training["step"],
            "rng": capture_rng(device), "config": asdict(train_config),
            "compute_dtype": str(model.dtype),
        }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, model, optimizer=None, train_config=None):
    # Restricted loading: only tensors, containers and simple metadata are saved.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["config"] != asdict(model.config):
        raise ValueError("Checkpoint architecture does not match model.config")
    current, saved = model.state_dict(), payload["model"]
    if current.keys() != saved.keys() or any(current[k].shape != saved[k].shape for k in current):
        raise ValueError("Checkpoint parameter names or shapes differ")
    state = payload.get("training")
    device = next(model.parameters()).device
    if optimizer is not None:
        if state is None or train_config is None or state["config"] != asdict(train_config):
            raise ValueError("Resume requires matching training configuration and optimizer state")
        if state["compute_dtype"] != str(model.dtype) or state["rng"]["device_type"] != device.type:
            raise ValueError("Exact resume requires the same compute dtype and device type")
    model.load_state_dict(saved)
    if optimizer is None:
        return None
    optimizer.load_state_dict(state["optimizer"])
    ema = {name: value.to(device) for name, value in state["ema"].items()}
    restore_rng(state["rng"], device)
    return {"optimizer": optimizer, "ema": ema, "step": state["step"]}
