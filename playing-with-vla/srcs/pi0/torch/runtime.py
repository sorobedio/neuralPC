"""Native TorchTPU device setup; the same model also runs on CPU and CUDA."""

import torch


def select_device(name="auto"):
    if name == "auto":
        accelerator = torch.accelerator.current_accelerator()
        if accelerator is not None and accelerator.type in ("tpu", "cuda"):
            if torch.accelerator.is_available():
                return accelerator
        return torch.device("cpu")
    if name.startswith("tpu") and not hasattr(torch, "tpu"):
        raise RuntimeError("Install torch_tpu on a TPU host to register the native 'tpu' device")
    return torch.device(name)


def seed_everything(seed, device):
    torch.manual_seed(seed)
    if device.type == "tpu":
        torch.tpu.manual_seed_all(seed)


def to_device(batch, device):
    return {name: torch.as_tensor(value, device=device) for name, value in batch.items()}


def compile_loss(loss_fn, device, enabled=False):
    """Keep the raw model for state_dict; compile only the numerical loss call."""
    if not enabled:
        return loss_fn
    backend = "tpu" if device.type == "tpu" else "inductor"
    return torch.compile(loss_fn, backend=backend, dynamic=False, fullgraph=True)


def capture_rng(device):
    state = {"cpu": torch.get_rng_state(), "device_type": device.type}
    if device.type == "cuda":
        state["accelerator"] = torch.cuda.get_rng_state(device)
    elif device.type == "tpu":
        state["accelerator"] = torch.accelerator.random.get_rng_state(device)
    return state


def restore_rng(state, device):
    if state["device_type"] != device.type:
        raise ValueError("Exact RNG continuation requires the same device type")
    torch.set_rng_state(state["cpu"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["accelerator"].cpu(), device)
    elif device.type == "tpu":
        torch.tpu.set_rng_state(state["accelerator"].cpu(), device=device)
