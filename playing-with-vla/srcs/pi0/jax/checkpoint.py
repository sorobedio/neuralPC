"""Small, pickle-free local checkpoints. Restore against an explicit template."""

from dataclasses import asdict
import json
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np


def save_checkpoint(path, model, training=None):
    """Save weights and optionally optimizer/EMA/RNG state. Float32 parameters."""
    payload = {"params": nnx.state(model, nnx.Param)}
    if training is not None:
        payload["training"] = training
    leaves, _ = jax.tree.flatten(payload)
    arrays = {f"array_{i}": np.asarray(x) for i, x in enumerate(leaves)}
    arrays["config"] = np.asarray(json.dumps(asdict(model.config), sort_keys=True))
    paths = [jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_flatten_with_path(payload)[0]]
    arrays["paths"] = np.asarray(json.dumps(paths))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    temporary.replace(path)


def load_checkpoint(path, model, training_template=None):
    """A training template must have the same optimizer and state structure."""
    payload = {"params": nnx.state(model, nnx.Param)}
    if training_template is not None:
        payload["training"] = training_template
    leaves, structure = jax.tree.flatten(payload)
    paths = [jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_flatten_with_path(payload)[0]]
    with np.load(path, allow_pickle=False) as saved:
        if json.loads(str(saved["config"])) != asdict(model.config):
            raise ValueError("Checkpoint architecture does not match model.config")
        if json.loads(str(saved["paths"])) != paths:
            raise ValueError("Checkpoint state structure differs from the restore template")
        restored = []
        for i, template in enumerate(leaves):
            array = saved[f"array_{i}"]
            if array.shape != np.shape(template):
                raise ValueError(f"Checkpoint shape mismatch at {paths[i]}")
            restored.append(jnp.asarray(array, dtype=jnp.asarray(template).dtype))
    payload = jax.tree.unflatten(structure, restored)
    nnx.update(model, payload["params"])
    return payload.get("training")
