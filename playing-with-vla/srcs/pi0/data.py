"""Array boundary for pi0. Dataset readers and robot environments stay outside."""

from dataclasses import dataclass
import warnings

import numpy as np


@dataclass
class Normalizer:
    """Per-coordinate statistics fitted on training data only."""
    mean: np.ndarray
    std: np.ndarray

    def normalize(self, x):
        return (np.asarray(x, np.float32) - self.mean) / (self.std + 1e-6)

    def unnormalize(self, x):
        return np.asarray(x) * (self.std + 1e-6) + self.mean


def pad_last_dimension(x, width):
    """Normalize real coordinates first, then zero-pad state/actions to D=32."""
    x = np.asarray(x, np.float32)
    if x.shape[-1] > width:
        raise ValueError("Input has more coordinates than action_dim")
    return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, width - x.shape[-1])])


def action_chunks(episode_actions, horizon):
    """One chunk per frame; repeat the final action at this episode's boundary."""
    actions = np.asarray(episode_actions, np.float32)
    if actions.ndim != 2 or not len(actions) or horizon < 1:
        raise ValueError("Expected a nonempty [time, coordinates] episode and positive horizon")
    indices = np.minimum(np.arange(len(actions))[:, None] + np.arange(horizon), len(actions) - 1)
    return actions[indices]


def tokenize_prompt(prompt, processor, max_length=48):
    """Pass a SentencePieceProcessor loaded from the PaliGemma tokenizer file."""
    cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
    ids = processor.encode(cleaned, add_bos=True) + processor.encode("\n")
    if len(ids) > max_length:
        warnings.warn("Prompt truncated to max_length", stacklevel=2)
    valid = np.arange(max_length) < min(len(ids), max_length)
    ids = ids[:max_length] + [0] * max(0, max_length - len(ids))
    return np.asarray(ids, np.int32), valid


def validate_batch(batch, config):
    """Host-side checks once at the data boundary, outside the compiled step."""
    c = config
    required = {"images", "image_mask", "token_ids", "token_mask", "state", "actions"}
    if required - batch.keys():
        raise ValueError(f"Missing arrays: {required - batch.keys()}")
    arrays = {name: np.asarray(batch[name]) for name in required}
    images, ids = arrays["images"], arrays["token_ids"]
    if images.ndim != 5 or images.shape[2:] != (c.image_size, c.image_size, 3):
        raise ValueError("images must be [B, cameras, image_size, image_size, 3]")
    b, cameras = images.shape[:2]
    if not b or not cameras or ids.ndim != 2 or not 0 < ids.shape[1] <= c.max_text_tokens:
        raise ValueError("Empty batch/cameras or invalid text length")
    shapes = {"image_mask": (b, cameras), "token_ids": (b, ids.shape[1]),
              "token_mask": (b, ids.shape[1]), "state": (b, c.action_dim),
              "actions": (b, c.horizon, c.action_dim)}
    for name, shape in shapes.items():
        if arrays[name].shape != shape:
            raise ValueError(f"{name}: expected {shape}, got {arrays[name].shape}")
    if any(arrays[name].dtype != np.bool_ for name in ("image_mask", "token_mask")):
        raise ValueError("Masks must be boolean")
    if not np.issubdtype(ids.dtype, np.integer) or np.any((ids < 0) | (ids >= c.vocab_size)):
        raise ValueError("Token IDs must be integers in the vocabulary")
    for name in ("images", "state", "actions"):
        if not np.issubdtype(arrays[name].dtype, np.floating) or not np.isfinite(arrays[name]).all():
            raise ValueError(f"{name} must contain finite floating-point values")
    if np.max(np.abs(images)) > 1.0001:
        raise ValueError("Convert RGB images to float32 in [-1,1] before training")


def synthetic_batch(config, batch_size=2, cameras=2, seed=0):
    """Shape/gradient demonstration only: random observations and action labels."""
    c = config
    rng = np.random.default_rng(seed)
    return {
        "images": rng.uniform(-1, 1, (batch_size, cameras, c.image_size, c.image_size, 3)).astype(np.float32),
        "image_mask": np.ones((batch_size, cameras), bool),
        "token_ids": rng.integers(0, c.vocab_size, (batch_size, c.max_text_tokens), dtype=np.int32),
        "token_mask": np.ones((batch_size, c.max_text_tokens), bool),
        "state": rng.normal(size=(batch_size, c.action_dim)).astype(np.float32),
        "actions": rng.normal(size=(batch_size, c.horizon, c.action_dim)).astype(np.float32),
    }


def minibatches(arrays, batch_size, seed=0):
    """Shuffle every epoch and drop incomplete batches to keep JIT shapes fixed."""
    n = len(arrays["actions"])
    if batch_size < 1 or n < batch_size:
        raise ValueError("Need at least batch_size examples")
    if any(len(x) != n for x in arrays.values()):
        raise ValueError("All arrays must have the same first dimension")
    rng = np.random.default_rng(seed)
    while True:
        indices = rng.permutation(n)
        for start in range(0, n - batch_size + 1, batch_size):
            selection = indices[start:start + batch_size]
            yield {name: x[selection] for name, x in arrays.items()}
