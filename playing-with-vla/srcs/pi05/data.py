"""Pi0.5 state text and quantile normalization, matching the released OpenPI path."""

from dataclasses import dataclass
import warnings

import numpy as np


@dataclass
class QuantileNormalizer:
    q01: np.ndarray
    q99: np.ndarray

    def normalize(self, x):
        return (np.asarray(x, np.float32) - self.q01) / (self.q99 - self.q01 + 1e-6) * 2 - 1

    def unnormalize(self, x):
        return (np.asarray(x) + 1) / 2 * (self.q99 - self.q01 + 1e-6) + self.q01


def discretize_state(state):
    """OpenPI's exact bins, including out-of-range behavior (no silent clipping)."""
    state = np.asarray(state)
    if state.ndim != 1 or not np.isfinite(state).all():
        raise ValueError("Expected one finite normalized state vector")
    return np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1


def format_prompt(prompt, state):
    cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
    state_text = " ".join(map(str, discretize_state(state)))
    return f"Task: {cleaned}, State: {state_text};\nAction: "


def tokenize_prompt(prompt, state, processor, max_length=200):
    """Decimal state strings are SentencePiece text, not new embedding-table IDs."""
    if max_length < 1:
        raise ValueError("max_length must be positive")
    ids = processor.encode(format_prompt(prompt, state), add_bos=True)
    if len(ids) > max_length:
        warnings.warn("Prompt/state truncated; increase max_length or shorten the prompt", stacklevel=2)
    valid = np.arange(max_length) < min(len(ids), max_length)
    ids = ids[:max_length] + [0] * max(0, max_length - len(ids))
    return np.asarray(ids, np.int32), valid


def token_targets(sequences, length, bos_id, eos_id, pad_id=0):
    """Teacher-forcing inputs: BOS,y0,... ; labels: y0,...,EOS. Right padding."""
    if length < 1 or not sequences:
        raise ValueError("Need sequences and a positive target length")
    inputs = np.full((len(sequences), length), pad_id, np.int32)
    labels = np.full_like(inputs, pad_id)
    valid = np.zeros_like(inputs, bool)
    for i, sequence in enumerate(sequences):
        if len(sequence) + 1 > length:
            raise ValueError("Target plus EOS exceeds length; do not silently drop EOS")
        target = list(sequence) + [eos_id]
        labels[i, :len(target)] = target
        inputs[i, :len(target)] = [bos_id] + target[:-1]
        valid[i, :len(target)] = True
    return {"response_ids": inputs, "response_labels": labels, "response_mask": valid}
