# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Playing with VLA from paper to code
# ### π₀.₅ — JAX / Flax NNX
#
# This lesson builds π₀.₅ and explains each change from π₀ beside its code.
# It follows [the π₀.₅ paper](https://arxiv.org/abs/2504.16054), especially
# Section IV and Appendix E, and [OpenPI](https://github.com/Physical-Intelligence/openpi/tree/main).
#
# | Component | π₀ | π₀.₅ |
# |---|---|---|
# | Robot state | One continuous action-expert token | Discretized state written into the text prefix |
# | Flow time | Concatenated with each action embedding | Separate time MLP conditions adaptive RMSNorm |
# | Action residuals | Ordinary addition | Learned time-dependent gates multiply each update |
# | Final action norm | Ordinary RMSNorm | Adaptive RMSNorm; its gate output is unused |
# | Released policy mask | Prefix / state / actions | Prefix including state / actions |
# | OpenPI default text capacity | 48 | 200 |
# | Paper training | Flow-based action learning | Discrete pretraining, then token + flow post-training |
#
# The SigLIP encoder, Gemma VLM, shared attention, action horizon, and velocity
# objective remain. Full dimensions follow OpenPI: VLM width 2048, action width
# 1024, 18 joint layers, 8 query heads, one KV head, head width 256, and 50 actions.
# Appendix E's head-count entry says 18; the executable OpenPI configuration uses 8.
#
# ![Pi0.5 architecture](figures/pi05_architecture.svg)
#
# Sections 1–12 implement the released **low-level flow policy**. Sections 13–14
# add explicit teaching implementations of the paper's token objective and
# hierarchical inference. OpenPI's released `pi05` policy path does not itself
# implement that full pretraining recipe. The examples use small random weights
# and synthetic data; the paper's learned behavior requires trained weights/data.
#
# Every neural module is defined inline, including the unchanged basic layers.
# The modular version is in `srcs/pi05/jax/`, sharing unchanged primitives
# with `srcs/pi0/jax/`. The notebook is built by `tools/build_pi05_notebooks.py`.

# %% [markdown]
# ## 1. Setup and notation
#
# Install the packages in `requirements-nnx.txt`, then run all cells in order.
# The implementation uses `nnx.Module`, `nnx.Param`, `nnx.List`, `nnx.jit` and
# `nnx.value_and_grad`. There is no Linen bridge or Hugging Face model wrapper.
#
# | Symbol | Meaning | Full π₀.₅ value |
# |---|---|---|
# | $B$ | batch size | chosen by the training job |
# | $C$ | camera slots in a fixed order | typically 2 or 3 |
# | $P$ | patches per image | $(224/14)^2=256$ |
# | $L$ | padded text length | at most 200 in OpenPI's default |
# | $H$ | action horizon | 50 |
# | $D$ | padded state/action dimension | 32 |
# | $d_v,d_a$ | VLM / action hidden widths | 2048 / 1024 |
# | $n_q,n_{kv},d_h$ | query heads / KV heads / head size | 8 / 1 / 256 |
#
# **Two clocks:** a robot frame indexes a demonstration. The scalar $t$ in our
# code is instead the flow interpolation time; it is not the robot frame index.

# %%
from dataclasses import dataclass, replace, asdict
from pathlib import Path
import json
import tempfile
import warnings

from flax import nnx
import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

print("JAX", jax.__version__, "Flax", flax.__version__, "Optax", optax.__version__)
print("Devices:", jax.devices())

# %%
@dataclass(frozen=True)
class Config:
    image_size: int = 224
    patch_size: int = 14
    vision_width: int = 1152
    vision_depth: int = 27
    vision_mlp: int = 4304
    vision_heads: int = 16
    vocab_size: int = 257152
    max_text_tokens: int = 200
    vlm_width: int = 2048
    vlm_mlp: int = 16384
    action_width: int = 1024
    action_mlp: int = 4096
    depth: int = 18
    heads: int = 8
    kv_heads: int = 1
    head_dim: int = 256
    action_dim: int = 32
    horizon: int = 50

    def __post_init__(self):
        if any(value <= 0 for value in vars(self).values()):
            raise ValueError("All architecture dimensions must be positive.")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if self.vision_width % self.vision_heads or self.heads % self.kv_heads:
            raise ValueError("Attention dimensions must divide evenly.")
        if self.head_dim % 2 or self.action_width % 2:
            raise ValueError("RoPE and time embedding dimensions must be even.")

    @property
    def patches(self):
        return (self.image_size // self.patch_size) ** 2

    @classmethod
    def tiny(cls, **overrides):
        """Same pi0.5 operations with small tensors for executable examples."""
        config = cls(
            image_size=16, patch_size=8, vision_width=32, vision_depth=2,
            vision_mlp=64, vision_heads=4, vocab_size=128, max_text_tokens=16,
            vlm_width=32, vlm_mlp=64, action_width=16, action_mlp=48,
            depth=2, heads=4, kv_heads=1, head_dim=8, action_dim=6, horizon=4,
        )
        return replace(config, **overrides)

# %%
config = Config.tiny()
print(config)

# %% [markdown]
# ## 2. State is now text in the prefix
#
# The array boundary remains images `[B,C,S,S,3]`, image masks `[B,C]`, token IDs
# and masks `[B,L]`, and normalized action targets `[B,H,D]`. The raw `state`
# array can remain in a batch for data adapters, but **the neural network does
# not read it directly**. Re-tokenize the state whenever it changes.
#
# Fit per-coordinate quantiles on the training split, separately for state and
# actions. With training quantiles $q_{.01},q_{.99}$, OpenPI uses
# $$\tilde q=2\frac{q-q_{.01}}{q_{.99}-q_{.01}+10^{-6}}-1.$$
# The helper is invertible with the same statistics. Values outside the quantile
# range can exceed $[-1,1]$; the released transform does not clip them.
# Normalize real coordinates first. In the default OpenPI model-transform order,
# state tokenization happens before state/action padding to dimension 32.
#
# The tokenizer places 256 bins between -1 and 1, converts bin numbers to decimal
# strings, and then runs the existing PaliGemma SentencePiece tokenizer:
#
# ```text
# Task: pick up the cup, State: 0 128 255;\nAction:
# ```
#
# A number such as `128` is **text**, not a new state embedding-table index.
# The exact helper retains OpenPI's boundary behavior: -1 → 0, 0 → 128,
# 1 → 255, below -1 → -1, above 1 → 255. A long state/prompt may be truncated;
# choose sufficient text capacity and use the checkpoint's original preprocessing.
# Some task-specific OpenPI configurations disable discrete state input; this
# lesson implements the default state-conditioned π₀.₅ path.
#
# RGB remains resized/letterboxed float32 in $[-1,1]$. Action chunks stay within
# an episode, and this example repeats the last action at episode boundaries.
# Synthetic IDs below only exercise shapes; use the real tokenizer for real data.

# %%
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

# %%
host_batch = synthetic_batch(config, batch_size=2, cameras=2, seed=0)
validate_batch(host_batch, config)
batch = jax.tree.map(jnp.asarray, host_batch)
for name, value in batch.items():
    print(f"{name:12s} {str(value.shape):20s} {value.dtype}")

print(format_prompt("pick_up the cup", np.array([-1., 0., 1.])))

# %% [markdown]
# ## 3. Linear layers and the two kinds of normalization
#
# A linear projection is $y=xW+b$. Trainable parameters remain float32;
# `dtype` controls matrix-multiplication precision. This lets us use bfloat16
# inside the transformers while keeping numerically sensitive reductions in
# float32. The patch stem and robotics projections also compute in float32.
# Explicit dtypes preserve this contract even when JAX's global x64 option is enabled.
#
# SigLIP uses LayerNorm:
# $$\operatorname{LN}(x)=\gamma\odot\frac{x-\mu(x)}{\sqrt{\operatorname{var}(x)+10^{-6}}}+\beta.$$
# Gemma uses RMSNorm:
# $$\operatorname{RMS}(x)=(1+s)\odot\frac{x}{\sqrt{\operatorname{mean}(x^2)+10^{-6}}}.$$
# The residual scale $s$ starts at zero. RMSNorm has no mean subtraction or bias.
# Each normalization layer owns its own scale (and, for LayerNorm, bias): the
# attention and MLP norms are separate, as are the norms in the two experts.
#
# These are the unchanged vision and VLM norms. The action expert uses the
# adaptive normalization introduced in Section 6.

# %%
class Linear(nnx.Module):
    """y = x W + b; float32 parameters with configurable compute precision."""
    def __init__(self, din, dout, *, rngs, bias=True, dtype=jnp.float32):
        self.kernel = nnx.Param(jax.nn.initializers.lecun_normal()(rngs.params(), (din, dout), jnp.float32))
        self.bias = nnx.Param(jnp.zeros(dout, dtype=jnp.float32)) if bias else None
        self.dtype = dtype

    def __call__(self, x):
        y = x.astype(self.dtype) @ self.kernel[...].astype(self.dtype)
        return y if self.bias is None else y + self.bias[...].astype(self.dtype)


class LayerNorm(nnx.Module):
    """SigLIP normalization, with mean subtraction and learned shift."""
    def __init__(self, width):
        self.scale = nnx.Param(jnp.ones(width, dtype=jnp.float32))
        self.bias = nnx.Param(jnp.zeros(width, dtype=jnp.float32))

    def __call__(self, x):
        value = x.astype(jnp.float32)
        # This is the fast-variance convention used by Flax LayerNorm in OpenPI.
        mean = jnp.mean(value, axis=-1, keepdims=True)
        variance = jnp.maximum(jnp.mean(value ** 2, axis=-1, keepdims=True) - mean ** 2, 0)
        value = (value - mean) * jax.lax.rsqrt(variance + 1e-6)
        return (value * self.scale[...] + self.bias[...]).astype(x.dtype)


class RMSNorm(nnx.Module):
    """Gemma normalization: no centering, and a zero-initialized residual scale."""
    def __init__(self, width):
        self.scale = nnx.Param(jnp.zeros(width, dtype=jnp.float32))

    def __call__(self, x):
        value = x.astype(jnp.float32)
        value = value * jax.lax.rsqrt(jnp.mean(value ** 2, axis=-1, keepdims=True) + 1e-6)
        return (value * (1 + self.scale[...])).astype(x.dtype)

# %% [markdown]
# ### The gated Gemma MLP
#
# $$\operatorname{MLP}(x)=\big[\operatorname{GELU}(xW_g)\odot(xW_u)\big]W_d.$$
#
# Both experts use the same formula with their own weights. Their hidden MLP
# sizes differ: 16384 for the VLM and 4096 for the action expert. We use the
# approximate GELU used by OpenPI. SigLIP's MLP, defined later, is an ordinary
# two-layer GELU MLP without multiplicative gating.

# %%
class GatedMLP(nnx.Module):
    def __init__(self, width, hidden, *, rngs, dtype=jnp.float32):
        self.gate = Linear(width, hidden, bias=False, dtype=dtype, rngs=rngs)
        self.up = Linear(width, hidden, bias=False, dtype=dtype, rngs=rngs)
        self.down = Linear(hidden, width, bias=False, dtype=dtype, rngs=rngs)

    def __call__(self, x):
        return self.down(jax.nn.gelu(self.gate(x), approximate=True) * self.up(x))

# %% [markdown]
# ## 4. Positions, flow time, and attention
#
# ### Rotary position embeddings (RoPE)
#
# Token position and flow time have different roles. RoPE encodes a token's
# sequence position in its query/key vectors. For half-head coordinate $i$,
# $\omega_i=10000^{-2i/d_h}$ and $\alpha_{p,i}=p\omega_i$. Split a head into
# two halves $(x_1,x_2)$ and rotate:
# $$R_p(x)=[x_1\cos\alpha-x_2\sin\alpha,\quad x_2\cos\alpha+x_1\sin\alpha].$$
#
# Positions are `cumsum(valid) - 1`: padding does not advance the position counter.
# There is no separate learned action-position embedding.
#
# ### Sinusoidal flow-time embedding
#
# For action width $d_a$, create $d_a/2$ logarithmically spaced periods between
# 0.004 and 4.0, then concatenate their sine and cosine values:
# $$\phi(t)=[(\sin(2\pi t/p_i))_i\ ;\ (\cos(2\pi t/p_i))_i].$$
# All sine coordinates come first, followed by all cosine coordinates.
# This embedding now enters a separate time MLP. Its output conditions every
# adaptive action-expert norm; it is not concatenated to action-token features.

# %%
def time_embedding(time, width):
    periods = 0.004 * (4.0 / 0.004) ** jnp.linspace(0, 1, width // 2, dtype=jnp.float32)
    angles = time.astype(jnp.float32)[:, None] * (2 * jnp.pi / periods[None])
    return jnp.concatenate((jnp.sin(angles), jnp.cos(angles)), axis=-1)


def rope(x, positions):
    """Rotate pairs formed by the two halves of each head, as in Gemma."""
    frequencies = 10000.0 ** (-jnp.arange(0, x.shape[-1], 2, dtype=jnp.float32) / x.shape[-1])
    angle = positions[:, :, None, None] * frequencies[None, None, None, :]
    first, second = jnp.split(x.astype(jnp.float32), 2, axis=-1)
    rotated = jnp.concatenate((first * jnp.cos(angle) - second * jnp.sin(angle),
                               second * jnp.cos(angle) + first * jnp.sin(angle)), axis=-1)
    return rotated.astype(x.dtype)

# %% [markdown]
# ### Two attention blocks in the released policy
#
# ![Policy and paper masks](figures/pi05_masks.svg)
#
# Assign group 0 to all image/task/state prefix tokens and group 1 to every
# noisy-action token. The same mask function still applies:
# $$M_{b,i,j}=\mathrm{valid}_{b,i}\land\mathrm{valid}_{b,j}\land[g_j\le g_i].$$
# Prefix tokens attend bidirectionally within the prefix. All actions see the
# prefix and every action token. There is no separate state-token row.
# The prefix is independent of flow time and noisy actions, so its K/V can be
# cached, now including the state text. Padded query outputs are ignored;
# masked keys prevent padding from affecting valid tokens.

# %%
def attention_mask(valid, groups):
    """A query may read valid keys in its own group or an earlier group."""
    return (groups[None, :] <= groups[:, None])[None] & valid[:, :, None] & valid[:, None, :]

# %%
valid = jnp.ones((1, 5), dtype=bool)
groups = jnp.array([0, 0, 0, 1, 1])
print("Queries are rows, keys are columns:")
print(attention_mask(valid, groups)[0].astype(jnp.int32))

# %% [markdown]
# ### Multi-query / grouped-query attention
#
# For each query head,
# $$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^T}{\sqrt{d_h}}+S\right)V.$$
# Here $S_{ij}=0$ at allowed positions and $-\infty$ at blocked positions;
# softmax is over **keys**, independently for each query. The code implements
# this by replacing blocked scores with a large finite negative number. It does
# not add the boolean mask to the scores. An all-masked query row therefore has
# an arbitrary finite output, which is ignored rather than forced to zero.
#
# Full π₀.₅ has eight query heads and one shared key/value head (multi-query
# attention). The code also supports grouped-query attention, with
# $n_q/n_{kv}$ query heads per KV head. Reshaping the queries makes the grouping
# explicit, avoiding a materialized repetition of K and V. SigLIP uses ordinary
# multi-head attention, so $n_q=n_{kv}$ there.

# %%
def attention(q, k, v, mask):
    """Explicit grouped-query attention; float32 scores and softmax."""
    groups = q.shape[2] // k.shape[2]
    q = q.reshape(*q.shape[:2], k.shape[2], groups, q.shape[-1])
    scores = jnp.einsum("btkgd,bskd->bkgts", q.astype(jnp.float32), k.astype(jnp.float32))
    scores = scores * q.shape[-1] ** -0.5
    scores = jnp.where(mask[:, None, None], scores, -2.3819763e38)
    weights = jax.nn.softmax(scores, axis=-1).astype(v.dtype)
    out = jnp.einsum("bkgts,bskd->btkgd", weights, v)
    return out.reshape(*out.shape[:2], -1)

# %% [markdown]
# ## 5. Vision: implement the SigLIP encoder
#
# Each image passes independently through the **same** encoder weights:
#
# 1. A stride-14, kernel-14 convolution maps RGB patches to width 1152.
# 2. Flatten the $16\times16$ grid to 256 tokens and add learned positions.
# 3. Apply 27 bidirectional vision transformer blocks.
# 4. Apply final LayerNorm and a linear projection to VLM width 2048.
#
# There is no class token, pooling, or SigLIP contrastive loss in this π₀.₅ forward
# pass. Every patch token is retained. For a vision block, set
# $z=\operatorname{LN}_{\rm attn}(x)$ and
# $(Q,K,V)=(zW_q+b_q,zW_k+b_k,zW_v+b_v)$. Then
# $$y=x+\operatorname{Attention}(Q,K,V)W_o+b_o,$$
# $$x'=y+\operatorname{GELU}(\operatorname{LN}_{\rm ffn}(y)W_1+b_1)W_2+b_2.$$
# The two LayerNorms have different parameters. Attention reshapes projections
# into heads and flattens the head outputs before multiplying by $W_o$.
# The vision MLP width is 4304, and it has 16 attention heads.

# %%
class PatchEmbedding(nnx.Module):
    def __init__(self, config, *, rngs):
        c = config
        self.patch_size = c.patch_size
        shape = (c.patch_size, c.patch_size, 3, c.vision_width)
        self.kernel = nnx.Param(jax.nn.initializers.lecun_normal()(rngs.params(), shape, jnp.float32))
        self.bias = nnx.Param(jnp.zeros(c.vision_width, dtype=jnp.float32))

    def __call__(self, images):
        p = self.patch_size
        x = jax.lax.conv_general_dilated(
            images.astype(jnp.float32), self.kernel[...], (p, p), "VALID",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
        ) + self.bias[...]
        return x.reshape(x.shape[0], -1, x.shape[-1])

# %%
class VisionBlock(nnx.Module):
    def __init__(self, config, *, rngs, dtype=jnp.float32):
        self.config = c = config
        self.norm1, self.norm2 = LayerNorm(c.vision_width), LayerNorm(c.vision_width)
        self.q = Linear(c.vision_width, c.vision_width, dtype=dtype, rngs=rngs)
        self.k = Linear(c.vision_width, c.vision_width, dtype=dtype, rngs=rngs)
        self.v = Linear(c.vision_width, c.vision_width, dtype=dtype, rngs=rngs)
        self.out = Linear(c.vision_width, c.vision_width, dtype=dtype, rngs=rngs)
        self.up = Linear(c.vision_width, c.vision_mlp, dtype=dtype, rngs=rngs)
        self.down = Linear(c.vision_mlp, c.vision_width, dtype=dtype, rngs=rngs)

    def __call__(self, x):
        c = self.config
        y = self.norm1(x)
        shape = (*y.shape[:2], c.vision_heads, c.vision_width // c.vision_heads)
        q, k, v = (layer(y).reshape(shape) for layer in (self.q, self.k, self.v))
        mask = jnp.ones((x.shape[0], x.shape[1], x.shape[1]), dtype=bool)
        x = x + self.out(attention(q, k, v, mask))
        return x + self.down(jax.nn.gelu(self.up(self.norm2(x)), approximate=True))

# %%
class VisionEncoder(nnx.Module):
    def __init__(self, config, *, rngs, dtype=jnp.float32):
        self.config = c = config
        self.dtype = dtype
        self.patch = PatchEmbedding(c, rngs=rngs)
        self.position = nnx.Param(
            jax.random.normal(rngs.params(), (1, c.patches, c.vision_width), dtype=jnp.float32)
            * c.vision_width ** -0.5
        )
        self.blocks = nnx.List([VisionBlock(c, dtype=dtype, rngs=rngs) for _ in range(c.vision_depth)])
        self.norm = LayerNorm(c.vision_width)
        self.projection = Linear(c.vision_width, c.vlm_width, dtype=dtype, rngs=rngs)

    def __call__(self, images):
        """images: [B, cameras, height, width, 3], float32 in [-1, 1]."""
        c = self.config
        b, cameras = images.shape[:2]
        x = self.patch(images.reshape(b * cameras, c.image_size, c.image_size, 3))
        x = (x + self.position[...]).astype(self.dtype)
        for block in self.blocks:
            x = block(x)
        x = self.projection(self.norm(x))
        return x.reshape(b, cameras * c.patches, c.vlm_width)

# %%
vision_demo = VisionEncoder(config, rngs=nnx.Rngs(1))
print("Vision tokens:", vision_demo(batch["images"]).shape)

# %% [markdown]
# ## 6. Adaptive RMSNorm and gated action residuals
#
# ![Adaptive action block](figures/pi05_adaptive.svg)
#
# For each action-expert normalization layer, let $c\in\mathbb R^{B\times d_a}$
# be the time condition. An independent learned projection produces three vectors:
# $$[s,b,g]=cW_m+b_m,\qquad W_m\in\mathbb R^{d_a\times3d_a}.$$
# Broadcast them over the $H$ action tokens and compute
# $$R(x)=\frac{x}{\sqrt{\operatorname{mean}(x^2)+10^{-6}}},\qquad
# \operatorname{adaRMS}(x,c)=(1+s)\odot R(x)+b.$$
# There is no additional learned ordinary RMS scale in this adaptive branch.
# The output gate $g$ is a **raw vector**, not a sigmoid or softmax probability.
#
# The VLM still uses ordinary RMSNorm and ordinary residual additions. Each
# expert projects its own Q/K/V; RoPE rotates Q/K. Concatenate along tokens,
# apply one masked attention, and split its output by query rows:
# $$O=\operatorname{Attention}([Q_v;Q_a],[K_v;K_a],[V_v;V_a]),\quad
# O_v=O[:,:T_v],\quad O_a=O[:,T_v:].$$
# **Both slices are used.** The VLM finishes its ordinary block. The action
# expert uses its attention gate and a separate FFN norm/gate:
# $$y=x+g_{\rm attn}\odot(O_aW_{o,a}),$$
# $$x'=y+g_{\rm ffn}\odot\operatorname{MLP}(\operatorname{adaRMS}_{\rm ffn}(y,c)).$$
# Both updated streams enter the next joint layer. As in π₀, action attention
# reads the incoming VLM layer's K/V; its MLP output affects the following layer.
# Every layer/norm has separate modulation weights, but receives the same $c(t)$.
#
# OpenPI initializes all modulation kernels and biases to **zero**. Initially,
# $s=b=g=0$, so the action blocks are identity maps. Gate parameters can learn
# on the first update even though gated attention/MLP weight gradients initially
# vanish. This is why nonzero-gate tests are necessary when verifying attention.
# The final adaptive norm uses its scale/shift and discards its gate; it is not
# another gated residual block.

# %%
class Expert(nnx.Module):
    """One set of weights: VLM tokens and action tokens use different Experts."""
    def __init__(self, config, width, hidden, *, rngs, dtype=jnp.float32):
        self.config = c = config
        self.attn_norm = RMSNorm(width)
        self.ffn_norm = RMSNorm(width)
        self.q = Linear(width, c.heads * c.head_dim, bias=False, dtype=dtype, rngs=rngs)
        self.k = Linear(width, c.kv_heads * c.head_dim, bias=False, dtype=dtype, rngs=rngs)
        self.v = Linear(width, c.kv_heads * c.head_dim, bias=False, dtype=dtype, rngs=rngs)
        self.out = Linear(c.heads * c.head_dim, width, bias=False, dtype=dtype, rngs=rngs)
        self.mlp = GatedMLP(width, hidden, dtype=dtype, rngs=rngs)

    def project(self, x, positions):
        c = self.config
        x = self.attn_norm(x)
        q = self.q(x).reshape(*x.shape[:2], c.heads, c.head_dim)
        k = self.k(x).reshape(*x.shape[:2], c.kv_heads, c.head_dim)
        v = self.v(x).reshape(*x.shape[:2], c.kv_heads, c.head_dim)
        return rope(q, positions), rope(k, positions), v

    def finish(self, x, attended):
        x = x + self.out(attended)
        return x + self.mlp(self.ffn_norm(x))

class AdaptiveRMSNorm(nnx.Module):
    def __init__(self, width, *, rngs, dtype=jnp.float32):
        self.modulation = Linear(width, 3 * width, rngs=rngs, dtype=dtype)
        # OpenPI initializes both kernel and bias to zero. Gates are raw values.
        self.modulation.kernel[...] = jnp.zeros_like(self.modulation.kernel[...])
        self.modulation.bias[...] = jnp.zeros_like(self.modulation.bias[...])

    def __call__(self, x, condition):
        value = x.astype(jnp.float32)
        value = value * jax.lax.rsqrt(jnp.mean(value ** 2, axis=-1, keepdims=True) + 1e-6)
        scale, shift, gate = jnp.split(self.modulation(condition)[:, None], 3, axis=-1)
        normalized = value * (1 + scale) + shift
        return normalized.astype(x.dtype), gate


class ActionExpert(nnx.Module):
    def __init__(self, config, *, rngs, dtype=jnp.float32):
        self.config = c = config
        self.attn_norm = AdaptiveRMSNorm(c.action_width, rngs=rngs, dtype=dtype)
        self.ffn_norm = AdaptiveRMSNorm(c.action_width, rngs=rngs, dtype=dtype)
        self.q = Linear(c.action_width, c.heads * c.head_dim, bias=False, rngs=rngs, dtype=dtype)
        self.k = Linear(c.action_width, c.kv_heads * c.head_dim, bias=False, rngs=rngs, dtype=dtype)
        self.v = Linear(c.action_width, c.kv_heads * c.head_dim, bias=False, rngs=rngs, dtype=dtype)
        self.out = Linear(c.heads * c.head_dim, c.action_width, bias=False, rngs=rngs, dtype=dtype)
        self.mlp = GatedMLP(c.action_width, c.action_mlp, rngs=rngs, dtype=dtype)

    def project(self, x, positions, condition):
        c = self.config
        x, gate = self.attn_norm(x, condition)
        q = self.q(x).reshape(*x.shape[:2], c.heads, c.head_dim)
        k = self.k(x).reshape(*x.shape[:2], c.kv_heads, c.head_dim)
        v = self.v(x).reshape(*x.shape[:2], c.kv_heads, c.head_dim)
        return rope(q, positions), rope(k, positions), v, gate

    def finish(self, x, attended, gate, condition):
        x = x + gate * self.out(attended)
        normalized, ffn_gate = self.ffn_norm(x, condition)
        return x + ffn_gate * self.mlp(normalized)

# %%
class JointBlock(nnx.Module):
    def __init__(self, config, *, rngs, dtype=jnp.float32):
        c = config
        self.vlm = Expert(c, c.vlm_width, c.vlm_mlp, rngs=rngs, dtype=dtype)
        self.action = ActionExpert(c, rngs=rngs, dtype=dtype)

    def __call__(self, prefix, suffix, positions, mask, condition):
        n = prefix.shape[1]
        pq, pk, pv = self.vlm.project(prefix, positions[:, :n])
        sq, sk, sv, gate = self.action.project(suffix, positions[:, n:], condition)
        q, k, v = (jnp.concatenate(pair, axis=1) for pair in ((pq, sq), (pk, sk), (pv, sv)))
        attended = attention(q, k, v, mask)
        prefix_out = self.vlm.finish(prefix, attended[:, :n])
        suffix_out = self.action.finish(suffix, attended[:, n:], gate, condition)
        return prefix_out, suffix_out

    def prefill(self, prefix, positions, mask):
        q, k, v = self.vlm.project(prefix, positions)
        return self.vlm.finish(prefix, attention(q, k, v, mask)), (k, v)

    def decode(self, suffix, positions, mask, cache, condition):
        q, k, v, gate = self.action.project(suffix, positions, condition)
        k = jnp.concatenate((cache[0], k), axis=1)
        v = jnp.concatenate((cache[1], v), axis=1)
        return self.action.finish(suffix, attention(q, k, v, mask), gate, condition)

# %% [markdown]
# ### Check initialization and both attention outputs
#
# First check the identity action block at zero initialization. Then open the
# attention gate in this isolated demonstration block and verify both output
# slices. The actual policy below is initialized separately with zero modulation.

# %%
joint = JointBlock(config, rngs=nnx.Rngs(6))
p = jax.random.normal(jax.random.PRNGKey(6), (2, 3, config.vlm_width))
s = jax.random.normal(jax.random.PRNGKey(7), (2, config.horizon, config.action_width))
c = jnp.ones((2, config.action_width))
n = p.shape[1]
pos = jnp.broadcast_to(jnp.arange(n + config.horizon), (2, n + config.horizon))
mask = attention_mask(jnp.ones(pos.shape, bool), jnp.array([0] * n + [1] * config.horizon))
_, zero_gate_output = joint(p, s, pos, mask, c)
np.testing.assert_array_equal(zero_gate_output, s)

# Open just the attention gate for this trace (not the policy initialization).
bias = joint.action.attn_norm.modulation.bias
bias[...] = bias[...].at[2 * config.action_width:].set(0.25)
pq, pk, pv = joint.vlm.project(p, pos[:, :n])
sq, sk, sv, gate = joint.action.project(s, pos[:, n:], c)
joined = attention(jnp.concatenate((pq, sq), 1), jnp.concatenate((pk, sk), 1),
                   jnp.concatenate((pv, sv), 1), mask)
p_next, s_next = joint(p, s, pos, mask, c)
np.testing.assert_allclose(p_next, joint.vlm.finish(p, joined[:, :n]), atol=1e-6)
np.testing.assert_allclose(s_next, joint.action.finish(s, joined[:, n:], gate, c), atol=1e-6)
assert float(jnp.max(jnp.abs(s_next - s))) > 0
print("Both outputs:", p_next.shape, s_next.shape, "— zero-gate identity also verified")

# %% [markdown]
# ## 7. Assemble π₀.₅
#
# Image tokens and scaled text embeddings $\sqrt{d_v}E[\ell]$ form the prefix.
# State is already present in those text IDs. There are only $H$ suffix tokens:
# $$x_a=x_tW_{\rm in}+b_{\rm in}.$$
# The separate time MLP applies SiLU **after both linear layers**:
# $$c(t)=\operatorname{SiLU}(\operatorname{SiLU}(\phi(t)W_1+b_1)W_2+b_2).$$
# Its condition enters the action expert's adaptive norms. After the joint stack,
# apply final adaptive RMSNorm and the velocity projection to all $H$ actions:
# $$v_\theta(x_t,o,t)=\operatorname{adaRMS}_{\rm final}(x_a',c(t))W_{\rm out}+b_{\rm out}.$$
# The final norm's gate is discarded. The VLM final norm is unused by this flow
# path, but will be used by the token-prediction path in Section 13.

# %%
class Pi05(nnx.Module):
    def __init__(self, config, *, rngs, dtype=jnp.float32):
        self.config = c = config
        self.dtype = dtype
        self.vision = VisionEncoder(c, dtype=dtype, rngs=rngs)
        self.embedding = nnx.Param(
            jax.random.normal(rngs.params(), (c.vocab_size, c.vlm_width), dtype=jnp.float32) * 0.01
        )
        self.blocks = nnx.List([JointBlock(c, dtype=dtype, rngs=rngs) for _ in range(c.depth)])
        self.vlm_norm = RMSNorm(c.vlm_width)
        self.action_norm = AdaptiveRMSNorm(c.action_width, dtype=dtype, rngs=rngs)
        # OpenPI's robotics projections compute in float32, including under bf16.
        self.action_in = Linear(c.action_dim, c.action_width, rngs=rngs)
        self.time_in = Linear(c.action_width, c.action_width, rngs=rngs)
        self.time_out = Linear(c.action_width, c.action_width, rngs=rngs)
        self.action_out = Linear(c.action_width, c.action_dim, rngs=rngs)

    def embed_prefix(self, observation):
        c = self.config
        # Missing cameras are zero-filled and masked. Camera order is fixed by the caller.
        images = jnp.where(observation["image_mask"][:, :, None, None, None], observation["images"], 0)
        image_tokens = self.vision(images)
        image_mask = jnp.repeat(observation["image_mask"], c.patches, axis=1)
        ids = jnp.where(observation["token_mask"], observation["token_ids"], 0)
        text_tokens = (self.embedding[...][ids] * c.vlm_width ** 0.5).astype(self.dtype)
        tokens = jnp.concatenate((image_tokens, text_tokens), axis=1)
        valid = jnp.concatenate((image_mask, observation["token_mask"]), axis=1)
        return tokens, valid

    def embed_suffix(self, noisy_actions, time):
        # Time is a separate conditioning vector, never concatenated to actions.
        actions = self.action_in(noisy_actions).astype(self.dtype)
        condition = time_embedding(time, self.config.action_width)
        condition = jax.nn.silu(self.time_in(condition))
        condition = jax.nn.silu(self.time_out(condition))
        return actions, condition

    def __call__(self, observation, noisy_actions, time):
        """Predict dx/dt in OpenPI time: t=1 is noise, t=0 is clean action."""
        prefix, prefix_valid = self.embed_prefix(observation)
        suffix, condition = self.embed_suffix(noisy_actions, time)
        valid = jnp.concatenate((prefix_valid, jnp.ones(suffix.shape[:2], dtype=bool)), axis=1)
        groups = jnp.concatenate((jnp.zeros(prefix.shape[1], dtype=jnp.int32),
                                  jnp.ones(self.config.horizon, dtype=jnp.int32)))
        mask = attention_mask(valid, groups)
        positions = jnp.cumsum(valid, axis=1) - 1
        for block in self.blocks:
            prefix, suffix = block(prefix, suffix, positions, mask, condition)
        # Final adaptive norm applies scale and shift; its gate is unused.
        normalized, _ = self.action_norm(suffix, condition)
        return self.action_out(normalized)

    def prefill(self, observation):
        """Cache image/text keys and values once, one pair per transformer layer."""
        prefix, valid = self.embed_prefix(observation)
        mask = attention_mask(valid, jnp.zeros(prefix.shape[1], dtype=jnp.int32))
        positions = jnp.cumsum(valid, axis=1) - 1
        cache = []
        for block in self.blocks:
            prefix, kv = block.prefill(prefix, positions, mask)
            cache.append(kv)
        return tuple(cache), valid

    def decode(self, observation, noisy_actions, time, cache, prefix_valid):
        suffix, condition = self.embed_suffix(noisy_actions, time)
        valid = jnp.ones(suffix.shape[:2], dtype=bool)
        groups = jnp.ones(self.config.horizon, dtype=jnp.int32)
        prefix_mask = jnp.broadcast_to(prefix_valid[:, None], (*suffix.shape[:2], prefix_valid.shape[1]))
        mask = jnp.concatenate((prefix_mask, attention_mask(valid, groups)), axis=-1)
        positions = jnp.sum(prefix_valid, axis=1)[:, None] + jnp.arange(suffix.shape[1])[None]
        if len(cache) != len(self.blocks):
            raise ValueError("Expected one cache entry per joint layer")
        for block, kv in zip(self.blocks, cache):
            suffix = block.decode(suffix, positions, mask, kv, condition)
        normalized, _ = self.action_norm(suffix, condition)
        return self.action_out(normalized)

# %%
model = Pi05(config, rngs=nnx.Rngs(0))
noise = jax.random.normal(jax.random.PRNGKey(1), batch["actions"].shape)
time = jnp.array([0.25, 0.75], dtype=jnp.float32)
velocity = model(batch, noise, time)
print("Velocity:", velocity.shape, velocity.dtype)
print("Tiny model parameters:", sum(x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param))))

# Abstract initialization counts full-size parameters without allocating their arrays.
full_shape = nnx.eval_shape(lambda: Pi05(Config(), rngs=nnx.Rngs(0)))
full_count = sum(x.size for x in jax.tree.leaves(nnx.state(full_shape, nnx.Param)))
print(f"Full model parameters: {full_count:,}")

# %% [markdown]
# ## 8. Conditional flow matching and the loss
#
# ![Flow-time conventions](figures/flow_matching.svg)
#
# Sample clean actions $A$, noise $\epsilon\sim\mathcal N(0,I)$, and a time $t$.
# OpenPI defines
# $$x_t=(1-t)A+t\epsilon,\qquad u_t=\frac{dx_t}{dt}=\epsilon-A.$$
# The conditional flow-matching objective is
# $$\mathcal L(\theta)=\mathbb E_{(o,A),\epsilon,t}\left[
# \frac{1}{HD}\sum_{h=1}^{H}\sum_{d=1}^{D}
# \big(v_\theta(x_t,o,t)_{h,d}-(\epsilon-A)_{h,d}\big)^2\right].$$
# The code additionally averages over the minibatch. OpenPI's model returns a
# `[B,H]` loss after averaging coordinates; its training code takes the remaining
# mean. We compute that same scalar directly. All observed camera/text/state
# conditioning is held fixed while the action chunk is corrupted.
#
# The straight line $x_t$ is a **training interpolation** for a sampled pair
# $(A,\epsilon)$. At inference, $A$ is unknown. The ideal squared-error predictor
# is the conditional mean $v^*(x,o,t)=\mathbb E[\epsilon-A\mid x_t=x,o,t]$.
# Following that learned field need not trace the straight line of any one
# training pair. A sampled trajectory is generally curved.
#
# **Time distribution.** $t=0.001+0.999Z$ with $Z\sim\operatorname{Beta}(1.5,1)$.
# The beta CDF is $F(z)=z^{1.5}$, so $Z=U^{1/1.5}$ with uniform $U$ gives the
# same distribution without a general gamma sampler. This emphasizes noisy
# inputs. It is distribution-equivalent to OpenPI, not bit-for-bit RNG-equivalent.
#
#
# **Time convention.** We follow OpenPI consistently: $t=1$ is noise,
# $t=0$ is data, the target is $\epsilon-A$, and Euler steps decrease $t$.
# For the paper's interpolation coordinate $\tau=1-t$, the path derivative
# is instead $A-\epsilon$. The π₀.₅ paper writes that interpolation alongside
# an $\epsilon-A$ target; the implementation here uses OpenPI's internally
# consistent clock and sign rather than mixing those expressions.

# %%
def flow_inputs(actions, noise, time):
    """Linear interpolation and its derivative with respect to OpenPI time t."""
    t = time[:, None, None]
    return (1 - t) * actions + t * noise, noise - actions


def sample_training_time(key, batch_size):
    # If U is uniform, U**(1/1.5) is exactly Beta(1.5, 1).
    # Inverse CDF avoids a general-purpose gamma sampler and is easy to port.
    uniform = jax.random.uniform(key, (batch_size,), dtype=jnp.float32)
    return 0.001 + 0.999 * uniform ** (1 / 1.5)


def flow_loss(model, batch, key, noise=None, time=None):
    """Mean over B,H,D, including zero-padded action coordinates, as in OpenPI."""
    actions = batch["actions"].astype(jnp.float32)
    noise_key, time_key = jax.random.split(key)
    if noise is None:
        noise = jax.random.normal(noise_key, actions.shape, dtype=jnp.float32)
    if time is None:
        time = sample_training_time(time_key, actions.shape[0])
    noisy, target = flow_inputs(actions, noise, time)
    prediction = model(batch, noisy, time)
    return jnp.mean((prediction.astype(jnp.float32) - target.astype(jnp.float32)) ** 2)

# %%
noisy_actions, target_velocity = flow_inputs(batch["actions"], noise, time)
np.testing.assert_allclose(flow_inputs(batch["actions"], noise, jnp.zeros(2))[0], batch["actions"])
np.testing.assert_allclose(flow_inputs(batch["actions"], noise, jnp.ones(2))[0], noise)
loss = flow_loss(model, batch, jax.random.PRNGKey(2), noise, time)
print("Initial fixed-noise loss:", float(loss))

# %% [markdown]
# ## 9. The training step and the complete loop
#
# ![The training loop](figures/training.svg)
#
# The paper first pretrains discrete-token prediction for 280k steps across
# mobile-robot, multi-environment robot, laboratory cross-embodiment, high-level
# subtask, and web data. It then adds a randomly initialized action expert and
# post-trains for 80k steps with token loss plus flow loss, using α = 10.
# Post-training focuses on successful mobile/multi-environment episodes, retains
# web/high-level supervision, and adds verbal-instruction demonstrations.
#
# The loop here first demonstrates the released policy's flow loss. Section 13
# runs short examples of token pretraining and combined post-training as well.
# The paper's private data mixture and label codecs are inputs to those objectives.
#
# The default optimizer settings below follow OpenPI's general fine-tuning
# defaults, not a claim to reproduce the paper's entire large-scale training run:
# AdamW with $(\beta_1,\beta_2)=(0.9,0.95)$, $\epsilon=10^{-8}$, global gradient
# clipping at 1, warmup and cosine learning-rate decay, and parameter EMA.
# For gradient norm $r>0$, clipping gives $g\min(1,c/r)$ with threshold $c=1$;
# a zero gradient remains zero. The $g_k$ below denotes this clipped gradient.
#
# For warmup length $w$ and total schedule length $K$, let
# $\eta_0=\eta_{\rm peak}/(w+1)$. During warmup,
# $\eta(k)=\eta_0+(\eta_{\rm peak}-\eta_0)k/w$ for $0\le k<w$.
# After warmup, with $r=\min(1,(k-w)/(K-w))$,
# $$\eta(k)=\eta_{\rm final}+
# \tfrac12(\eta_{\rm peak}-\eta_{\rm final})(1+\cos(\pi r)).$$
# When $w=0$, omit the warmup branch. The first update uses schedule index $k=0$;
# the endpoint $k=K$ is after the $K$ scheduled updates.
#
# AdamW maintains $m_k=\beta_1m_{k-1}+(1-\beta_1)g_k$ and
# $s_k=\beta_2s_{k-1}+(1-\beta_2)g_k^2$, then updates with bias-corrected moments:
# $$\theta_{k+1}=\theta_k-\eta_k\left(\frac{\hat m_k}{\sqrt{\hat s_k}+\epsilon}
# +\lambda\theta_k\right).$$
# With zero-initialized $m_{-1},s_{-1}$ and zero-based $k$,
# $\hat m_k=m_k/(1-\beta_1^{k+1})$ and $\hat s_k=s_k/(1-\beta_2^{k+1})$.
# EMA follows $\bar\theta_{k+1}=\beta\bar\theta_k+(1-\beta)\theta_{k+1}$.
# EMA is for evaluation; it does not replace the live training parameters.
#
# NNX handles autodiff and model updates; Optax owns explicit optimizer state.
# This uses the same NNX primitives across optimizer API revisions. Every step
# splits a fresh PRNG key and resamples noise/time. We do not freeze the backbone.
# Parameters connected to the action loss can receive gradients. In particular,
# once gates open, earlier VLM outputs matter through the next layer's K/V;
# the last VLM output-only branch and the unused final VLM norm have zero action-loss
# gradient. AdamW's separate weight-decay term can still update those parameters.
# Prefix KV caches must **not** be reused across parameter updates. 
# This section uses flow loss only. Section 13 adds token cross-entropy;
# there is no critic or RL objective.

# %%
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

# %%
# A short runnable loop, with a larger learning rate for the tiny demonstration.
# Random labels demonstrate mechanics only; their loss is not a robotics metric.
train_config = TrainConfig(total_steps=12, warmup_steps=2, peak_lr=1e-3, final_lr=1e-4)
training_state, losses = train(
    model, minibatches(host_batch, batch_size=2, seed=3), train_config, seed=4,
)
print("First four stochastic losses:", np.round(losses[:4], 4))
print("Last four stochastic losses: ", np.round(losses[-4:], 4))
assert np.isfinite(losses).all()

# %% [markdown]
# ### A useful diagnostic: overfit one fixed flow target
#
# The training loss above is stochastic, so it need not decrease every step.
# For a deterministic gradient sanity check, freeze a single batch, noise and
# time, and verify that repeated updates reduce **that same** objective. This
# check is deliberately separate from the real resampling training loop.

# %%
diagnostic_model = Pi05(config, rngs=nnx.Rngs(11))
diagnostic_tx = optax.adam(2e-3)
diagnostic_opt = diagnostic_tx.init(nnx.state(diagnostic_model, nnx.Param))

@nnx.jit
def diagnostic_step(model, opt_state, batch, noise, time):
    def objective(model):
        return flow_loss(model, batch, jax.random.PRNGKey(0), noise, time)
    loss, grads = nnx.value_and_grad(objective)(model)
    params = nnx.state(model, nnx.Param)
    updates, opt_state = diagnostic_tx.update(grads, opt_state, params)
    nnx.update(model, optax.apply_updates(params, updates))
    return opt_state, loss

before = float(flow_loss(diagnostic_model, batch, jax.random.PRNGKey(0), noise, time))
for _ in range(20):
    diagnostic_opt, _ = diagnostic_step(diagnostic_model, diagnostic_opt, batch, noise, time)
after = float(flow_loss(diagnostic_model, batch, jax.random.PRNGKey(0), noise, time))
print(f"Fixed-target loss: {before:.5f} → {after:.5f}")
assert after < before

# %% [markdown]
# ## 10. Sampling and why caching is exact
#
# Start at $x_1\sim\mathcal N(0,I)$. With $N=10$ steps, set $\Delta t=-1/N$ and
# integrate
# $$x_{t+\Delta t}=x_t+\Delta t\,v_\theta(x_t,o,t).$$
# The last network evaluation is at $t=1/N$; its update reaches $t=0$. This is a
# first-order numerical approximation to the learned ODE, not an exact solver.
#
# `prefill` stores each layer's **rotated** prefix keys and its values. At each
# flow step, `decode` recomputes the actions and appends their current K/V
# to the fixed prefix K/V. Prefix independence makes this equal to a full forward
# pass up to floating-point rounding.
# Here, state is text inside the cached prefix. There is no separate continuous
# state token to recompute. Rebuild the cache when the tokenized state changes.
#
# A cache is tied to both its observation and its model weights. Rebuild it when
# either changes. The sampler returns normalized actions; crop to the robot's
# real coordinates and unnormalize before applying the dataset's inverse action
# transform. Choosing how many of the $H$ actions to execute is outside the model.

# %%
def sample_actions(model, observation, key, *, num_steps=10, noise=None, use_cache=True):
    """Euler integration from noise to actions; no environment or robot calls."""
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    c = model.config
    b = observation["token_ids"].shape[0]
    if noise is None:
        x = jax.random.normal(key, (b, c.horizon, c.action_dim), dtype=jnp.float32)
    else:
        x = noise.astype(jnp.float32)
    if use_cache:
        cache, valid = model.prefill(observation)

    def step(i, x):
        time = jnp.full((b,), 1 - i / num_steps, dtype=jnp.float32)
        if use_cache:
            velocity = model.decode(observation, x, time, cache, valid)
        else:
            velocity = model(observation, x, time)
        return x - velocity / num_steps

    return jax.lax.fori_loop(0, num_steps, step, x)

# %%
graph, _ = nnx.split(model)
evaluation_model = nnx.merge(graph, training_state["ema"])
cache, prefix_valid = evaluation_model.prefill(batch)
full_velocity = evaluation_model(batch, noisy_actions, time)
cached_velocity = evaluation_model.decode(batch, noisy_actions, time, cache, prefix_valid)
print("Cache/full maximum error:", float(jnp.max(jnp.abs(full_velocity - cached_velocity))))
np.testing.assert_allclose(full_velocity, cached_velocity, atol=3e-5, rtol=3e-5)

sample_fn = nnx.jit(lambda m, o, key: sample_actions(m, o, key, num_steps=10))
sampled = sample_fn(evaluation_model, batch, jax.random.PRNGKey(5))
print("Sampled action chunk:", sampled.shape)
assert np.isfinite(sampled).all()

# %% [markdown]
# ## 11. Checkpoints and an explicit resume step
#
# The small checkpoint helper stores numerical arrays in a pickle-free NPZ,
# checks the architecture and parameter paths, and restores into an explicit
# NNX model/state template. For a resumable training job, save live parameters,
# optimizer moments/counters, EMA, the next random key, and completed step count.
# Save the data-loader position and preprocessing statistics alongside them in
# your dataset pipeline; the array helper cannot reconstruct that external state.
#
# Weights-only checkpoints are suitable for inference. Full checkpoints require
# a matching optimizer/EMA template. The example verifies that one resumed step
# matches an uninterrupted step on the **same next batch**. Learning-rate progress
# is part of the saved optimizer state; keep the original schedule configuration.

# %%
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

# %%
# Use the original schedule, not a new schedule restarted at step zero.
tx, _ = make_optimizer(train_config)
step_fn = make_train_step(tx, train_config.ema_decay)

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "training.npz"
    save_checkpoint(path, model, training_state)
    restored_model = Pi05(config, rngs=nnx.Rngs(99))
    restored_state = load_checkpoint(path, restored_model, training_state)
    next_key, step_key = jax.random.split(training_state["key"])
    opt_a, ema_a, metrics_a = step_fn(model, training_state["opt_state"], training_state["ema"], batch, step_key)
    opt_b, ema_b, metrics_b = step_fn(restored_model, restored_state["opt_state"], restored_state["ema"], batch, step_key)
    np.testing.assert_allclose(metrics_a["loss"], metrics_b["loss"], atol=0, rtol=0)
    for a, b in zip(jax.tree.leaves(nnx.state(model)), jax.tree.leaves(nnx.state(restored_model))):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(jax.tree.leaves((opt_a, ema_a)), jax.tree.leaves((opt_b, ema_b))):
        np.testing.assert_array_equal(a, b)
    training_state = {"opt_state": opt_a, "ema": ema_a, "key": next_key, "step": training_state["step"] + 1}
    print("Checkpoint restored; the next training update matches exactly.")

# %% [markdown]
# ## 12. Loading π₀.₅ weights
#
# Use a π₀.₅ checkpoint: π₀'s state projection and action/time MLP have different
# shapes and meanings. The converter below maps every SigLIP/Gemma parameter,
# including each adaptive norm's `Dense_0` kernel/bias and the separate time MLP.
# The final action norm still has three outputs in the checkpoint, although its
# gate is unused. `backbone_only=True` loads the vision/VLM parameters and leaves
# the newly initialized action expert alone.
#
# The input is OpenPI's pure parameter dictionary. Loading checkpoint files is
# an external I/O step; the network itself has no OpenPI dependency. For example,
# with OpenPI installed and a local full checkpoint:
#
# ```python
# from openpi.models.model import restore_params
# params = restore_params("/path/to/pi05_base/params", restore_type=np.ndarray)
# # Allocate a full Config() model on hardware with sufficient memory first.
# load_openpi_weights(full_model, params)
# ```
#
# Small tests compare identical loaded weights with OpenPI's actual adaptive
# Gemma/SigLIP implementation. Random modulation weights are used for verification
# so zero gates cannot hide mistakes. Full pretrained weights are not bundled.

# %%
def load_openpi_weights(model, params, *, backbone_only=False):
    """Copy weights after checking every shape; return the number of arrays.

    backbone_only=True loads SigLIP + Gemma and leaves the robotics weights at
    their initialization. False requires a complete pi0.5 checkpoint.
    pi0, LoRA adapters, and Hugging Face state dictionaries are not this format.
    """
    pending = []
    c = model.config

    def check_shape(array, expected):
        if array.shape != expected:
            raise ValueError(f"Weight shape mismatch: expected {expected}, got {array.shape}")

    def put(variable, array):
        check_shape(array, variable.shape)
        pending.append((variable, array))

    def linear(layer, weights):
        put(layer.kernel, weights["kernel"])
        if layer.bias is not None:
            put(layer.bias, weights["bias"])

    def norm(layer, weights):
        if hasattr(layer, "modulation"):
            linear(layer.modulation, weights["Dense_0"])
            return
        put(layer.scale, weights["scale"])
        if hasattr(layer, "bias"):
            put(layer.bias, weights["bias"])

    def layer_at(tree, index, depth):
        result = {}
        for name, array in tree.items():
            if isinstance(array, dict):
                result[name] = layer_at(array, index, depth)
            else:
                if not array.ndim or array.shape[0] != depth:
                    raise ValueError(f"Expected {depth} stacked layers at {name}, got {array.shape}")
                result[name] = array[index]
        return result

    img, llm = params["PaliGemma"]["img"], params["PaliGemma"]["llm"]
    linear(model.vision.patch, img["embedding"])
    put(model.vision.position, img["pos_embedding"])
    encoder = img["Transformer"]
    for i, block in enumerate(model.vision.blocks):
        weights = layer_at(encoder["encoderblock"], i, c.vision_depth)
        norm(block.norm1, weights["LayerNorm_0"])
        norm(block.norm2, weights["LayerNorm_1"])
        attn = weights["MultiHeadDotProductAttention_0"]
        for name, key in (("q", "query"), ("k", "key"), ("v", "value"), ("out", "out")):
            layer = getattr(block, name)
            head_width = c.vision_width // c.vision_heads
            kernel_shape = (c.vision_width, c.vision_heads, head_width)
            bias_shape = (c.vision_heads, head_width)
            if name == "out":
                kernel_shape = (c.vision_heads, head_width, c.vision_width)
                bias_shape = (c.vision_width,)
            check_shape(attn[key]["kernel"], kernel_shape)
            check_shape(attn[key]["bias"], bias_shape)
            put(layer.kernel, attn[key]["kernel"].reshape(layer.kernel.shape))
            put(layer.bias, attn[key]["bias"].reshape(layer.bias.shape))
        linear(block.up, weights["MlpBlock_0"]["Dense_0"])
        linear(block.down, weights["MlpBlock_0"]["Dense_1"])
    norm(model.vision.norm, encoder["encoder_norm"])
    linear(model.vision.projection, img["head"])
    put(model.embedding, llm["embedder"]["input_embedding"])
    norm(model.vlm_norm, llm["final_norm"])

    for i, block in enumerate(model.blocks):
        weights = layer_at(llm["layers"], i, c.depth)
        experts = [(block.vlm, "")] if backbone_only else [(block.vlm, ""), (block.action, "_1")]
        for expert, suffix in experts:
            norm(expert.attn_norm, weights["pre_attention_norm" + suffix])
            norm(expert.ffn_norm, weights["pre_ffw_norm" + suffix])
            attn = weights["attn"]
            # OpenPI: [heads, width, head_dim]. Here: [width, heads * head_dim].
            width = expert.q.kernel.shape[0]
            q = attn["q_einsum" + suffix]["w"]
            kv = attn["kv_einsum" + suffix]["w"]
            out = attn["attn_vec_einsum" + suffix]["w"]
            check_shape(q, (c.heads, width, c.head_dim))
            check_shape(kv, (2, c.kv_heads, width, c.head_dim))
            check_shape(out, (c.heads, c.head_dim, width))
            q = q.transpose(1, 0, 2)
            k, v = kv
            put(expert.q.kernel, q.reshape(expert.q.kernel.shape))
            put(expert.k.kernel, k.transpose(1, 0, 2).reshape(expert.k.kernel.shape))
            put(expert.v.kernel, v.transpose(1, 0, 2).reshape(expert.v.kernel.shape))
            put(expert.out.kernel, out.reshape(expert.out.kernel.shape))
            mlp = weights["mlp" + suffix]
            put(expert.mlp.gate.kernel, mlp["gating_einsum"][0])
            put(expert.mlp.up.kernel, mlp["gating_einsum"][1])
            put(expert.mlp.down.kernel, mlp["linear"])

    if not backbone_only:
        norm(model.action_norm, llm["final_norm_1"])
        for ours, original in (("action_in", "action_in_proj"),
                               ("time_in", "time_mlp_in"), ("time_out", "time_mlp_out"),
                               ("action_out", "action_out_proj")):
            linear(getattr(model, ours), params[original])

    # Missing keys or bad shapes above leave the model unchanged.
    for variable, array in pending:
        variable[...] = jnp.asarray(array, dtype=variable.dtype)
    return len(pending)

# %% [markdown]
# ## 13. The paper's discrete objective and combined training
#
# ![Training recipe](figures/pi05_recipe.svg)
#
# For desired output tokens $y_0,\ldots,y_{R-1}$, teacher forcing supplies
# `BOS, y₀, …` as input and `y₀, …, EOS` as labels. Each response position sees
# the prefix and only its current/earlier **shifted inputs**, never its own label
# or future response tokens. Prefix tokens cannot read the response.
#
# Apply the VLM's final RMSNorm and a tied embedding head:
# $$z_r=\operatorname{RMS}_{v}(h_r)E^T,\quad
# \mathcal L_{\rm token}=-\frac{\sum_{b,r}m_{b,r}\log\operatorname{softmax}(z_{b,r})_{y_{b,r}}}
# {\max(1,\sum_{b,r}m_{b,r})}.$$
# The helper supports variable response lengths and excludes padding. EOS is a
# supervised target. Targets may be subtask text, web-task text, or discrete FAST
# action codes already mapped into the model vocabulary by a data adapter.
# **FAST is an action codec, not the state binning function.** We do not substitute
# uniform state bins for FAST's action compression/tokenization.
#
# The paper combines the objectives:
# $$\mathcal L=\mathcal L_{\rm token}+\alpha\mathcal L_{\rm flow}.$$
# Here CE is averaged over valid response tokens, and flow error over $B,H,D$.
# The paper reports α = 10; its private mixture/reduction details are not recreated
# by these synthetic examples. For α = 0, the code skips the continuous path.
#
# We evaluate the response and flow paths in **separate passes through shared
# parameters**. This makes it impossible for the flow loss to read teacher-forced
# FAST targets. It is a simple implementation of the two supervised objectives,
# not a claim of identical token packing/position indices to the paper's private
# joint-training pipeline. The released OpenPI flow forward remains unchanged.

# %%
def token_logits(model, observation, response_ids, response_mask):
    prefix, prefix_valid = model.embed_prefix(observation)
    ids = jnp.where(response_mask, response_ids, 0)
    response = (model.embedding[...][ids] * model.config.vlm_width ** 0.5).astype(model.dtype)
    x = jnp.concatenate((prefix, response), axis=1)
    valid = jnp.concatenate((prefix_valid, response_mask), axis=1)
    groups = jnp.concatenate((jnp.zeros(prefix.shape[1], jnp.int32),
                              1 + jnp.arange(response_ids.shape[1], dtype=jnp.int32)))
    mask = attention_mask(valid, groups)
    positions = jnp.cumsum(valid, axis=1) - 1
    for block in model.blocks:
        x, _ = block.prefill(x, positions, mask)
    x = model.vlm_norm(x[:, prefix.shape[1]:])
    # Tied language head: the same table used for token input embeddings.
    return x.astype(jnp.float32) @ model.embedding[...].T


def token_loss(model, batch, key=None):
    logits = token_logits(model, batch, batch["response_ids"], batch["response_mask"])
    labels = jnp.where(batch["response_mask"], batch["response_labels"], 0)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(log_probs, labels[..., None], axis=-1)[..., 0]
    valid = batch["response_mask"].astype(jnp.float32)
    return jnp.sum(nll * valid) / jnp.maximum(jnp.sum(valid), 1)


def joint_loss(model, batch, key, alpha=10.0, noise=None, time=None):
    """CE + alpha*flow. Separate passes prevent discrete-action target leakage."""
    ce = token_loss(model, batch)
    if alpha == 0:
        return ce  # Discrete pretraining need not supply continuous actions.
    return ce + alpha * flow_loss(model, batch, key, noise, time)

# %%
labels = token_targets([[7, 8], [9]], length=4, bos_id=1, eos_id=2)
multitask_batch = {**host_batch, **labels}
mb = jax.tree.map(jnp.asarray, multitask_batch)
recipe_config = TrainConfig(total_steps=3, warmup_steps=0, peak_lr=5e-4, final_lr=5e-4)
pretrained = Pi05(config, rngs=nnx.Rngs(21))
_, ce_history = train(pretrained, minibatches(multitask_batch, 2), recipe_config, seed=21,
                      loss_fn=token_loss)

# Start the action expert afresh; transfer only the pretrained vision/VLM.
posttrained = Pi05(config, rngs=nnx.Rngs(22))
nnx.update(posttrained.vision, nnx.state(pretrained.vision))
posttrained.embedding[...] = pretrained.embedding[...]
nnx.update(posttrained.vlm_norm, nnx.state(pretrained.vlm_norm))
for target, source_block in zip(posttrained.blocks, pretrained.blocks):
    nnx.update(target.vlm, nnx.state(source_block.vlm))
_, joint_history = train(posttrained, minibatches(multitask_batch, 2), recipe_config, seed=22,
                         loss_fn=joint_loss)
print("Token pretraining:", np.round(ce_history, 4))
print("Combined post-training:", np.round(joint_history, 4))
assert np.isfinite(ce_history + joint_history).all()

# %% [markdown]
# ## 14. High-level text, then low-level actions
#
# The paper factorizes behavior as
# $$\pi(A,\hat\ell\mid o,\ell)=\pi(A\mid o,\hat\ell)\,\pi(\hat\ell\mid o,\ell).$$
# First decode a semantic subtask from the current scene/task using the VLM.
# Then **replace the low-level prompt with that decoded subtask**, tokenize it
# with the current state, rebuild the prefix cache, and sample an action chunk.
# The same learned vision/VLM weights serve both stages. The high-level stage
# can run less often than action inference.
#
# The small greedy decoder below runs the VLM with a fixed response buffer and
# masks tokens after EOS. It recomputes text attention for clarity. This is separate
# from the efficient prefix KV cache used by the continuous flow sampler.
# The toy vocabulary is not a trained language model; the following IDs illustrate
# execution only. For real inference, decode with PaliGemma SentencePiece and use
# `tokenize_prompt(decoded_subtask, normalized_state, processor)` for the low-level
# prefix. Sampling actions without that reconditioning would not implement the
# hierarchical factorization.

# %%
def generate_tokens(model, observation, *, length, bos_id, eos_id, pad_id=0):
    """Fixed-length greedy decoder; includes EOS and masks everything after it."""
    if length < 1:
        raise ValueError("length must be positive")
    b = observation["token_ids"].shape[0]
    inputs = jnp.full((b, length), pad_id, jnp.int32).at[:, 0].set(bos_id)
    outputs = jnp.full_like(inputs, pad_id)
    output_mask = jnp.zeros((b, length), bool)
    finished = jnp.zeros((b,), bool)
    for i in range(length):
        visible = jnp.broadcast_to(jnp.arange(length) <= i, inputs.shape)
        logits = token_logits(model, observation, inputs, visible)
        token = jnp.argmax(logits[:, i], axis=-1).astype(jnp.int32)
        token = jnp.where(finished, pad_id, token)
        outputs = outputs.at[:, i].set(token)
        output_mask = output_mask.at[:, i].set(~finished)
        finished = finished | (token == eos_id)
        if i + 1 < length:
            inputs = inputs.at[:, i + 1].set(token)
    return outputs, output_mask

# %%
text_ids, text_valid = generate_tokens(posttrained, mb, length=4, bos_id=1, eos_id=2)
print("Greedy toy output IDs:", np.asarray(text_ids))
print("Valid generated positions:", np.asarray(text_valid))

# %% [markdown]
# ## 15. References
#
# - [π₀.₅: a Vision-Language-Action Model with Open-World Generalization](https://arxiv.org/abs/2504.16054)
# - [OpenPI — original implementation](https://github.com/Physical-Intelligence/openpi/tree/main)
# - [TorchTPU — native PyTorch on Google Cloud TPU](https://github.com/google-pytorch/torch_tpu)
#
# The neural architecture follows Physical Intelligence and its Big Vision-derived
# Gemma/SigLIP modules. See the [attribution notice](../pi0/NOTICE) and
# [Apache-2.0 license](../pi0/LICENSE).
