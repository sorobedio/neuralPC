# π₀.₅ validation

Validated on 2026-11-28 on macOS ARM64 CPU with Python 3.12.13,
JAX 0.11.2, Flax 0.12.10, Optax 0.2.8, and PyTorch 2.14.1.

## Delivered lessons

- [JAX/Flax NNX notebook](../srcs/notebooks/pi05_nnx.ipynb) and [Jupytext](../srcs/notebooks/pi05_nnx.py).
- [PyTorch/native TorchTPU notebook](../srcs/notebooks/pi05_torch.ipynb) and [Jupytext](../srcs/notebooks/pi05_torch.py).
- Explicit changed modules under `srcs/pi05/`; unchanged primitives shared with `srcs/pi0/`.
- Four new SVG diagrams: architecture, adaptive normalization/residuals, masks, and training/inference.

The released OpenPI-compatible action path and the paper-level teaching
extensions are distinguished. Token-loss/decoding helpers use the same VLM
weights but separate response/flow passes; they do not claim to reproduce
private token packing, FAST codecs, task formatting, or training mixtures.

## Results

- **29 tests pass** across the combined π₀ and π₀.₅ suite. Eight tests are new
  π₀.₅ tests; existing π₀ tests still pass.
- Both 55-cell notebooks executed **all 34 code cells**, with outputs saved.
- Torch notebook also completed end to end with bfloat16 compute on CPU.
- The entire torch notebook also completed with real Inductor compilation
  enabled, including the token and combined-loss training paths.
- Fixed-target flow loss after 20 updates: NNX **2.45603 → 0.38538**;
  torch float32 **3.00561 → 0.33111**; torch bfloat16 **3.00728 → 0.32740**.
- Both notebooks execute short token-pretraining and combined-loss training
  examples, transfer only the pretrained backbone into a fresh action expert,
  and run greedy decoding with EOS/padding masks.
- Both report **0.0** cached/full velocity maximum difference in their example.
- Both reproduce the next checkpointed update exactly, including optimizer
  and EMA state. Torch also restores device RNG state.
- JAX and real Inductor-compiled torch CPU CLI runs completed two training
  steps, action sampling, and checkpoint/EMA output.
- All new model definitions match notebook ASTs: 23 π₀.₅-specific definitions
  in NNX and 26 in torch, plus the inline shared primitives. Notebook and
  percent-script ASTs agree, and local links resolve.
- All four SVGs were rendered with AppKit and visually inspected. The action
  residual diagram uses separate bypass paths for x and y.
- Tiny model: **58,182 parameters**. Full shape-only/meta initialization:
  **3,353,433,872 parameters**, without allocating full parameter buffers.

## Reference and numerical checks

`tests/test_pi05.py` loads the actual vendored OpenPI Gemma and SigLIP modules
through the same small reference harness used by the π₀ tests. It preserves
neural calculations while replacing unrelated runtime type checks, sharding
constraints, and two reshape expressions.

The reference initializes adaptive Gemma, then assigns nonzero modulation
kernels/biases before comparison. Testing only zero-initialized gates would
hide errors in action attention and FFNs. With identical loaded weights, tests
compare both expert outputs layer by layer, the final adaptive norm/velocity,
and flow loss against OpenPI. Flow and token/combined paths are compared
between NNX and torch, including all parameter gradients and Euler sampling.

Additional checks cover:

- zero-gate identity, nonzero first-step gate gradients, and unused final-gate gradients;
- state entering through token IDs rather than the raw state array;
- prefix caching with missing cameras/text padding;
- isolation of discrete targets from flow predictions;
- autoregressive response causality, masked CE, empty-target loss, and EOS stopping;
- exact state quantization/prompt tokenization against OpenPI's tokenizer method;
- quantile-normalization inversion and shifted teacher-forcing targets;
- backbone-only loading and malformed adaptive weights rejected before mutation;
- bfloat16 gradients in both frameworks and full-graph AOTAutograd of combined loss.

Float32 reference tolerances are 3e-5 for layer outputs, 4e-5 for final velocity
and three-step cross-framework sampling, and 1e-5 for reference flow loss.
Combined-loss gradients (which include alpha=10) use atol 2e-4 / rtol 5e-4.
Random initialization and random-number streams differ between frameworks;
comparisons use identical weights, noise, and time.

## Commands

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests -q
.venv/bin/python tools/build_pi05_figures.py
.venv/bin/python tools/build_pi05_notebooks.py
.venv/bin/python tools/execute_notebook.py srcs/notebooks/pi05_nnx.ipynb
.venv/bin/python tools/execute_notebook.py srcs/notebooks/pi05_torch.ipynb
PI0_DEVICE=cpu PI0_BF16=1 .venv/bin/python srcs/notebooks/pi05_torch.py
PI0_DEVICE=cpu PI0_COMPILE=1 TORCHINDUCTOR_CACHE_DIR=/tmp/introvla-torchinductor \
  .venv/bin/python srcs/notebooks/pi05_torch.py
.venv/bin/python -m srcs.pi05.jax.run --steps 2 --output /tmp/introvla-pi05-jax-smoke
TORCHINDUCTOR_CACHE_DIR=/tmp/introvla-torchinductor \
  .venv/bin/python -m srcs.pi05.torch.run --device cpu --compile --steps 2 \
  --output /tmp/introvla-pi05-torch-smoke
```

## Limits

No TPU/CUDA hardware, native TorchTPU installation, full pretrained checkpoint,
real robot dataset, or interactive Jupyter renderer was used. TorchTPU follows
the already-checked native `tpu` device and compile API, but CPU verification
does not establish TPU operator support, performance, or numerical behavior.
Notebook cells were executed with the plain-Python runner; SVGs were rendered
separately. The code is deliberately single-device and does not add sharding,
fused attention, or activation rematerialization.

The paper's pretraining mixture, FAST training/codec assets, high-level prompt
formats, and learned generalization are not recreated by synthetic examples.
The notebook explicitly explains re-tokenizing a predicted subtask before
low-level action inference; toy token IDs are not real semantic robot commands.

Sources: local `papers/2504.16054v1.pdf` (Section IV, Appendix E),
`openpi/src/openpi/models/{pi0,pi0_config,gemma,tokenizer}.py`, and OpenPI's
normalization/model transforms. Public links are included in both notebooks.
