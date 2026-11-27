# π₀ NNX validation

Validated on 2026-11-28 with Python 3.12.13, JAX 0.11.2, Flax 0.12.10,
Optax 0.2.8 and a CPU device on macOS ARM64. Dependency downloads were
unavailable in this session; verification used already-cached packages.

## Results

- **14 tests passed** with `python -m pytest tests -q`.
- **All 30 code cells executed**, with outputs saved in the 49-cell notebook.
  The percent-format `.py` also ran successfully as a complete Python script.
- The notebook and its Jupytext source have identical Python syntax trees;
  all relative links resolve. Jupytext itself and an interactive Jupyter
  kernel were not available, so execution used the documented plain-Python
  cell runner rather than `nbclient` or Jupytext's CLI.
- All five SVG figures were rasterized and visually inspected. Browser
  preview was unavailable, so rendering used macOS AppKit.
- Fixed-target optimization loss: **3.77693 → 0.19326** after 20 updates.
- Notebook cache/full velocity maximum difference: **0.0** in float32.
- Restoring a training checkpoint reproduced the next update exactly when
  supplied the same next batch and PRNG key.
- The CLI completed a two-step training/sample/save run, writing live and EMA
  weights, resumable numerical training state, and sampled actions.
- The tiny configuration has **54,550 parameters**. Abstract initialization
  counted **3,238,048,528 parameters** for the full configuration without
  allocating full-size parameter buffers.

## Reference comparisons

`test_openpi_reference.py` loads the actual vendored `siglip.py`, `gemma.py`,
and `lora.py`. It removes imports for unrelated runtime typing and distributed
sharding; sharding constraints are identity on the CPU, and the two einops
reshape expressions are supplied as equivalent explicit reshapes. Neural
computations are unchanged. Using identical small weights, it checks:

- every parameter is covered by the explicit OpenPI conversion map;
- the SigLIP patch features agree;
- both expert outputs agree after every joint layer (atol/rtol 3e-5);
- the full joint-transformer velocity agrees (atol/rtol 4e-5);
- the resulting scalar flow loss agrees (atol 1e-5).

Other tests compare mask/RoPE/time functions directly to local OpenPI,
compare grouped attention to an independent NumPy calculation, and check
padding invariance, flow signs/endpoints, the shifted-beta law, cache/full
sampling agreement, finite nonzero gradients, and bfloat16 forward execution.
The review added explicit checks of both attention output slices, residual
identity, interlayer information flow, zero gradients in the unused final VLM
branch, float32 parameters/loss/sampling with JAX x64 enabled, and rejection of
incompatible checkpoint head layouts or layer counts without changing weights.
Checkpoint resume compares live parameters, optimizer state, EMA, and loss.

The notebooks were reviewed in two passes for correctness and clarity.
All 33 module definitions match the notebook's syntax trees; all 11 local
Markdown links resolve. All five SVGs parse and were visually checked again.

## Limits

No pretrained full-size checkpoint, real robotics dataset, TPU, CUDA device,
or robot/environment was used. Numerical tests establish the checked
architecture and computation, not the paper's learned performance or
accelerator memory/performance. The deliberately minimal trainer omits the
paper's dataset-mixture pipeline and production sharding/rematerialization.

The gradient-norm metric now uses `optax.tree.norm`; the final test run emits
no deprecation warnings.
The full-size converter was validated structurally/numerically on small
OpenPI modules, not on downloaded production weights.
