# PyTorch / native TorchTPU validation

Validated on 2026-11-28 using Python 3.12.13 and PyTorch 2.14.1 on macOS ARM64
CPU. Cross-framework checks used JAX 0.11.2, Flax 0.12.10, and Optax 0.2.8.
The backend integration follows the native `torch_tpu` API, including the
`tpu` device and `torch.compile` backend. It does not use PyTorch/XLA or TorchAX.

## Results

- The combined suite passes: **21 tests** (14 existing NNX/reference tests,
  7 new PyTorch tests). The shared OpenPI reference test also checks PyTorch.
- All **30 code cells** in the **49-cell** PyTorch notebook executed, with
  float32 outputs saved. The percent-format script also ran end to end.
- The entire script also completed with bfloat16 transformer compute on CPU.
- Float32 fixed-target loss: **3.41577 → 0.20486** in 20 optimizer updates.
  Bfloat16 fixed-target loss: **3.41922 → 0.20697**.
- Cached/full velocity maximum difference: **0.0** in both notebook runs.
- Exact checkpoint continuation reproduces the next sampled noise/time loss,
  model parameters, AdamW moments/counters, and EMA on the same device type.
- CPU AOTAutograd capture and backward match eager execution with fixed targets.
- A separate real Inductor-compiled CPU CLI run completed two training steps,
  sampled actions, and saved live/EMA weights and resumable training state.
- Notebook/script ASTs agree, and all **44 module definitions** match the
  modular implementation. Local Markdown links resolve. The new training
  diagram was rasterized with AppKit and visually inspected; the other four
  diagrams are shared with the reviewed NNX notebook.
- Both versions have 54,550 tiny parameters and 3,238,048,528 full parameters.
  The full PyTorch count uses meta tensors and does not allocate full weights.

## Numerical comparisons

Identical parameter layouts let tests copy NNX weights directly into torch.
Checks cover vision features, both expert outputs at each joint layer, final
velocity, loss, every parameter gradient, and multi-step Euler sampling.
Unused torch gradients (`None`) are compared with JAX zeros. The trainer
explicitly fills them with zeros before AdamW, preserving weight-decay behavior.

Float32 checks use atol/rtol 2e-5 for joint-layer/velocity outputs, 1e-5 for the
loss, atol 5e-5 / rtol 3e-4 for gradients, and 3e-5 for three-step samples.
This is numerical agreement, not bitwise equivalence between frameworks.

The actual vendored OpenPI SigLIP/Gemma test initializes small reference
modules, loads the same parameters through the torch OpenPI converter, and
compares final velocity and loss. It also checks backbone-only loading and
rejection of an incompatible head layout. This is separate from NNX-to-torch
parameter copying. No full pretrained checkpoint was downloaded.

An initial sampling check exposed different rounding when Python computed
flow time in float64. The torch sampler now computes the clock in float32,
matching the JAX loop. The original 3e-5 tolerance then passed unchanged.

## Commands

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests -q
.venv/bin/python tools/build_torch_notebook.py
.venv/bin/python tools/execute_notebook.py srcs/notebooks/pi0_torch.ipynb
PI0_DEVICE=cpu PI0_BF16=1 .venv/bin/python srcs/notebooks/pi0_torch.py
TORCHINDUCTOR_CACHE_DIR=/tmp/introvla-torchinductor \
  .venv/bin/python -m srcs.pi0.torch.run --device cpu --compile --steps 2 \
  --output /tmp/introvla-torch-smoke
```

## Hardware and scope

No TPU or CUDA device, native TorchTPU installation, real robot data, or
interactive Jupyter kernel was available. CPU checks do not establish TPU
operator coverage, compilation success, throughput, memory use, or numerical
parity. The notebook was executed using the plain-Python cell runner.

On a TPU host, install `requirements-torchtpu.txt` and run:

```bash
python -m srcs.pi0.torch.run --device tpu --compile --bf16 --steps 10
```

The implementation is single-device and keeps explicit dense attention and
ordinary layer loops for readability. It does not add distributed training or
activation rematerialization. Checkpoint continuation requires the original
training configuration, compute dtype, device type, execution mode, and next
batch; save the data-loader position and normalization metadata in the dataset
pipeline. Random seeds and compiled/eager random streams need not agree across
frameworks or devices.

Backend references: [setup](https://torchtpu.readthedocs.io/en/latest/get_started_on_a_vm/),
[API](https://torchtpu.readthedocs.io/en/latest/api_reference/), and
[compilation example](https://torchtpu.readthedocs.io/en/latest/case_studies_muse_glimmer_30b_training/).
