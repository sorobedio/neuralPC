"""Build the PyTorch/TorchTPU notebook with the NNX notebook's lesson structure.

Mathematical prose/figures are shared; code definitions come literally from
srcs/pi0/torch. No JAX or Flax import is needed to execute the resulting notebook.
"""

import ast
import copy
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'srcs/notebooks/pi0_torch'
source = json.loads((ROOT / 'srcs/notebooks/pi0_nnx.ipynb').read_text())
cells = copy.deepcopy(source['cells'])


def code(index, text):
    cells[index] = {'cell_type': 'code', 'metadata': {}, 'source': textwrap.dedent(text).strip() + '\n',
                    'execution_count': None, 'outputs': []}


def definitions(file, *names):
    text = (ROOT / 'srcs/pi0' / file).read_text()
    chunks = []
    for node in ast.parse(text).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and (not names or node.name in names):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            chunks.append('\n'.join(text.splitlines()[start:node.end_lineno]))
    return '\n\n\n'.join(chunks)


# The two notebooks intentionally follow the same 49-cell lesson structure.
assert len(cells) == 49 and cells[24]['source'].startswith('## 6. Two experts')
for cell in cells:
    if cell['cell_type'] == 'markdown':
        text = cell['source'].replace('JAX / Flax NNX', 'PyTorch / native TorchTPU')
        text = text.replace('srcs/pi0/jax/', 'srcs/pi0/torch/').replace('tools/build_notebook.py', 'tools/build_torch_notebook.py')
        text = text.replace('requirements-nnx.txt', 'requirements-torch.txt')
        text = text.replace("Explicit dtypes preserve this contract even when JAX's global x64 option is enabled.",
                            'Explicit dtypes preserve this contract even if the default torch dtype is float64.')
        text = text.replace('figures/training.svg', 'figures/training_torch.svg')
        text = text.replace('This educational NNX implementation', 'This educational PyTorch implementation')
        cell['source'] = text

cells[0]['source'] = cells[0]['source'].replace(
    'The default execution uses small random weights and synthetic data on CPU.',
    'The default execution uses small random weights and synthetic data.\nIt selects a native TPU or CUDA device when available, otherwise CPU.')
old_setup = '''The implementation uses `nnx.Module`, `nnx.Param`, `nnx.List`, `nnx.jit` and
`nnx.value_and_grad`. There is no Linen bridge or Hugging Face model wrapper.'''
new_setup = '''The implementation uses `nn.Module`, `nn.Parameter`, `nn.ModuleList`,
`loss.backward()` and `torch.optim.AdamW`. Every neural module is defined here.

On a TPU host, install the native backend into a separate environment:

```bash
pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
pip install numpy jupytext jupyterlab
```

TorchTPU registers the `"tpu"` device when PyTorch starts. Choose it with
`PI0_DEVICE=tpu`, or keep `auto` below. The numerical loss/forward can use
`torch.compile(..., backend="tpu", dynamic=False)`; backward uses autograd.
CPU/CUDA use the same code, with `"inductor"` for optional compilation.
The optimizer and EMA updates remain explicit. This is a single-device lesson.

Keep fixed batch, camera, text, and action shapes to reuse compiled graphs.
Move inputs to the selected device once per batch; read scalars only when
logging. We use explicit compute dtypes instead of an outer autocast context,
so normalization/attention reductions and robotics projections stay float32.
Set `PI0_BF16=1` for bfloat16 transformer compute; parameters stay float32.

See [TorchTPU setup](https://torchtpu.readthedocs.io/en/latest/get_started_on_a_vm/)
and the [execution model](https://torchtpu.readthedocs.io/en/latest/torchtpu_execution_model/).'''
assert old_setup in cells[1]['source']
cells[1]['source'] = cells[1]['source'].replace(old_setup, new_setup)
code(2, '''
from dataclasses import dataclass, replace, asdict
from pathlib import Path
import copy
import json
import math
import os
import tempfile
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
''')
cells[2]['source'] += '\n\n' + definitions('torch/runtime.py') + '''


device = select_device(os.environ.get("PI0_DEVICE", "auto"))
compute_dtype = torch.bfloat16 if os.environ.get("PI0_BF16", "0") == "1" else torch.float32
compiled = os.environ.get("PI0_COMPILE", "1" if device.type == "tpu" else "0") == "1"
seed_everything(0, device)
if device.type == "cpu":
    torch.set_num_threads(1)  # Small examples avoid CPU thread-launch overhead.
print("PyTorch", torch.__version__, "device", device, "compute dtype", compute_dtype)
'''
code(3, definitions('config.py'))
code(4, 'config = Config.tiny()\nprint(config)')
code(6, definitions('data.py'))
code(7, '''
host_batch = synthetic_batch(config, batch_size=2, cameras=2, seed=0)
validate_batch(host_batch, config)
batch = to_device(host_batch, device)
for name, value in batch.items():
    print(f"{name:12s} {str(tuple(value.shape)):20s} {value.dtype} {value.device}")
''')
code(9, definitions('torch/modules.py', 'lecun_normal_', 'Linear', 'LayerNorm', 'RMSNorm'))
code(11, definitions('torch/modules.py', 'GatedMLP'))
code(13, definitions('torch/modules.py', 'time_embedding', 'rope'))
code(15, definitions('torch/modules.py', 'attention_mask'))
code(16, '''
valid = torch.ones(1, 5, dtype=torch.bool, device=device)
groups = torch.tensor([0, 0, 1, 2, 2], device=device)
print("Queries are rows, keys are columns:")
print(attention_mask(valid, groups)[0].int().cpu())
''')
code(18, definitions('torch/modules.py', 'attention'))
for index, name in [(20, 'PatchEmbedding'), (21, 'VisionBlock'), (22, 'VisionEncoder')]:
    code(index, definitions('torch/vision.py', name))
code(23, '''
vision_demo = VisionEncoder(config, dtype=compute_dtype).to(device)
print("Vision tokens:", tuple(vision_demo(batch["images"]).shape))
''')
code(25, definitions('torch/modules.py', 'Expert'))
code(26, definitions('torch/modules.py', 'JointBlock'))
code(28, '''
# Trace both branches in float32 so this check is independent of the demo dtype.
joint = JointBlock(config).to(device)
prefix_demo = torch.randn(2, 3, config.vlm_width, device=device)
suffix_demo = torch.randn(2, 1 + config.horizon, config.action_width, device=device)
n_prefix = prefix_demo.shape[1]
n_tokens = n_prefix + suffix_demo.shape[1]
positions_demo = torch.arange(n_tokens, device=device).expand(2, -1)
groups_demo = torch.tensor([0] * n_prefix + [1] + [2] * config.horizon, device=device)
mask_demo = attention_mask(torch.ones(2, n_tokens, dtype=torch.bool, device=device), groups_demo)
with torch.no_grad():
    pq, pk, pv = joint.vlm.project(prefix_demo, positions_demo[:, :n_prefix])
    sq, sk, sv = joint.action.project(suffix_demo, positions_demo[:, n_prefix:])
    keys, values = torch.cat((pk, sk), dim=1), torch.cat((pv, sv), dim=1)
    joined = attention(torch.cat((pq, sq), dim=1), keys, values, mask_demo)
    torch.testing.assert_close(joined[:, :n_prefix], attention(pq, keys, values, mask_demo[:, :n_prefix]))
    torch.testing.assert_close(joined[:, n_prefix:], attention(sq, keys, values, mask_demo[:, n_prefix:]))
    prefix_next, suffix_next = joint(prefix_demo, suffix_demo, positions_demo, mask_demo)
    torch.testing.assert_close(prefix_next, joint.vlm.finish(prefix_demo, joined[:, :n_prefix]))
    torch.testing.assert_close(suffix_next, joint.action.finish(suffix_demo, joined[:, n_prefix:]))
print("Joint attention output:", tuple(joined.shape))
print("VLM output -> next layer:", tuple(prefix_next.shape))
print("State/action output -> next layer:", tuple(suffix_next.shape))
''')
code(30, definitions('torch/model.py', 'Pi0'))
code(31, '''
seed_everything(0, device)
model = Pi0(config, dtype=compute_dtype).to(device)
noise = torch.randn_like(batch["actions"])
time = torch.tensor([0.25, 0.75], dtype=torch.float32, device=device)
with torch.no_grad():
    velocity = model(batch, noise, time)
print("Velocity:", tuple(velocity.shape), velocity.dtype)
print("Tiny model parameters:", sum(p.numel() for p in model.parameters()))

# Meta tensors describe shapes without allocating full-size weight buffers.
with torch.device("meta"):
    full_shape = Pi0(Config())
print(f"Full model parameters: {sum(p.numel() for p in full_shape.parameters()):,}")
''')
code(33, definitions('torch/model.py', 'flow_inputs', 'sample_training_time', 'flow_loss'))
code(34, '''
noisy_actions, target_velocity = flow_inputs(batch["actions"], noise, time)
torch.testing.assert_close(flow_inputs(batch["actions"], noise, torch.zeros_like(time))[0], batch["actions"])
torch.testing.assert_close(flow_inputs(batch["actions"], noise, torch.ones_like(time))[0], noise)
with torch.no_grad():
    loss = flow_loss(model, batch, noise, time)
print("Initial fixed-noise loss:", loss.item())
''')
old_training = '''NNX handles autodiff and model updates; Optax owns explicit optimizer state.
This uses the same NNX primitives across optimizer API revisions. Every step
splits a fresh PRNG key and resamples noise/time. We do not freeze the backbone.'''
new_training = '''PyTorch autograd computes gradients; AdamW owns the optimizer moments.
Every step draws fresh noise/time from the device RNG. We do not freeze the
backbone. The checkpoint records the CPU and selected accelerator RNG states.
For parameters disconnected from the loss, PyTorch returns `grad=None`; we
replace it with zero so AdamW decay matches the NNX implementation's behavior.
`clip_grad_norm_` adds a small epsilon to its norm denominator, so tiny rounding
differences from the NNX clipping formula are expected.'''
assert old_training in cells[35]['source']
cells[35]['source'] = cells[35]['source'].replace(old_training, new_training)
code(36, definitions('torch/train.py'))
code(37, '''
train_config = TrainConfig(total_steps=12, warmup_steps=2, peak_lr=1e-3, final_lr=1e-4)
training_state, losses = train(
    model, minibatches(host_batch, batch_size=2, seed=3), train_config, seed=4, compiled=compiled,
)
print("First four stochastic losses:", np.round(losses[:4], 4))
print("Last four stochastic losses: ", np.round(losses[-4:], 4))
assert np.isfinite(losses).all()
''')
code(39, '''
seed_everything(11, device)
diagnostic_model = Pi0(config, dtype=compute_dtype).to(device)
diagnostic_optimizer = torch.optim.Adam(diagnostic_model.parameters(), lr=2e-3, foreach=False)
with torch.no_grad():
    before = flow_loss(diagnostic_model, batch, noise, time).item()
for _ in range(20):
    diagnostic_optimizer.zero_grad(set_to_none=True)
    diagnostic_loss = flow_loss(diagnostic_model, batch, noise, time)
    diagnostic_loss.backward()
    diagnostic_optimizer.step()
with torch.no_grad():
    after = flow_loss(diagnostic_model, batch, noise, time).item()
print(f"Fixed-target loss: {before:.5f} → {after:.5f}")
assert after < before
''')
code(41, definitions('torch/model.py', 'sample_actions'))
code(42, '''
evaluation_model = copy.deepcopy(model).eval()
evaluation_model.load_state_dict(training_state["ema"])
with torch.no_grad():
    cache, prefix_valid = evaluation_model.prefill(batch)
    full_velocity = evaluation_model(batch, noisy_actions, time)
    cached_velocity = evaluation_model.decode(batch, noisy_actions, time, cache, prefix_valid)
    print("Cache/full maximum error:", (full_velocity - cached_velocity).abs().max().item())
    tolerance = 3e-5 if compute_dtype == torch.float32 else 3e-2
    torch.testing.assert_close(full_velocity, cached_velocity, atol=tolerance, rtol=tolerance)
    sampled = sample_actions(evaluation_model, batch, num_steps=10)
print("Sampled action chunk:", tuple(sampled.shape))
assert torch.isfinite(sampled).all().item()
''')
cells[43]['source'] = '''## 11. Checkpoints and an explicit resume step

Save the model, optimizer moments, EMA, completed step count, original schedule,
and CPU/device RNG states. The helper uses `torch.save` and restricted
`torch.load(..., weights_only=True)` with tensors and simple metadata.
Architecture, parameter names/shapes, schedule, compute dtype, and device type
are checked when resuming training. Keep data-loader position and preprocessing
statistics in the dataset pipeline; they are external to the network.

The example resumes on the **same next batch and device type**. Restoring RNG
state reproduces the next noise/time draws; optimizer state restores the
moments, and the saved step selects the next learning rate. We compare the loss,
live parameters, optimizer state, and EMA exactly. Cross-device/backend changes
need not reproduce identical random numbers or numerical results.
'''
code(44, definitions('torch/checkpoint.py'))
code(45, '''
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "training.pt"
    save_checkpoint(path, model, training_state, train_config)
    step = training_state["step"]
    original_loss = train_step(model, training_state["optimizer"], training_state["ema"],
                               batch, train_config, step)["loss"]

    restored_model = Pi0(config, dtype=compute_dtype).to(device)
    restored_optimizer = make_optimizer(restored_model, train_config)
    restored_state = load_checkpoint(path, restored_model, restored_optimizer, train_config)
    resumed_loss = train_step(restored_model, restored_optimizer, restored_state["ema"],
                              batch, train_config, restored_state["step"])["loss"]
    torch.testing.assert_close(original_loss, resumed_loss, atol=0, rtol=0)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, restored_model.state_dict()[name], atol=0, rtol=0)
        torch.testing.assert_close(training_state["ema"][name], restored_state["ema"][name], atol=0, rtol=0)
    original_opt = training_state["optimizer"].state_dict()["state"]
    restored_opt = restored_optimizer.state_dict()["state"]
    for key, values in original_opt.items():
        for name, value in values.items():
            torch.testing.assert_close(value, restored_opt[key][name], atol=0, rtol=0)
    training_state["step"] = step + 1
    print("Checkpoint restored; loss, model, optimizer and EMA match exactly.")
''')
cells[46]['source'] = cells[46]['source'].replace('our explicit modules', 'these explicit PyTorch modules')
cells[46]['source'] = cells[46]['source'].replace(
    'full_model = Pi0(Config(), rngs=nnx.Rngs(0), dtype=jnp.bfloat16)',
    'full_model = Pi0(Config(), dtype=torch.bfloat16).to(device)')
cells[46]['source'] = cells[46]['source'].replace(
    'This conversion has been tested against randomly initialized small OpenPI\nmodules, including the final velocity and loss.',
    'Small-model tests compare identical weights against OpenPI and the NNX version,\nincluding velocity, loss, and gradients.')
code(47, definitions('torch/openpi_weights.py'))
cells[48]['source'] = cells[48]['source'].replace(
    '\nThis educational',
    '\n- [TorchTPU — native PyTorch on Google Cloud TPU](https://github.com/google-pytorch/torch_tpu)\n\nThis educational')

# One framework-specific label; the architecture diagrams are shared unchanged.
figure = ROOT / 'srcs/notebooks/figures/training.svg'
figure.with_name('training_torch.svg').write_text(figure.read_text().replace('nnx.value_and_grad', 'loss.backward()'))
metadata = copy.deepcopy(source['metadata'])
metadata.pop('execution', None)
for i, cell in enumerate(cells):
    cell['id'] = f'pi0-torch-{i:03d}'
notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': metadata, 'cells': cells}
OUT.with_suffix('.ipynb').write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')
header = (ROOT / 'srcs/notebooks/pi0_nnx.py').read_text().split('# %% [markdown]')[0].rstrip()
chunks = [header]
for cell in cells:
    if cell['cell_type'] == 'markdown':
        chunks.append('# %% [markdown]\n' + '\n'.join('# ' + line if line else '#' for line in cell['source'].rstrip().splitlines()))
    else:
        chunks.append('# %%\n' + cell['source'].rstrip())
OUT.with_suffix('.py').write_text('\n\n'.join(chunks) + '\n')
print(f'Wrote {len(cells)} cells to {OUT}')
