"""Build self-contained pi0.5 lessons in NNX and native TorchTPU style.

Unchanged basic layers are copied from pi0. The new modules and explanations
are explicit; neither notebook imports a hidden network implementation.
"""

import ast
import copy
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'srcs/notebooks'


def definitions(path, *names):
    source = (ROOT / 'srcs' / path).read_text()
    chunks = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and (not names or node.name in names):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            chunks.append('\n'.join(source.splitlines()[start:node.end_lineno]))
    return '\n\n\n'.join(chunks)


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'source': textwrap.dedent(text).strip() + '\n',
            'execution_count': None, 'outputs': []}


def markdown(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': textwrap.dedent(text).strip() + '\n'}


for backend, suffix in [('jax', 'nnx'), ('torch', 'torch')]:
    original = json.loads((BASE / f'pi0_{suffix}.ipynb').read_text())
    cells = copy.deepcopy(original['cells'])
    assert len(cells) == 49
    framework = 'JAX / Flax NNX' if backend == 'jax' else 'PyTorch / native TorchTPU'
    cells[0] = markdown(r'''
# Playing with VLA from paper to code
### π₀.₅ — FRAMEWORK

This lesson builds π₀.₅ and explains each change from π₀ beside its code.
It follows [the π₀.₅ paper](https://arxiv.org/abs/2504.16054), especially
Section IV and Appendix E, and [OpenPI](https://github.com/Physical-Intelligence/openpi/tree/main).

| Component | π₀ | π₀.₅ |
|---|---|---|
| Robot state | One continuous action-expert token | Discretized state written into the text prefix |
| Flow time | Concatenated with each action embedding | Separate time MLP conditions adaptive RMSNorm |
| Action residuals | Ordinary addition | Learned time-dependent gates multiply each update |
| Final action norm | Ordinary RMSNorm | Adaptive RMSNorm; its gate output is unused |
| Released policy mask | Prefix / state / actions | Prefix including state / actions |
| OpenPI default text capacity | 48 | 200 |
| Paper training | Flow-based action learning | Discrete pretraining, then token + flow post-training |

The SigLIP encoder, Gemma VLM, shared attention, action horizon, and velocity
objective remain. Full dimensions follow OpenPI: VLM width 2048, action width
1024, 18 joint layers, 8 query heads, one KV head, head width 256, and 50 actions.
Appendix E's head-count entry says 18; the executable OpenPI configuration uses 8.

![Pi0.5 architecture](figures/pi05_architecture.svg)

Sections 1–12 implement the released **low-level flow policy**. Sections 13–14
add explicit teaching implementations of the paper's token objective and
hierarchical inference. OpenPI's released `pi05` policy path does not itself
implement that full pretraining recipe. The examples use small random weights
and synthetic data; the paper's learned behavior requires trained weights/data.

Every neural module is defined inline, including the unchanged basic layers.
The modular version is in `srcs/pi05/BACKEND/`, sharing unchanged primitives
with `srcs/pi0/BACKEND/`. The notebook is built by `tools/build_pi05_notebooks.py`.
'''.replace('FRAMEWORK', framework).replace('BACKEND', backend))
    cells[1]['source'] = cells[1]['source'].replace('Full π₀ value', 'Full π₀.₅ value').replace(
        'at most 48 in OpenPI\'s default', 'at most 200 in OpenPI\'s default')
    cells[17]['source'] = cells[17]['source'].replace('Full π₀ has', 'Full π₀.₅ has')
    cells[19]['source'] = cells[19]['source'].replace('this π₀ forward', 'this π₀.₅ forward')
    cells[3] = code(definitions('pi05/config.py'))
    cells[8]['source'] += ('\nThese are the unchanged vision and VLM norms. The action expert uses the\n'
                           'adaptive normalization introduced in Section 6.\n')
    cells[5] = markdown(r'''
## 2. State is now text in the prefix

The array boundary remains images `[B,C,S,S,3]`, image masks `[B,C]`, token IDs
and masks `[B,L]`, and normalized action targets `[B,H,D]`. The raw `state`
array can remain in a batch for data adapters, but **the neural network does
not read it directly**. Re-tokenize the state whenever it changes.

Fit per-coordinate quantiles on the training split, separately for state and
actions. With training quantiles $q_{.01},q_{.99}$, OpenPI uses
$$\tilde q=2\frac{q-q_{.01}}{q_{.99}-q_{.01}+10^{-6}}-1.$$
The helper is invertible with the same statistics. Values outside the quantile
range can exceed $[-1,1]$; the released transform does not clip them.
Normalize real coordinates first. In the default OpenPI model-transform order,
state tokenization happens before state/action padding to dimension 32.

The tokenizer places 256 bins between -1 and 1, converts bin numbers to decimal
strings, and then runs the existing PaliGemma SentencePiece tokenizer:

```text
Task: pick up the cup, State: 0 128 255;\nAction:
```

A number such as `128` is **text**, not a new state embedding-table index.
The exact helper retains OpenPI's boundary behavior: -1 → 0, 0 → 128,
1 → 255, below -1 → -1, above 1 → 255. A long state/prompt may be truncated;
choose sufficient text capacity and use the checkpoint's original preprocessing.
Some task-specific OpenPI configurations disable discrete state input; this
lesson implements the default state-conditioned π₀.₅ path.

RGB remains resized/letterboxed float32 in $[-1,1]$. Action chunks stay within
an episode, and this example repeats the last action at episode boundaries.
Synthetic IDs below only exercise shapes; use the real tokenizer for real data.
''')
    cells[6] = code(definitions('pi0/data.py', 'pad_last_dimension', 'action_chunks', 'validate_batch',
                               'synthetic_batch', 'minibatches') + '\n\n' + definitions('pi05/data.py'))
    cells[7]['source'] += '\nprint(format_prompt("pick_up the cup", np.array([-1., 0., 1.])))\n'
    cells[12]['source'] = cells[12]['source'].replace(
        'This embedding enters the action projection MLP, not RMSNorm. Adaptive RMSNorm\nbelongs to π₀.₅ and is intentionally absent here.',
        'This embedding now enters a separate time MLP. Its output conditions every\nadaptive action-expert norm; it is not concatenated to action-token features.')
    cells[14] = markdown(r'''
### Two attention blocks in the released policy

![Policy and paper masks](figures/pi05_masks.svg)

Assign group 0 to all image/task/state prefix tokens and group 1 to every
noisy-action token. The same mask function still applies:
$$M_{b,i,j}=\mathrm{valid}_{b,i}\land\mathrm{valid}_{b,j}\land[g_j\le g_i].$$
Prefix tokens attend bidirectionally within the prefix. All actions see the
prefix and every action token. There is no separate state-token row.
The prefix is independent of flow time and noisy actions, so its K/V can be
cached, now including the state text. Padded query outputs are ignored;
masked keys prevent padding from affecting valid tokens.
''')
    if backend == 'jax':
        cells[16] = code('''
valid = jnp.ones((1, 5), dtype=bool)
groups = jnp.array([0, 0, 0, 1, 1])
print("Queries are rows, keys are columns:")
print(attention_mask(valid, groups)[0].astype(jnp.int32))
''')
    else:
        cells[16] = code('''
valid = torch.ones(1, 5, dtype=torch.bool, device=device)
groups = torch.tensor([0, 0, 0, 1, 1], device=device)
print("Queries are rows, keys are columns:")
print(attention_mask(valid, groups)[0].int().cpu())
''')
    cells[24] = markdown(r'''
## 6. Adaptive RMSNorm and gated action residuals

![Adaptive action block](figures/pi05_adaptive.svg)

For each action-expert normalization layer, let $c\in\mathbb R^{B\times d_a}$
be the time condition. An independent learned projection produces three vectors:
$$[s,b,g]=cW_m+b_m,\qquad W_m\in\mathbb R^{d_a\times3d_a}.$$
Broadcast them over the $H$ action tokens and compute
$$R(x)=\frac{x}{\sqrt{\operatorname{mean}(x^2)+10^{-6}}},\qquad
\operatorname{adaRMS}(x,c)=(1+s)\odot R(x)+b.$$
There is no additional learned ordinary RMS scale in this adaptive branch.
The output gate $g$ is a **raw vector**, not a sigmoid or softmax probability.

The VLM still uses ordinary RMSNorm and ordinary residual additions. Each
expert projects its own Q/K/V; RoPE rotates Q/K. Concatenate along tokens,
apply one masked attention, and split its output by query rows:
$$O=\operatorname{Attention}([Q_v;Q_a],[K_v;K_a],[V_v;V_a]),\quad
O_v=O[:,:T_v],\quad O_a=O[:,T_v:].$$
**Both slices are used.** The VLM finishes its ordinary block. The action
expert uses its attention gate and a separate FFN norm/gate:
$$y=x+g_{\rm attn}\odot(O_aW_{o,a}),$$
$$x'=y+g_{\rm ffn}\odot\operatorname{MLP}(\operatorname{adaRMS}_{\rm ffn}(y,c)).$$
Both updated streams enter the next joint layer. As in π₀, action attention
reads the incoming VLM layer's K/V; its MLP output affects the following layer.
Every layer/norm has separate modulation weights, but receives the same $c(t)$.

OpenPI initializes all modulation kernels and biases to **zero**. Initially,
$s=b=g=0$, so the action blocks are identity maps. Gate parameters can learn
on the first update even though gated attention/MLP weight gradients initially
vanish. This is why nonzero-gate tests are necessary when verifying attention.
The final adaptive norm uses its scale/shift and discards its gate; it is not
another gated residual block.
''')
    cells[25] = code(definitions(f'pi0/{backend}/modules.py', 'Expert') + '\n\n' +
                     definitions(f'pi05/{backend}/modules.py', 'AdaptiveRMSNorm', 'ActionExpert'))
    cells[26] = code(definitions(f'pi05/{backend}/modules.py', 'JointBlock'))
    cells[27] = markdown('''
### Check initialization and both attention outputs

First check the identity action block at zero initialization. Then open the
attention gate in this isolated demonstration block and verify both output
slices. The actual policy below is initialized separately with zero modulation.
''')
    if backend == 'jax':
        cells[28] = code('''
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
''')
    else:
        cells[28] = code('''
joint = JointBlock(config).to(device)
p = torch.randn(2, 3, config.vlm_width, device=device)
s = torch.randn(2, config.horizon, config.action_width, device=device)
c = torch.ones(2, config.action_width, device=device)
n = p.shape[1]
pos = torch.arange(n + config.horizon, device=device).expand(2, -1)
mask = attention_mask(torch.ones_like(pos, dtype=torch.bool),
                      torch.tensor([0] * n + [1] * config.horizon, device=device))
with torch.no_grad():
    _, zero_gate_output = joint(p, s, pos, mask, c)
    torch.testing.assert_close(zero_gate_output, s, atol=0, rtol=0)
    joint.action.attn_norm.modulation.bias[2 * config.action_width:] = 0.25
    pq, pk, pv = joint.vlm.project(p, pos[:, :n])
    sq, sk, sv, gate = joint.action.project(s, pos[:, n:], c)
    joined = attention(torch.cat((pq, sq), 1), torch.cat((pk, sk), 1), torch.cat((pv, sv), 1), mask)
    p_next, s_next = joint(p, s, pos, mask, c)
    torch.testing.assert_close(p_next, joint.vlm.finish(p, joined[:, :n]))
    torch.testing.assert_close(s_next, joint.action.finish(s, joined[:, n:], gate, c))
    assert (s_next - s).abs().max().item() > 0
print("Both outputs:", tuple(p_next.shape), tuple(s_next.shape), "— zero-gate identity also verified")
''')
    cells[29] = markdown(r'''
## 7. Assemble π₀.₅

Image tokens and scaled text embeddings $\sqrt{d_v}E[\ell]$ form the prefix.
State is already present in those text IDs. There are only $H$ suffix tokens:
$$x_a=x_tW_{\rm in}+b_{\rm in}.$$
The separate time MLP applies SiLU **after both linear layers**:
$$c(t)=\operatorname{SiLU}(\operatorname{SiLU}(\phi(t)W_1+b_1)W_2+b_2).$$
Its condition enters the action expert's adaptive norms. After the joint stack,
apply final adaptive RMSNorm and the velocity projection to all $H$ actions:
$$v_\theta(x_t,o,t)=\operatorname{adaRMS}_{\rm final}(x_a',c(t))W_{\rm out}+b_{\rm out}.$$
The final norm's gate is discarded. The VLM final norm is unused by this flow
path, but will be used by the token-prediction path in Section 13.
''')
    cells[30] = code(definitions(f'pi05/{backend}/model.py', 'Pi05'))
    for i in [31, 39, 45, 46]:
        cells[i]['source'] = cells[i]['source'].replace('Pi0(', 'Pi05(').replace('pi0_base', 'pi05_base')
    cells[32]['source'] = cells[32]['source'][:cells[32]['source'].index('**Paper versus code.**')] + r'''
**Time convention.** We follow OpenPI consistently: $t=1$ is noise,
$t=0$ is data, the target is $\epsilon-A$, and Euler steps decrease $t$.
For the paper's interpolation coordinate $\tau=1-t$, the path derivative
is instead $A-\epsilon$. The π₀.₅ paper writes that interpolation alongside
an $\epsilon-A$ target; the implementation here uses OpenPI's internally
consistent clock and sign rather than mixing those expressions.
'''
    cells[33] = code(definitions(f'pi05/{backend}/model.py', 'flow_inputs', 'sample_training_time', 'flow_loss'))
    training = cells[35]['source']
    a = training.index('The paper uses two data stages'); b = training.index('The default optimizer settings')
    training = training[:a] + '''The paper first pretrains discrete-token prediction for 280k steps across
mobile-robot, multi-environment robot, laboratory cross-embodiment, high-level
subtask, and web data. It then adds a randomly initialized action expert and
post-trains for 80k steps with token loss plus flow loss, using α = 10.
Post-training focuses on successful mobile/multi-environment episodes, retains
web/high-level supervision, and adds verbal-instruction demonstrations.

The loop here first demonstrates the released policy's flow loss. Section 13
runs short examples of token pretraining and combined post-training as well.
The paper's private data mixture and label codecs are inputs to those objectives.

''' + training[b:]
    training = training.replace('earlier VLM outputs matter through the next layer\'s K/V;',
                                'once gates open, earlier VLM outputs matter through the next layer\'s K/V;')
    training = training.replace('Parameters connected to the action loss receive gradients.',
                                'Parameters connected to the action loss can receive gradients.')
    training = training.replace('There is no\nlanguage cross-entropy, critic, or RL objective.',
                                '\nThis section uses flow loss only. Section 13 adds token cross-entropy;\nthere is no critic or RL objective.')
    training = training.replace('There is no\nlanguage cross-entropy, critic, or RL objective.', '')
    cells[35]['source'] = training
    cells[35]['source'] = cells[35]['source'].replace("K/V; the last VLM\noutput-only", "K/V;\nthe last VLM output-only")
    cells[36] = code(definitions(f'pi05/{backend}/train.py'))
    cells[40]['source'] = cells[40]['source'].replace('state/actions', 'actions').replace(
        'Like OpenPI, this implementation caches\nimages/text and recomputes the state token. The paper notes that the state can\nalso be cached; we omit that extra optimization to keep the code simple.',
        'Here, state is text inside the cached prefix. There is no separate continuous\nstate token to recompute. Rebuild the cache when the tokenized state changes.')
    cells[40]['source'] = cells[40]['source'].replace('rounding. Here, state', 'rounding.\nHere, state')
    cells[41] = code(definitions(f'pi05/{backend}/model.py', 'sample_actions'))
    cells[46] = markdown(r'''
## 12. Loading π₀.₅ weights

Use a π₀.₅ checkpoint: π₀'s state projection and action/time MLP have different
shapes and meanings. The converter below maps every SigLIP/Gemma parameter,
including each adaptive norm's `Dense_0` kernel/bias and the separate time MLP.
The final action norm still has three outputs in the checkpoint, although its
gate is unused. `backbone_only=True` loads the vision/VLM parameters and leaves
the newly initialized action expert alone.

The input is OpenPI's pure parameter dictionary. Loading checkpoint files is
an external I/O step; the network itself has no OpenPI dependency. For example,
with OpenPI installed and a local full checkpoint:

```python
from openpi.models.model import restore_params
params = restore_params("/path/to/pi05_base/params", restore_type=np.ndarray)
# Allocate a full Config() model on hardware with sufficient memory first.
load_openpi_weights(full_model, params)
```

Small tests compare identical loaded weights with OpenPI's actual adaptive
Gemma/SigLIP implementation. Random modulation weights are used for verification
so zero gates cannot hide mistakes. Full pretrained weights are not bundled.
''')
    cells[47] = code(definitions(f'pi05/{backend}/openpi_weights.py'))
    cells = cells[:48]
    cells.append(markdown(r'''
## 13. The paper's discrete objective and combined training

![Training recipe](figures/pi05_recipe.svg)

For desired output tokens $y_0,\ldots,y_{R-1}$, teacher forcing supplies
`BOS, y₀, …` as input and `y₀, …, EOS` as labels. Each response position sees
the prefix and only its current/earlier **shifted inputs**, never its own label
or future response tokens. Prefix tokens cannot read the response.

Apply the VLM's final RMSNorm and a tied embedding head:
$$z_r=\operatorname{RMS}_{v}(h_r)E^T,\quad
\mathcal L_{\rm token}=-\frac{\sum_{b,r}m_{b,r}\log\operatorname{softmax}(z_{b,r})_{y_{b,r}}}
{\max(1,\sum_{b,r}m_{b,r})}.$$
The helper supports variable response lengths and excludes padding. EOS is a
supervised target. Targets may be subtask text, web-task text, or discrete FAST
action codes already mapped into the model vocabulary by a data adapter.
**FAST is an action codec, not the state binning function.** We do not substitute
uniform state bins for FAST's action compression/tokenization.

The paper combines the objectives:
$$\mathcal L=\mathcal L_{\rm token}+\alpha\mathcal L_{\rm flow}.$$
Here CE is averaged over valid response tokens, and flow error over $B,H,D$.
The paper reports α = 10; its private mixture/reduction details are not recreated
by these synthetic examples. For α = 0, the code skips the continuous path.

We evaluate the response and flow paths in **separate passes through shared
parameters**. This makes it impossible for the flow loss to read teacher-forced
FAST targets. It is a simple implementation of the two supervised objectives,
not a claim of identical token packing/position indices to the paper's private
joint-training pipeline. The released OpenPI flow forward remains unchanged.
'''))
    cells.append(code(definitions(f'pi05/{backend}/tokens.py', 'token_logits', 'token_loss', 'joint_loss')))
    if backend == 'jax':
        extra = '''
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
'''
    else:
        extra = '''
labels = token_targets([[7, 8], [9]], length=4, bos_id=1, eos_id=2)
multitask_batch = {**host_batch, **labels}
mb = to_device(multitask_batch, device)
recipe_config = TrainConfig(total_steps=3, warmup_steps=0, peak_lr=5e-4, final_lr=5e-4)
seed_everything(21, device)
pretrained = Pi05(config, dtype=compute_dtype).to(device)
_, ce_history = train(pretrained, minibatches(multitask_batch, 2), recipe_config, seed=21,
                      loss_fn=token_loss, compiled=compiled)

# Start the action expert afresh; transfer only the pretrained vision/VLM.
posttrained = Pi05(config, dtype=compute_dtype).to(device)
backbone = {name: value for name, value in pretrained.state_dict().items()
            if name.startswith(("vision.", "vlm_norm.")) or name == "embedding" or ".vlm." in name}
posttrained.load_state_dict(backbone, strict=False)
_, joint_history = train(posttrained, minibatches(multitask_batch, 2), recipe_config, seed=22,
                         loss_fn=joint_loss, compiled=compiled)
print("Token pretraining:", np.round(ce_history, 4))
print("Combined post-training:", np.round(joint_history, 4))
assert np.isfinite(ce_history + joint_history).all()
'''
    cells.append(code(extra))
    cells.append(markdown(r'''
## 14. High-level text, then low-level actions

The paper factorizes behavior as
$$\pi(A,\hat\ell\mid o,\ell)=\pi(A\mid o,\hat\ell)\,\pi(\hat\ell\mid o,\ell).$$
First decode a semantic subtask from the current scene/task using the VLM.
Then **replace the low-level prompt with that decoded subtask**, tokenize it
with the current state, rebuild the prefix cache, and sample an action chunk.
The same learned vision/VLM weights serve both stages. The high-level stage
can run less often than action inference.

The small greedy decoder below runs the VLM with a fixed response buffer and
masks tokens after EOS. It recomputes text attention for clarity. This is separate
from the efficient prefix KV cache used by the continuous flow sampler.
The toy vocabulary is not a trained language model; the following IDs illustrate
execution only. For real inference, decode with PaliGemma SentencePiece and use
`tokenize_prompt(decoded_subtask, normalized_state, processor)` for the low-level
prefix. Sampling actions without that reconditioning would not implement the
hierarchical factorization.
'''))
    cells.append(code(definitions(f'pi05/{backend}/tokens.py', 'generate_tokens')))
    if backend == 'jax':
        cells.append(code('''
text_ids, text_valid = generate_tokens(posttrained, mb, length=4, bos_id=1, eos_id=2)
print("Greedy toy output IDs:", np.asarray(text_ids))
print("Valid generated positions:", np.asarray(text_valid))
'''))
    else:
        cells.append(code('''
posttrained.eval()
text_ids, text_valid = generate_tokens(posttrained, mb, length=4, bos_id=1, eos_id=2)
print("Greedy toy output IDs:", text_ids.cpu().numpy())
print("Valid generated positions:", text_valid.cpu().numpy())
'''))
    cells.append(markdown('''
## 15. References

- [π₀.₅: a Vision-Language-Action Model with Open-World Generalization](https://arxiv.org/abs/2504.16054)
- [OpenPI — original implementation](https://github.com/Physical-Intelligence/openpi/tree/main)
- [TorchTPU — native PyTorch on Google Cloud TPU](https://github.com/google-pytorch/torch_tpu)

The neural architecture follows Physical Intelligence and its Big Vision-derived
Gemma/SigLIP modules. See the [attribution notice](../pi0/NOTICE) and
[Apache-2.0 license](../pi0/LICENSE).
'''))
    for i, cell in enumerate(cells):
        cell['id'] = f'pi05-{suffix}-{i:03d}'
        if cell['cell_type'] == 'code':
            cell['execution_count'] = None
            cell['outputs'] = []
    metadata = copy.deepcopy(original['metadata']); metadata.pop('execution', None)
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': metadata, 'cells': cells}
    out = BASE / f'pi05_{suffix}'
    out.with_suffix('.ipynb').write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')
    header = (BASE / f'pi0_{suffix}.py').read_text().split('# %% [markdown]')[0].rstrip()
    chunks = [header]
    for cell in cells:
        if cell['cell_type'] == 'markdown':
            chunks.append('# %% [markdown]\n' + '\n'.join('# ' + line if line else '#'
                                                          for line in cell['source'].rstrip().splitlines()))
        else:
            chunks.append('# %%\n' + cell['source'].rstrip())
    out.with_suffix('.py').write_text('\n\n'.join(chunks) + '\n')
    print('Wrote', len(cells), 'cells:', out)
