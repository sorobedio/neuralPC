"""Pi0.5 contracts against actual OpenPI, and JAX/PyTorch conversion checks."""

import ast
import logging
from pathlib import Path
import types
import unittest

from flax import nnx
import flax.linen as linen
import jax
import jax.numpy as jnp
import numpy as np
import torch

from test_openpi_reference import load_reference, rearrange
from test_torch_pi0 import flatten_nnx
from srcs.pi0.data import synthetic_batch
from srcs.pi05.config import Config
from srcs.pi05.data import QuantileNormalizer, discretize_state, format_prompt, tokenize_prompt, token_targets
from srcs.pi05.jax.model import Pi05, flow_loss, sample_actions
from srcs.pi05.jax.modules import AdaptiveRMSNorm, JointBlock
from srcs.pi05.jax.openpi_weights import load_openpi_weights
from srcs.pi05.jax.tokens import token_logits, token_loss, joint_loss, generate_tokens
from srcs.pi0.jax.modules import attention_mask
from srcs.pi05.torch.model import Pi05 as TorchPi05, flow_loss as torch_loss, sample_actions as torch_sample
from srcs.pi05.torch.openpi_weights import load_openpi_weights as load_torch_weights
from srcs.pi05.torch.tokens import token_logits as torch_logits, joint_loss as torch_joint, generate_tokens as torch_generate

ROOT = Path(__file__).resolve().parents[1]


class Pi05Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        at = types.SimpleNamespace(typecheck=lambda f: f)
        sharding = types.SimpleNamespace(activation_sharding_constraint=lambda x: x)
        lora = load_reference('lora', {'at': at})
        cls.gemma = load_reference('gemma', {'at': at, 'sharding': sharding, 'lora': lora,
                                           'einops': types.SimpleNamespace(rearrange=rearrange)})
        cls.siglip = load_reference('siglip', {'sharding': sharding})
        cls.c = c = Config.tiny()
        arrays = synthetic_batch(c)
        arrays.update(token_targets([[7, 8], [9]], 4, bos_id=1, eos_id=2))
        cls.b = jax.tree.map(jnp.asarray, arrays)
        cls.tb = {k: torch.from_numpy(v.copy()) for k, v in arrays.items()}
        cls.noise = jax.random.normal(jax.random.PRNGKey(1), cls.b['actions'].shape)
        cls.time = jnp.array([0.2, 0.7])
        cls.params, cls.reference = cls.reference_weights()

    @classmethod
    def reference_weights(cls):
        c, b = cls.c, cls.b
        model = Pi05(c, rngs=nnx.Rngs(8))
        vision = cls.siglip.Module(num_classes=c.vlm_width, patch_size=(c.patch_size, c.patch_size),
                                  width=c.vision_width, depth=c.vision_depth, mlp_dim=c.vision_mlp,
                                  num_heads=c.vision_heads, pool_type='none', scan=True, head_zeroinit=False)
        images = b['images'].reshape(-1, c.image_size, c.image_size, 3)
        vp = vision.init(jax.random.PRNGKey(2), images)['params']
        def gc(width, hidden):
            return cls.gemma.Config(width=width, depth=c.depth, mlp_dim=hidden, num_heads=c.heads,
                                    num_kv_heads=c.kv_heads, head_dim=c.head_dim)
        gemma = cls.gemma.Module(configs=(gc(c.vlm_width, c.vlm_mlp), gc(c.action_width, c.action_mlp)),
                                 embed_dtype='float32', adarms=True)
        n = 2 * c.patches + c.max_text_tokens
        gp = linen.Module.init(gemma, jax.random.PRNGKey(3),
                               [jnp.zeros((2, n, c.vlm_width)), jnp.zeros((2, c.horizon, c.action_width))],
                               jnp.zeros((2, n + c.horizon), jnp.int32),
                               jnp.ones((2, n + c.horizon, n + c.horizon), bool),
                               adarms_cond=[None, jnp.zeros((2, c.action_width))])['params']
        # Nonzero modulation is essential: zero gates would hide attention bugs.
        rng = np.random.default_rng(4)
        for name in ('pre_attention_norm_1', 'pre_ffw_norm_1'):
            for key, value in gp['layers'][name]['Dense_0'].items():
                gp['layers'][name]['Dense_0'][key] = jnp.asarray(rng.normal(0, 0.04, value.shape), jnp.float32)
        for key, value in gp['final_norm_1']['Dense_0'].items():
            gp['final_norm_1']['Dense_0'][key] = jnp.asarray(rng.normal(0, 0.04, value.shape), jnp.float32)
        gp['embedder'] = {'input_embedding': model.embedding[...]}
        params = {'PaliGemma': {'img': vp, 'llm': gp}}
        for ours, original in [('action_in', 'action_in_proj'), ('time_in', 'time_mlp_in'),
                               ('time_out', 'time_mlp_out'), ('action_out', 'action_out_proj')]:
            layer = getattr(model, ours)
            params[original] = {'kernel': layer.kernel[...], 'bias': layer.bias[...]}
        return params, (vision, gemma)

    def models(self):
        jm = Pi05(self.c, rngs=nnx.Rngs(0)); tm = TorchPi05(self.c)
        self.assertEqual(load_openpi_weights(jm, self.params), len(jax.tree.leaves(nnx.state(jm, nnx.Param))))
        self.assertEqual(load_torch_weights(tm, self.params), len(tm.state_dict()))
        return jm, tm

    def test_openpi_velocity_both_streams_and_adaptive_final_norm(self):
        c, b = self.c, self.b
        jm, tm = self.models()
        vision, gemma = self.reference
        vp, gp = self.params['PaliGemma']['img'], self.params['PaliGemma']['llm']
        image_tokens = vision.apply({'params': vp}, b['images'].reshape(-1, c.image_size, c.image_size, 3))[0]
        prefix = jnp.concatenate((image_tokens.reshape(2, -1, c.vlm_width),
                                  gp['embedder']['input_embedding'][b['token_ids']] * c.vlm_width ** 0.5), axis=1)
        x = (1 - self.time[:, None, None]) * b['actions'] + self.time[:, None, None] * self.noise
        def linear(name, value): return value @ self.params[name]['kernel'] + self.params[name]['bias']
        suffix = linear('action_in_proj', x)
        periods = 0.004 * 1000 ** jnp.linspace(0, 1, c.action_width // 2)
        angle = self.time[:, None] * (2 * jnp.pi / periods)
        condition = jnp.concatenate((jnp.sin(angle), jnp.cos(angle)), axis=-1)
        condition = jax.nn.silu(linear('time_mlp_out', jax.nn.silu(linear('time_mlp_in', condition))))
        n, length = prefix.shape[1], prefix.shape[1] + c.horizon
        mask = attention_mask(jnp.ones((2, length), bool), jnp.array([0] * n + [1] * c.horizon))
        positions = jnp.broadcast_to(jnp.arange(length), (2, length))
        p, s = prefix, suffix
        block = self.gemma.Block(configs=gemma.configs)
        for i, ours in enumerate(jm.blocks):
            ref, _ = block.apply({'params': jax.tree.map(lambda a: a[i], gp['layers'])},
                                 [p, s], None, positions, mask[:, None], [None, condition])
            p, s = ours(p, s, positions, mask, condition)
            np.testing.assert_allclose(p, ref[0], atol=3e-5, rtol=3e-5)
            np.testing.assert_allclose(s, ref[1], atol=3e-5, rtol=3e-5)
        outputs, _ = gemma.apply({'params': gp}, [prefix, suffix], positions, mask, adarms_cond=[None, condition])
        expected = linear('action_out_proj', outputs[1])
        np.testing.assert_allclose(jm(b, x, self.time), expected, atol=4e-5, rtol=4e-5)
        with torch.no_grad():
            actual = tm(self.tb, torch.from_numpy(np.array(x)), torch.from_numpy(np.array(self.time)))
        np.testing.assert_allclose(actual, expected, atol=4e-5, rtol=4e-5)
        expected_loss = jnp.mean((expected - (self.noise - b['actions'])) ** 2)
        np.testing.assert_allclose(flow_loss(jm, b, jax.random.PRNGKey(0), self.noise, self.time), expected_loss, atol=1e-5)

    def test_zero_gates_and_first_update_gradients(self):
        c = self.c; model = Pi05(c, rngs=nnx.Rngs(5))
        p, _ = model.embed_prefix(self.b)
        s, cond = model.embed_suffix(self.noise, self.time)
        length = p.shape[1] + s.shape[1]
        pos = jnp.broadcast_to(jnp.arange(length), (2, length))
        mask = jnp.ones((2, length, length), bool)
        _, out = model.blocks[0](p, s, pos, mask, cond)
        np.testing.assert_array_equal(out, s)
        grad = nnx.grad(flow_loss)(model, self.b, jax.random.PRNGKey(2), self.noise, self.time)
        self.assertEqual(float(jnp.linalg.norm(grad['blocks'][0]['action']['q']['kernel'])), 0)
        gate_grad = grad['blocks'][0]['action']['attn_norm']['modulation']['bias'][2*c.action_width:]
        self.assertGreater(float(jnp.linalg.norm(gate_grad)), 0)
        final = grad['action_norm']['modulation']
        np.testing.assert_array_equal(final['bias'][2*c.action_width:], 0)
        np.testing.assert_array_equal(final['kernel'][:, 2*c.action_width:], 0)

    def test_cache_state_path_and_no_target_leakage(self):
        jm, tm = self.models(); b = dict(self.b)
        b['image_mask'] = jnp.array([[True, False]] * 2)
        b['token_mask'] = b['token_mask'].at[:, -3:].set(False)
        cache, valid = jm.prefill(b)
        full = jm(b, self.noise, self.time)
        np.testing.assert_allclose(jm.decode(b, self.noise, self.time, cache, valid), full, atol=3e-5, rtol=3e-5)
        changed = {**b, 'state': b['state'] + 500, 'response_ids': b['response_ids'] + 3}
        np.testing.assert_array_equal(jm(changed, self.noise, self.time), full)
        changed['token_ids'] = b['token_ids'].at[:, 0].set((b['token_ids'][:, 0] + 1) % self.c.vocab_size)
        self.assertGreater(float(jnp.max(jnp.abs(jm(changed, self.noise, self.time) - full))), 1e-7)
        tb = {k: torch.from_numpy(np.array(v)) for k, v in b.items()}
        tn, tt = torch.from_numpy(np.array(self.noise)), torch.from_numpy(np.array(self.time))
        tc, tv = tm.prefill(tb)
        torch.testing.assert_close(tm(tb, tn, tt), tm.decode(tb, tn, tt, tc, tv), atol=3e-5, rtol=3e-5)
        js = sample_actions(jm, b, jax.random.PRNGKey(0), num_steps=3, noise=self.noise)
        ts = torch_sample(tm, tb, num_steps=3, noise=tn)
        np.testing.assert_allclose(js, ts, atol=4e-5, rtol=4e-5)
        np.testing.assert_allclose(js, sample_actions(jm, b, jax.random.PRNGKey(0), num_steps=3,
                                                     noise=self.noise, use_cache=False), atol=3e-5, rtol=3e-5)

    def test_joint_loss_all_gradients_and_text_causality(self):
        jm, tm = self.models(); b = self.b
        logits = token_logits(jm, b, b['response_ids'], b['response_mask'])
        changed = b['response_ids'].at[:, 2].set(17)
        other = token_logits(jm, b, changed, b['response_mask'])
        np.testing.assert_array_equal(logits[:, :2], other[:, :2])
        with torch.no_grad():
            tl = torch_logits(tm, self.tb, self.tb['response_ids'], self.tb['response_mask'])
        np.testing.assert_allclose(logits, tl, atol=3e-5, rtol=3e-5)
        def objective(m): return joint_loss(m, b, jax.random.PRNGKey(0), noise=self.noise, time=self.time)
        jl, jg = nnx.value_and_grad(objective)(jm)
        tl = torch_joint(tm, self.tb, noise=torch.from_numpy(np.array(self.noise)), time=torch.from_numpy(np.array(self.time)))
        np.testing.assert_allclose(jl, tl.detach(), atol=3e-5, rtol=3e-5)
        tl.backward(); grads = flatten_nnx(jg)
        for name, p in tm.named_parameters():
            actual = torch.zeros_like(p) if p.grad is None else p.grad
            np.testing.assert_allclose(actual, grads[name], atol=2e-4, rtol=5e-4, err_msg=name)
        pretrain = {k: v for k, v in b.items() if k != 'actions'}
        np.testing.assert_array_equal(joint_loss(jm, pretrain, jax.random.PRNGKey(0), alpha=0), token_loss(jm, b))
        out, valid = generate_tokens(jm, b, length=3, bos_id=1, eos_id=2)
        tout, tvalid = torch_generate(tm, self.tb, length=3, bos_id=1, eos_id=2)
        np.testing.assert_array_equal(out, tout); np.testing.assert_array_equal(valid, tvalid)

    def test_prompt_quantiles_and_openpi_tokenizer(self):
        state = np.array([-2., -1., 0., 0.999, 1., 2.], np.float32)
        np.testing.assert_array_equal(discretize_state(state), [-1, 0, 128, 255, 255, 255])
        self.assertEqual(format_prompt(' pick_up\n cup ', state), 'Task: pick up  cup, State: -1 0 128 255 255 255;\nAction: ')
        class Processor:
            def encode(self, text, add_bos=False):
                self.text = text
                return [1] + list(range(len(text))) if add_bos else list(range(len(text)))
        tree = ast.parse((ROOT/'tests/reference/openpi/tokenizer.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PaligemmaTokenizer')
        node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'tokenize')
        ns = {'np': np, 'logging': logging}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'reference-tokenize', 'exec'), ns)
        processor = Processor(); obj = types.SimpleNamespace(_tokenizer=processor, _max_len=200)
        expected, mask = ns['tokenize'](obj, 'pick_up cup', state)
        ids, valid = tokenize_prompt('pick_up cup', state, processor)
        np.testing.assert_array_equal(ids, expected); np.testing.assert_array_equal(valid, mask)
        norm = QuantileNormalizer(np.array([-2., 1.]), np.array([3., 4.]))
        x = np.array([0.2, 2.3]); np.testing.assert_allclose(norm.unnormalize(norm.normalize(x)), x, atol=1e-6)
        targets = token_targets([[7], []], 3, 1, 2)
        np.testing.assert_array_equal(targets['response_ids'], [[1, 7, 0], [1, 0, 0]])
        np.testing.assert_array_equal(targets['response_labels'], [[7, 2, 0], [2, 0, 0]])
        with self.assertRaises(ValueError): token_targets([[1, 2, 3]], 3, 1, 2)

    def test_backbone_loading_and_bad_modulation_are_checked(self):
        jm = Pi05(self.c, rngs=nnx.Rngs(44)); tm = TorchPi05(self.c)
        before_jax = flatten_nnx(nnx.state(jm, nnx.Param))
        before_torch = {name: value.clone() for name, value in tm.state_dict().items()}
        load_openpi_weights(jm, self.params, backbone_only=True)
        load_torch_weights(tm, self.params, backbone_only=True)
        for name, value in flatten_nnx(nnx.state(jm, nnx.Param)).items():
            backbone = name.startswith(('vision.', 'vlm_norm.')) or name == 'embedding' or '.vlm.' in name
            if not backbone:
                np.testing.assert_array_equal(value, before_jax[name])
                torch.testing.assert_close(tm.state_dict()[name], before_torch[name], atol=0, rtol=0)
        bad = jax.tree.map(lambda value: value, self.params)
        norm = bad['PaliGemma']['llm']['final_norm_1']['Dense_0']
        norm['kernel'] = norm['kernel'][:, :-1]
        current_jax = flatten_nnx(nnx.state(jm, nnx.Param))
        current_torch = {name: value.clone() for name, value in tm.state_dict().items()}
        with self.assertRaises(ValueError): load_openpi_weights(jm, bad)
        with self.assertRaises(ValueError): load_torch_weights(tm, bad)
        for name, value in flatten_nnx(nnx.state(jm, nnx.Param)).items():
            np.testing.assert_array_equal(value, current_jax[name])
            torch.testing.assert_close(tm.state_dict()[name], current_torch[name], atol=0, rtol=0)

    def test_empty_response_loss_and_eos_mask(self):
        jm, tm = self.models()
        b = {**self.b, 'response_mask': jnp.zeros_like(self.b['response_mask'])}
        self.assertEqual(float(token_loss(jm, b)), 0)
        # A zero vocabulary projection gives equal logits; argmax selects EOS=0.
        jm.embedding[...] = jnp.zeros_like(jm.embedding[...])
        with torch.no_grad(): tm.embedding.zero_()
        out, valid = generate_tokens(jm, self.b, length=4, bos_id=1, eos_id=0, pad_id=3)
        tout, tvalid = torch_generate(tm, self.tb, length=4, bos_id=1, eos_id=0, pad_id=3)
        np.testing.assert_array_equal(out, [[0, 3, 3, 3]] * 2)
        np.testing.assert_array_equal(valid, [[True, False, False, False]] * 2)
        np.testing.assert_array_equal(out, tout); np.testing.assert_array_equal(valid, tvalid)

    def test_bfloat16_both_frameworks_and_torch_compile(self):
        jm = Pi05(self.c, rngs=nnx.Rngs(1), dtype=jnp.bfloat16)
        tm = TorchPi05(self.c, dtype=torch.bfloat16)
        load_openpi_weights(jm, self.params); load_torch_weights(tm, self.params)
        value, grad = nnx.value_and_grad(flow_loss)(jm, self.b, jax.random.PRNGKey(3))
        self.assertEqual(value.dtype, jnp.float32)
        self.assertTrue(all(np.isfinite(a).all() for a in jax.tree.leaves(grad)))
        loss = torch_loss(tm, self.tb); loss.backward()
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in tm.parameters() if p.grad is not None))
        tm = TorchPi05(self.c)
        compiled = torch.compile(torch_joint, backend='aot_eager', fullgraph=True, dynamic=False)
        noise, time = torch.from_numpy(np.array(self.noise)), torch.from_numpy(np.array(self.time))
        eager = torch_joint(tm, self.tb, noise=noise, time=time)
        result = compiled(tm, self.tb, noise=noise, time=time)
        torch.testing.assert_close(result, eager)
        result.backward()


if __name__ == '__main__':
    unittest.main()
