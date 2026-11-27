"""PyTorch conversion contracts: shared weights, gradients, sampling, and resume."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pytest
torch = pytest.importorskip('torch')
from flax import nnx
import jax
import jax.numpy as jnp

from srcs.pi0.config import Config
from srcs.pi0.data import synthetic_batch
from srcs.pi0.jax.model import Pi0 as JaxPi0, flow_loss as jax_loss, sample_actions as jax_sample
from srcs.pi0.torch.model import Pi0, flow_loss, flow_inputs, sample_actions, sample_training_time
from srcs.pi0.torch.modules import attention_mask
from srcs.pi0.torch.runtime import to_device, capture_rng, restore_rng, select_device
from srcs.pi0.torch.train import TrainConfig, make_optimizer, make_ema, train_step, learning_rate
from srcs.pi0.torch.checkpoint import save_checkpoint, load_checkpoint


def flatten_nnx(state):
    result = {}
    def visit(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                visit(value, path + [str(key)])
        else:
            result['.'.join(path)] = np.asarray(node)
    visit(nnx.to_pure_dict(state), [])
    return result


class TorchPi0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = Config.tiny()
        cls.arrays = synthetic_batch(cls.config)
        cls.batch = to_device(cls.arrays, torch.device('cpu'))

    def paired_models(self):
        jm = JaxPi0(self.config, rngs=nnx.Rngs(7))
        tm = Pi0(self.config)
        weights = flatten_nnx(nnx.state(jm, nnx.Param))
        self.assertEqual(set(weights), set(tm.state_dict()))
        tm.load_state_dict({name: torch.from_numpy(value.copy()) for name, value in weights.items()})
        return jm, tm

    def test_jax_features_layers_loss_and_all_gradients(self):
        jm, tm = self.paired_models()
        jb = jax.tree.map(jnp.asarray, self.arrays)
        noise = self.batch['actions'] * 0.3 + 0.5
        time = torch.tensor([0.2, 0.7])
        jnoise, jtime = jnp.asarray(noise.numpy()), jnp.asarray(time.numpy())
        np.testing.assert_allclose(tm.vision(self.batch['images']).detach(), jm.vision(jb['images']), atol=1e-5, rtol=1e-5)
        p, valid = tm.embed_prefix(self.batch)
        s = tm.embed_suffix(self.batch['state'], noise, time)
        jp, _ = jm.embed_prefix(jb)
        js = jm.embed_suffix(jb['state'], jnoise, jtime)
        n = p.shape[1]
        length = n + s.shape[1]
        positions = torch.arange(length).expand(2, -1)
        groups = torch.tensor([0] * n + [1] + [2] * self.config.horizon)
        mask = attention_mask(torch.ones(2, length, dtype=torch.bool), groups)
        for tb, jblock in zip(tm.blocks, jm.blocks):
            p, s = tb(p, s, positions, mask)
            jp, js = jblock(jp, js, jnp.asarray(positions.numpy()), jnp.asarray(mask.numpy()))
            np.testing.assert_allclose(p.detach(), jp, atol=2e-5, rtol=2e-5)
            np.testing.assert_allclose(s.detach(), js, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(tm(self.batch, noise, time).detach(), jm(jb, jnoise, jtime), atol=2e-5, rtol=2e-5)
        tloss = flow_loss(tm, self.batch, noise, time)
        jl, jg = nnx.value_and_grad(jax_loss)(jm, jb, jax.random.PRNGKey(0), jnoise, jtime)
        np.testing.assert_allclose(tloss.detach(), jl, atol=1e-5, rtol=1e-5)
        tloss.backward()
        grads = flatten_nnx(jg)
        for name, parameter in tm.named_parameters():
            actual = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
            np.testing.assert_allclose(actual, grads[name], atol=5e-5, rtol=3e-4, err_msg=name)
        ts = sample_actions(tm, self.batch, num_steps=3, noise=noise)
        js = jax_sample(jm, jb, jax.random.PRNGKey(0), num_steps=3, noise=jnoise)
        np.testing.assert_allclose(ts, js, atol=3e-5, rtol=3e-5)

    def test_masked_cache_and_padding(self):
        model = Pi0(self.config)
        b = {**self.batch, 'image_mask': torch.tensor([[True, False]] * 2),
             'token_mask': torch.tensor([[True, True] + [False] * 6] * 2)}
        changed = {**b, 'images': b['images'].clone(), 'token_ids': b['token_ids'].clone()}
        changed['images'][:, 1] = 0.83
        changed['token_ids'][:, 2:] = 17
        x, t = b['actions'], torch.tensor([0.2, 0.8])
        full = model(b, x, t)
        torch.testing.assert_close(full, model(changed, x, t), atol=0, rtol=0)
        cache, valid = model.prefill(b)
        torch.testing.assert_close(full, model.decode(b, x, t, cache, valid), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(sample_actions(model, b, num_steps=3, noise=x),
                                   sample_actions(model, b, num_steps=3, noise=x, use_cache=False))
        with self.assertRaises(ValueError): model.decode(b, x, t, cache[:-1], valid)

    def test_flow_time_and_sign(self):
        a = self.batch['actions']; noise = torch.ones_like(a)
        x, u = flow_inputs(a, noise, torch.tensor([0., 1.]))
        torch.testing.assert_close(x[0], a[0]); torch.testing.assert_close(x[1], noise[1])
        torch.testing.assert_close(u, noise - a)
        t = sample_training_time(100000, torch.device('cpu'))
        self.assertGreaterEqual(float(t.min()), 0.001)
        self.assertLessEqual(float(t.max()), 1.)
        self.assertAlmostEqual(float(t.mean()), 0.6004, delta=0.003)
        class Oracle:
            config = Config.tiny()
            def __call__(self, obs, x, t): return noise - a
        torch.testing.assert_close(sample_actions(Oracle(), self.batch, noise=noise, use_cache=False), a)

    def test_training_resume_includes_rng_optimizer_and_ema(self):
        config = TrainConfig(total_steps=4, warmup_steps=1, weight_decay=0.1)
        model = Pi0(self.config)
        opt, ema = make_optimizer(model, config), make_ema(model)
        train_step(model, opt, ema, self.batch, config, 0)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'training.pt'
            save_checkpoint(path, model, {'optimizer': opt, 'ema': ema, 'step': 1}, config)
            a = train_step(model, opt, ema, self.batch, config, 1)
            restored = Pi0(self.config)
            ropt = make_optimizer(restored, config)
            state = load_checkpoint(path, restored, ropt, config)
            b = train_step(restored, ropt, state['ema'], self.batch, config, state['step'])
            torch.testing.assert_close(a['loss'], b['loss'], atol=0, rtol=0)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[key], atol=0, rtol=0)
                torch.testing.assert_close(ema[key], state['ema'][key], atol=0, rtol=0)
            for key, value in opt.state_dict()['state'].items():
                for name, tensor in value.items():
                    torch.testing.assert_close(tensor, ropt.state_dict()['state'][key][name], atol=0, rtol=0)
            with self.assertRaises(ValueError):
                load_checkpoint(path, restored, ropt, replace(config, peak_lr=1e-3))

    def test_bfloat16_and_default_dtype(self):
        old = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            model = Pi0(self.config, dtype=torch.bfloat16)
        finally:
            torch.set_default_dtype(old)
        self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
        loss = flow_loss(model, self.batch)
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_compiled_forward_and_backward(self):
        model = Pi0(self.config)
        noise, time = self.batch['actions'], torch.tensor([0.2, 0.7])
        eager = flow_loss(model, self.batch, noise, time)
        eager.backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        # AOTAutograd on CPU checks graph capture and backward without claiming TPU execution.
        compiled = torch.compile(flow_loss, backend='aot_eager', fullgraph=True, dynamic=False)
        loss = compiled(model, self.batch, noise, time)
        loss.backward()
        torch.testing.assert_close(loss, eager)
        for name, p in model.named_parameters():
            if name in grads: torch.testing.assert_close(p.grad, grads[name])

    def test_schedule_and_device(self):
        c = TrainConfig(total_steps=10, warmup_steps=2)
        self.assertEqual(learning_rate(0, c), c.peak_lr / 3)
        self.assertAlmostEqual(learning_rate(2, c), c.peak_lr)
        self.assertAlmostEqual(learning_rate(10, c), c.final_lr)
        self.assertEqual(select_device('cpu'), torch.device('cpu'))
        if not hasattr(torch, 'tpu'):
            with self.assertRaisesRegex(RuntimeError, 'torch_tpu'): select_device('tpu')
        state = capture_rng(torch.device('cpu'))
        a = torch.randn(5); restore_rng(state, torch.device('cpu'))
        torch.testing.assert_close(a, torch.randn(5), atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
