"""Numerical contracts for original pi0; all tests use the small configuration."""

import ast
from pathlib import Path
import tempfile
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from srcs.pi0.config import Config
from srcs.pi0.data import synthetic_batch, validate_batch, action_chunks, Normalizer
from srcs.pi0.jax.modules import JointBlock, attention_mask, attention, rope, time_embedding
from srcs.pi0.jax.model import Pi0, flow_inputs, flow_loss, sample_actions, sample_training_time
from srcs.pi0.jax.train import TrainConfig, make_optimizer, make_train_step
from srcs.pi0.jax.checkpoint import save_checkpoint, load_checkpoint


ROOT = Path(__file__).resolve().parents[1]


def reference_function(file, name):
    """Execute the actual local OpenPI function, removing only type annotations."""
    tree = ast.parse((ROOT / 'tests/reference/openpi' / file).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    node.returns = None
    for arg in node.args.args + node.args.kwonlyargs:
        arg.annotation = None
    namespace = {'jnp': jnp, 'jax': jax}
    exec(compile(ast.Module(body=[node], type_ignores=[]), file, 'exec'), namespace)
    return namespace[name]


class Pi0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = Config.tiny()
        cls.batch = jax.tree.map(jnp.asarray, synthetic_batch(cls.config))
        cls.model = Pi0(cls.config, rngs=nnx.Rngs(7))

    def test_mask_and_openpi_reference(self):
        valid = jnp.array([[True, False, True, True, True]])
        groups = jnp.array([0, 0, 1, 2, 2])
        actual = attention_mask(valid, groups)
        expected = np.array([[[1,0,0,0,0],[0,0,0,0,0],[1,0,1,0,0],
                              [1,0,1,1,1],[1,0,1,1,1]]],bool)
        np.testing.assert_array_equal(actual, expected)
        ref = reference_function('pi0.py', 'make_attn_mask')
        np.testing.assert_array_equal(actual, ref(valid, jnp.array([0,0,1,1,0])))

    def test_positions_and_time_match_openpi(self):
        x = jax.random.normal(jax.random.PRNGKey(0), (2, 4, 3, 8))
        pos = jnp.array([[0,1,2,3],[0,0,1,2]])
        ref_rope = reference_function('gemma.py', '_apply_rope')
        np.testing.assert_allclose(rope(x,pos), ref_rope(x,positions=pos), atol=3e-7)
        np.testing.assert_allclose(jnp.sum(rope(x,pos)**2,-1), jnp.sum(x**2,-1), rtol=2e-6)
        ref_time = reference_function('pi0.py', 'posemb_sincos')
        t=jnp.array([0.,0.25,1.])
        np.testing.assert_allclose(time_embedding(t,16), ref_time(t,16,0.004,4.), atol=2e-4)

    def test_grouped_attention_against_numpy(self):
        rng = np.random.default_rng(0)
        q, k, v = [rng.normal(size=shape).astype(np.float32) for shape in
                   [(2,3,4,8),(2,5,2,8),(2,5,2,8)]]
        mask=np.ones((2,3,5),bool); mask[:,:,-1]=False
        outputs=[]
        for h in range(4):
            scores=np.einsum('btd,bsd->bts',q[:,:,h],k[:,:,h//2])/np.sqrt(8)
            scores=np.where(mask,scores,-2.3819763e38)
            prob=np.exp(scores-scores.max(-1,keepdims=True)); prob/=prob.sum(-1,keepdims=True)
            outputs.append(np.einsum('bts,bsd->btd',prob,v[:,:,h//2]))
        expected=np.stack(outputs,axis=2).reshape(2,3,32)
        actual=attention(jnp.asarray(q),jnp.asarray(k),jnp.asarray(v),jnp.asarray(mask))
        np.testing.assert_allclose(actual,expected,atol=5e-7)

    def test_flow_sign_and_time_distribution(self):
        a=jnp.ones((2,4,6)); e=jnp.full_like(a,3)
        x,u=flow_inputs(a,e,jnp.array([0.,1.]))
        np.testing.assert_array_equal(x[0],a[0]); np.testing.assert_array_equal(x[1],e[1])
        np.testing.assert_array_equal(u,e-a)
        t=sample_training_time(jax.random.PRNGKey(0),100000)
        self.assertGreaterEqual(float(t.min()),0.001)
        self.assertLessEqual(float(t.max()),1.)
        self.assertAlmostEqual(float(t.mean()),0.001+0.999*0.6,delta=0.003)
        # A constant oracle velocity integrates back to the clean actions.
        class Oracle:
            config=Config.tiny()
            def __call__(self,obs,x,t): return e-a
        result=sample_actions(Oracle(),{'state':jnp.zeros((2,6))},jax.random.PRNGKey(0),noise=e,use_cache=False)
        np.testing.assert_allclose(result,a,atol=1e-6)

    def test_cached_forward_and_sampling(self):
        b={**self.batch,'image_mask':jnp.array([[True,False],[True,True]]),
           'token_mask':jnp.array([[True,True,False,False,False,False,False,False],[True]*8])}
        x=jax.random.normal(jax.random.PRNGKey(3),b['actions'].shape); t=jnp.array([0.2,0.8])
        cache, valid=self.model.prefill(b)
        np.testing.assert_allclose(self.model(b,x,t),self.model.decode(b,x,t,cache,valid),atol=2e-5,rtol=2e-5)
        cached=sample_actions(self.model,b,jax.random.PRNGKey(3),num_steps=3,noise=x)
        full=sample_actions(self.model,b,jax.random.PRNGKey(3),num_steps=3,noise=x,use_cache=False)
        np.testing.assert_allclose(cached,full,atol=3e-5,rtol=3e-5)
        with self.assertRaises(ValueError): sample_actions(self.model,b,jax.random.PRNGKey(0),num_steps=0)

    def test_padding_cannot_change_actions(self):
        b={**self.batch,'image_mask':jnp.array([[True,False],[True,False]]),
           'token_mask':jnp.array([[True,True,False,False,False,False,False,False]]*2)}
        changed={**b,'images':b['images'].at[:,1].set(0.83),'token_ids':b['token_ids'].at[:,2:].set(17)}
        t=jnp.array([0.2,0.8])
        np.testing.assert_array_equal(self.model(b,b['actions'],t),self.model(changed,b['actions'],t))

    def test_joint_layer_uses_both_output_slices_and_residuals(self):
        c = self.config
        block = JointBlock(c, rngs=nnx.Rngs(12))
        prefix = jax.random.normal(jax.random.PRNGKey(1), (2, 3, c.vlm_width))
        suffix = jax.random.normal(jax.random.PRNGKey(2), (2, 1 + c.horizon, c.action_width))
        n = prefix.shape[1]
        length = n + suffix.shape[1]
        positions = jnp.broadcast_to(jnp.arange(length), (2, length))
        mask = attention_mask(jnp.ones((2, length), bool), jnp.array([0] * n + [1] + [2] * c.horizon))
        pq, pk, pv = block.vlm.project(prefix, positions[:, :n])
        sq, sk, sv = block.action.project(suffix, positions[:, n:])
        keys, values = jnp.concatenate((pk, sk), 1), jnp.concatenate((pv, sv), 1)
        actual_prefix, actual_suffix = block(prefix, suffix, positions, mask)
        # Independent query groups against the same K/V must equal a joint call.
        expected_prefix = block.vlm.finish(prefix, attention(pq, keys, values, mask[:, :n]))
        expected_suffix = block.action.finish(suffix, attention(sq, keys, values, mask[:, n:]))
        np.testing.assert_allclose(actual_prefix, expected_prefix, atol=1e-6)
        np.testing.assert_allclose(actual_suffix, expected_suffix, atol=1e-6)
        # With both update branches zeroed, the two residual paths preserve x.
        for expert in (block.vlm, block.action):
            expert.out.kernel[...] = jnp.zeros_like(expert.out.kernel[...])
            expert.mlp.down.kernel[...] = jnp.zeros_like(expert.mlp.down.kernel[...])
        identity_prefix, identity_suffix = block(prefix, suffix, positions, mask)
        np.testing.assert_array_equal(identity_prefix, prefix)
        np.testing.assert_array_equal(identity_suffix, suffix)

    def test_information_flow_across_two_layers(self):
        model = Pi0(self.config, rngs=nnx.Rngs(13))
        prefix, valid = model.embed_prefix(self.batch)
        suffix = model.embed_suffix(self.batch['state'], self.batch['actions'], jnp.array([0.3, 0.7]))
        n, length = prefix.shape[1], prefix.shape[1] + suffix.shape[1]
        positions = jnp.broadcast_to(jnp.arange(length), (2, length))
        groups = jnp.array([0] * n + [1] + [2] * self.config.horizon)
        mask = attention_mask(jnp.ones((2, length), bool), groups)
        p1, s1 = model.blocks[0](prefix, suffix, positions, mask)

        changed_actions = suffix.at[:, 1:, 0].add(2)
        p_changed, s_changed = model.blocks[0](prefix, changed_actions, positions, mask)
        np.testing.assert_array_equal(p1, p_changed)  # No suffix -> prefix path.
        np.testing.assert_array_equal(s1[:, :1], s_changed[:, :1])  # No actions -> state path.
        self.assertGreater(float(jnp.max(jnp.abs(s1[:, 1:] - s_changed[:, 1:]))), 1e-4)

        # A VLM MLP change is invisible to the same layer's suffix, but becomes
        # visible to the next layer through the updated prefix's K/V.
        _, baseline_s2 = model.blocks[1](p1, s1, positions, mask)
        down = model.blocks[0].vlm.mlp.down.kernel
        down[...] = jnp.zeros_like(down[...])
        changed_p1, unchanged_s1 = model.blocks[0](prefix, suffix, positions, mask)
        np.testing.assert_array_equal(s1, unchanged_s1)
        self.assertGreater(float(jnp.max(jnp.abs(p1 - changed_p1))), 1e-4)
        _, changed_s2 = model.blocks[1](changed_p1, unchanged_s1, positions, mask)
        self.assertGreater(float(jnp.max(jnp.abs(baseline_s2 - changed_s2))), 1e-4)

    def test_unused_final_vlm_branch_has_zero_loss_gradient(self):
        grads = nnx.grad(flow_loss)(self.model, self.batch, jax.random.PRNGKey(2))
        norm = lambda tree: sum(float(jnp.sum(x ** 2)) for x in jax.tree.leaves(tree))
        self.assertGreater(norm(grads['blocks'][0]['vlm']['mlp']), 0)
        last = grads['blocks'][self.config.depth - 1]['vlm']
        self.assertGreater(norm(last['k']), 0)
        self.assertGreater(norm(last['v']), 0)
        for name in ('q', 'out', 'ffn_norm', 'mlp'):
            self.assertEqual(norm(last[name]), 0, name)
        self.assertEqual(norm(grads['vlm_norm']), 0)

    def test_gradients_and_training_checkpoint_resume(self):
        m=Pi0(self.config,rngs=nnx.Rngs(8))
        loss,grad=nnx.value_and_grad(flow_loss)(m,self.batch,jax.random.PRNGKey(1))
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(np.isfinite(x).all() for x in jax.tree.leaves(grad)))
        for branch in ('vision','embedding','state_proj','action_in','time_in','action_out','blocks'):
            self.assertGreater(sum(float(jnp.sum(x*x)) for x in jax.tree.leaves(grad[branch])),0,branch)
        tx,_=make_optimizer(TrainConfig(total_steps=4,warmup_steps=0))
        params=nnx.state(m,nnx.Param); opt=tx.init(params)
        step=make_train_step(tx)
        opt,ema,_=step(m,opt,params,self.batch,jax.random.PRNGKey(2))
        state={'opt_state':opt,'ema':ema,'key':jax.random.PRNGKey(3),'step':jnp.asarray(1)}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'train.npz'; save_checkpoint(path,m,state)
            restored=Pi0(self.config,rngs=nnx.Rngs(99))
            loaded=load_checkpoint(path,restored,state)
            opt_a,ema_a,metrics_a=step(m,opt,ema,self.batch,state['key'])
            opt_b,ema_b,metrics_b=step(restored,loaded['opt_state'],loaded['ema'],self.batch,loaded['key'])
            for a,b in zip(jax.tree.leaves(nnx.state(m)),jax.tree.leaves(nnx.state(restored))):
                np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(metrics_a['loss'],metrics_b['loss'])
            for a, b in zip(jax.tree.leaves((opt_a, ema_a)), jax.tree.leaves((opt_b, ema_b))):
                np.testing.assert_array_equal(a, b)

    def test_bfloat16(self):
        model=Pi0(self.config,rngs=nnx.Rngs(0),dtype=jnp.bfloat16)
        loss=flow_loss(model,self.batch,jax.random.PRNGKey(1))
        self.assertEqual(loss.dtype,jnp.float32)
        self.assertTrue(np.isfinite(loss))

    def test_float32_contract_with_x64_enabled(self):
        # A notebook's global x64 setting must not silently double model memory.
        with jax.enable_x64(True):
            model = Pi0(self.config, rngs=nnx.Rngs(0))
            self.assertTrue(all(x.dtype == jnp.float32 for x in jax.tree.leaves(nnx.state(model, nnx.Param))))
            time = sample_training_time(jax.random.PRNGKey(1), 2)
            self.assertEqual(time.dtype, jnp.float32)
            self.assertEqual(time_embedding(time.astype(jnp.float64), self.config.action_width).dtype, jnp.float32)
            self.assertEqual(flow_loss(model, self.batch, jax.random.PRNGKey(1)).dtype, jnp.float32)
            sample = sample_actions(model, self.batch, jax.random.PRNGKey(2), num_steps=2)
            self.assertEqual(sample.dtype, jnp.float32)

    def test_data_contract(self):
        batch=synthetic_batch(self.config); validate_batch(batch,self.config)
        with self.assertRaises(ValueError): validate_batch({**batch,'images':batch['images']*255},self.config)
        chunks=action_chunks(np.array([[1],[2],[3]]),3)
        np.testing.assert_array_equal(chunks[:,:,0],[[1,2,3],[2,3,3],[3,3,3]])
        normalizer=Normalizer(np.array([2.]),np.array([3.]))
        np.testing.assert_allclose(normalizer.unnormalize(normalizer.normalize(np.array([5.]))),[5.])


if __name__ == '__main__':
    unittest.main()
