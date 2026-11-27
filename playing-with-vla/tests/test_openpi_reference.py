"""Compare loaded weights against the vendored OpenPI neural-network code.

Load its modules without dataset/sharding/type-checking dependencies. Only
sharding constraints are identity on this CPU; the two einops rearranges are
plain reshapes. The original neural computations and parameter names are used.
"""

import ast
import importlib.util
from pathlib import Path
import sys
import types
import unittest

from flax import nnx
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from srcs.pi0.config import Config
from srcs.pi0.data import synthetic_batch
from srcs.pi0.jax.model import Pi0, flow_loss
from srcs.pi0.jax.modules import attention_mask
from srcs.pi0.jax.openpi_weights import load_openpi_weights


ROOT = Path(__file__).resolve().parents[1]


def load_reference(name, injected):
    path = ROOT / 'tests/reference/openpi' / (name + '.py')
    tree = ast.parse('from __future__ import annotations\n' + path.read_text())
    kept=[]
    for node in tree.body:
        if isinstance(node,ast.Import) and any(a.name.startswith(('openpi','einops')) for a in node.names):
            continue
        if isinstance(node,ast.ImportFrom) and (node.module or '').startswith('openpi'):
            continue
        if isinstance(node,ast.AnnAssign) and isinstance(node.target,ast.Name) and node.target.id=='KVCache':
            continue
        kept.append(node)
    tree.body=kept
    module=types.ModuleType('reference_' + name)
    sys.modules[module.__name__]=module
    module.__dict__.update(injected)
    exec(compile(tree,str(path),'exec'),module.__dict__)
    return module


def rearrange(x, pattern, **axes):
    if pattern=='B T (K G) H -> B T K G H':
        return x.reshape(x.shape[0],x.shape[1],axes['K'],x.shape[2]//axes['K'],x.shape[3])
    if pattern=='B T K G H -> B T (K G) H':
        return x.reshape(x.shape[0],x.shape[1],x.shape[2]*x.shape[3],x.shape[4])
    raise ValueError(pattern)


class OpenpiReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        at=types.SimpleNamespace(typecheck=lambda f:f)
        sharding=types.SimpleNamespace(activation_sharding_constraint=lambda x:x)
        lora=load_reference('lora',{'at':at})
        cls.gemma=load_reference('gemma',{'at':at,'sharding':sharding,'lora':lora,
                                        'einops':types.SimpleNamespace(rearrange=rearrange)})
        cls.siglip=load_reference('siglip',{'sharding':sharding})

    def test_full_velocity_and_checkpoint_mapping(self):
        c=Config.tiny(); b=jax.tree.map(jnp.asarray,synthetic_batch(c))
        model=Pi0(c,rngs=nnx.Rngs(9))
        vision=self.siglip.Module(num_classes=c.vlm_width,patch_size=(c.patch_size,c.patch_size),
                                  width=c.vision_width,depth=c.vision_depth,mlp_dim=c.vision_mlp,
                                  num_heads=c.vision_heads,pool_type='none',scan=True,head_zeroinit=False)
        images=b['images'].reshape(-1,c.image_size,c.image_size,3)
        vp=vision.init(jax.random.PRNGKey(1),images)['params']
        gc=lambda width,hidden:self.gemma.Config(width=width,depth=c.depth,mlp_dim=hidden,
                         num_heads=c.heads,num_kv_heads=c.kv_heads,head_dim=c.head_dim)
        gemma=self.gemma.Module(configs=(gc(c.vlm_width,c.vlm_mlp),gc(c.action_width,c.action_mlp)),embed_dtype='float32')
        # Initialize using prefix/suffix tensors; add the embedding table explicitly.
        prefix=jnp.zeros((2,2*c.patches+c.max_text_tokens,c.vlm_width))
        suffix=jnp.zeros((2,1+c.horizon,c.action_width))
        n=prefix.shape[1]+suffix.shape[1]
        gp=nn.Module.init(gemma,jax.random.PRNGKey(2),[prefix,suffix],jnp.zeros((2,n),jnp.int32),jnp.ones((2,n,n),bool))['params']
        gp['embedder']={'input_embedding':model.embedding[...]}
        params={'PaliGemma':{'img':vp,'llm':gp}}
        for ours,original in [('state_proj','state_proj'),('action_in','action_in_proj'),
                              ('time_in','action_time_mlp_in'),('time_out','action_time_mlp_out'),
                              ('action_out','action_out_proj')]:
            layer=getattr(model,ours)
            params[original]={'kernel':layer.kernel[...],'bias':layer.bias[...]}
        count=load_openpi_weights(model,params)
        self.assertEqual(count,len(jax.tree.leaves(nnx.state(model,nnx.Param))))
        image_tokens=vision.apply({'params':vp},images)[0].reshape(2,2*c.patches,c.vlm_width)
        np.testing.assert_allclose(model.vision(b['images']),image_tokens,atol=3e-5,rtol=3e-5)
        text=gp['embedder']['input_embedding'][b['token_ids']]*c.vlm_width**0.5
        prefix=jnp.concatenate((image_tokens,text),axis=1)
        noise=jax.random.normal(jax.random.PRNGKey(4),b['actions'].shape); time=jnp.array([0.2,0.7])
        x=(1-time[:,None,None])*b['actions']+time[:,None,None]*noise
        # Reconstruct robotics embeddings from the original parameter arrays.
        linear=lambda name,x:x@params[name]['kernel']+params[name]['bias']
        state=linear('state_proj',b['state'])[:,None]
        periods=0.004*1000**jnp.linspace(0,1,c.action_width//2)
        angles=time[:,None]*(2*jnp.pi/periods)
        te=jnp.concatenate((jnp.sin(angles),jnp.cos(angles)),-1)
        action=linear('action_in_proj',x)
        action=linear('action_time_mlp_out',jax.nn.silu(linear('action_time_mlp_in',
                         jnp.concatenate((action,jnp.broadcast_to(te[:,None],action.shape)),-1))))
        suffix=jnp.concatenate((state,action),1)
        groups=jnp.array([0]*prefix.shape[1]+[1]+[2]*c.horizon)
        mask=attention_mask(jnp.ones((2,n),bool),groups)
        positions=jnp.broadcast_to(jnp.arange(n),(2,n))
        # Compare BOTH streams after EACH joint layer, before final norms.
        p, s = prefix, suffix
        reference_block = self.gemma.Block(configs=gemma.configs)
        for i, block in enumerate(model.blocks):
            layer_params = jax.tree.map(lambda array: array[i], gp['layers'])
            expected_streams, _ = reference_block.apply(
                {'params': layer_params}, [p, s], None, positions,
                mask[:, None], [None, None],
            )
            p, s = block(p, s, positions, mask)
            np.testing.assert_allclose(p, expected_streams[0], atol=3e-5, rtol=3e-5)
            np.testing.assert_allclose(s, expected_streams[1], atol=3e-5, rtol=3e-5)
        outputs,_=gemma.apply({'params':gp},[prefix,suffix],positions,mask)
        expected=linear('action_out_proj',outputs[1][:,1:])
        np.testing.assert_allclose(model(b,x,time),expected,atol=4e-5,rtol=4e-5)
        expected_loss=jnp.mean((expected-(noise-b['actions']))**2)
        np.testing.assert_allclose(flow_loss(model,b,jax.random.PRNGKey(0),noise,time),expected_loss,atol=1e-5)

        if importlib.util.find_spec('torch') is not None:
            import torch
            from srcs.pi0.torch.model import Pi0 as TorchPi0, flow_loss as torch_loss
            from srcs.pi0.torch.openpi_weights import load_openpi_weights as load_torch_weights
            from srcs.pi0.torch.runtime import to_device
            torch_model = TorchPi0(c)
            loaded_count = load_torch_weights(torch_model, params)
            self.assertEqual(loaded_count, len(torch_model.state_dict()))
            tb = to_device({k: np.array(v) for k, v in b.items()}, torch.device('cpu'))
            tx, tt = torch.from_numpy(np.array(x)), torch.from_numpy(np.array(time))
            tn = torch.from_numpy(np.array(noise))
            with torch.no_grad():
                np.testing.assert_allclose(torch_model(tb, tx, tt), expected, atol=4e-5, rtol=4e-5)
                np.testing.assert_allclose(torch_loss(torch_model, tb, tn, tt), expected_loss, atol=1e-5)

            # Backbone-only conversion must leave robotics parameters untouched.
            backbone_model = TorchPi0(c)
            original = {k: v.clone() for k, v in backbone_model.state_dict().items()}
            load_torch_weights(backbone_model, params, backbone_only=True)
            for name, value in backbone_model.state_dict().items():
                is_backbone = name.startswith('vision.') or name == 'embedding' or '.vlm.' in name or name.startswith('vlm_norm.')
                target = torch_model.state_dict()[name] if is_backbone else original[name]
                torch.testing.assert_close(value, target, atol=0, rtol=0)

        # Reject incompatible layouts before committing any parameter changes.
        before = [np.array(x) for x in jax.tree.leaves(nnx.state(model, nnx.Param))]
        bad = jax.tree.map(lambda x: x, params)
        q = bad['PaliGemma']['llm']['layers']['attn']['q_einsum']['w']
        bad['PaliGemma']['llm']['layers']['attn']['q_einsum']['w'] = q.reshape(
            c.depth, c.heads * 2, c.vlm_width // 2, c.head_dim,
        )
        with self.assertRaisesRegex(ValueError, 'Weight shape mismatch'):
            load_openpi_weights(model, bad)
        if importlib.util.find_spec('torch') is not None:
            with self.assertRaisesRegex(ValueError, 'Weight shape mismatch'):
                load_torch_weights(torch_model, bad)
        bad = jax.tree.map(lambda x: x, params)
        bad['PaliGemma']['llm']['layers'] = jax.tree.map(
            lambda x: jnp.concatenate((x, x[:1]), axis=0), gp['layers'],
        )
        with self.assertRaisesRegex(ValueError, 'stacked layers'):
            load_openpi_weights(model, bad)
        for old, current in zip(before, jax.tree.leaves(nnx.state(model, nnx.Param))):
            np.testing.assert_array_equal(old, current)


if __name__=='__main__': unittest.main()
