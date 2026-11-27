# Copyright 2024 Big Vision Authors. Licensed under Apache-2.0.
# Modified: explicit NNX SigLIP modules for teaching; no pooling or scan wrappers.
"""SigLIP ViT: patch convolution, learned positions, pre-norm blocks, projection."""

from flax import nnx
import jax
import jax.numpy as jnp

from .modules import Linear, LayerNorm, attention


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
