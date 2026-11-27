# Copyright 2024 Big Vision Authors. Licensed under Apache-2.0.
# Modified: explicit PyTorch SigLIP modules for teaching; no pooling or scan wrappers.
"""SigLIP ViT: patch convolution, learned positions, pre-norm blocks, projection."""

import torch
from torch import nn
from torch.nn import functional as F

from .modules import Linear, LayerNorm, attention, lecun_normal_


class PatchEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        c = config
        self.patch_size = c.patch_size
        shape = (c.patch_size, c.patch_size, 3, c.vision_width)
        self.kernel = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        lecun_normal_(self.kernel, c.patch_size ** 2 * 3)
        self.bias = nn.Parameter(torch.zeros(c.vision_width, dtype=torch.float32))

    def forward(self, images):
        p = self.patch_size
        # Keep the educational HWIO kernel layout; PyTorch conv2d uses OIHW.
        x = F.conv2d(images.float().permute(0, 3, 1, 2),
                     self.kernel.permute(3, 2, 0, 1), self.bias, stride=p)
        return x.permute(0, 2, 3, 1).reshape(x.shape[0], -1, x.shape[1])


class VisionBlock(nn.Module):
    def __init__(self, config, *, dtype=torch.float32):
        super().__init__()
        self.config = c = config
        self.norm1, self.norm2 = LayerNorm(c.vision_width), LayerNorm(c.vision_width)
        self.q = Linear(c.vision_width, c.vision_width, dtype=dtype)
        self.k = Linear(c.vision_width, c.vision_width, dtype=dtype)
        self.v = Linear(c.vision_width, c.vision_width, dtype=dtype)
        self.out = Linear(c.vision_width, c.vision_width, dtype=dtype)
        self.up = Linear(c.vision_width, c.vision_mlp, dtype=dtype)
        self.down = Linear(c.vision_mlp, c.vision_width, dtype=dtype)

    def forward(self, x):
        c = self.config
        y = self.norm1(x)
        shape = (*y.shape[:2], c.vision_heads, c.vision_width // c.vision_heads)
        q, k, v = (layer(y).reshape(shape) for layer in (self.q, self.k, self.v))
        mask = torch.ones((x.shape[0], x.shape[1], x.shape[1]), dtype=torch.bool, device=x.device)
        x = x + self.out(attention(q, k, v, mask))
        return x + self.down(F.gelu(self.up(self.norm2(x)), approximate="tanh"))


class VisionEncoder(nn.Module):
    def __init__(self, config, *, dtype=torch.float32):
        super().__init__()
        self.config = c = config
        self.dtype = dtype
        self.patch = PatchEmbedding(c)
        self.position = nn.Parameter(
            torch.randn(1, c.patches, c.vision_width, dtype=torch.float32)
            * c.vision_width ** -0.5
        )
        self.blocks = nn.ModuleList([VisionBlock(c, dtype=dtype) for _ in range(c.vision_depth)])
        self.norm = LayerNorm(c.vision_width)
        self.projection = Linear(c.vision_width, c.vlm_width, dtype=dtype)

    def forward(self, images):
        """images: [B, cameras, height, width, 3], float32 in [-1, 1]."""
        c = self.config
        b, cameras = images.shape[:2]
        x = self.patch(images.reshape(b * cameras, c.image_size, c.image_size, 3))
        x = (x + self.position).to(self.dtype)
        for block in self.blocks:
            x = block(x)
        x = self.projection(self.norm(x))
        return x.reshape(b, cameras * c.patches, c.vlm_width)
