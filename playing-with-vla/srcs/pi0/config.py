"""Architecture sizes. Defaults reproduce OpenPI's original pi0 (not pi0.5)."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    image_size: int = 224
    patch_size: int = 14
    vision_width: int = 1152
    vision_depth: int = 27
    vision_mlp: int = 4304
    vision_heads: int = 16
    vocab_size: int = 257152
    max_text_tokens: int = 48
    vlm_width: int = 2048
    vlm_mlp: int = 16384
    action_width: int = 1024
    action_mlp: int = 4096
    depth: int = 18
    heads: int = 8
    kv_heads: int = 1
    head_dim: int = 256
    action_dim: int = 32
    horizon: int = 50

    def __post_init__(self):
        if any(value <= 0 for value in vars(self).values()):
            raise ValueError("All architecture dimensions must be positive.")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if self.vision_width % self.vision_heads or self.heads % self.kv_heads:
            raise ValueError("Attention dimensions must divide evenly.")
        if self.head_dim % 2 or self.action_width % 2:
            raise ValueError("RoPE and time embedding dimensions must be even.")

    @property
    def patches(self):
        return (self.image_size // self.patch_size) ** 2

    @classmethod
    def tiny(cls, **overrides):
        """Same operations, smaller tensors; not the paper's pi0-small baseline."""
        config = cls(
            image_size=16, patch_size=8, vision_width=32, vision_depth=2,
            vision_mlp=64, vision_heads=4, vocab_size=128, max_text_tokens=8,
            vlm_width=32, vlm_mlp=64, action_width=16, action_mlp=48,
            depth=2, heads=4, kv_heads=1, head_dim=8, action_dim=6, horizon=4,
        )
        return replace(config, **overrides)
