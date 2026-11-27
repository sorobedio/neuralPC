"""Explicit conversion from OpenPI's pure JAX parameter dictionary.

Input is the result of openpi.models.model.restore_params(...), or a PaliGemma
NPZ unpacked as {'PaliGemma': {'img': ..., 'llm': ...}}. No downloads occur here.
"""

import numpy as np
import torch



def numpy_tree(tree):
    """Normalize an external host parameter dictionary without importing JAX."""
    if isinstance(tree, dict):
        return {key: numpy_tree(value) for key, value in tree.items()}
    return np.asarray(tree, dtype=np.float32)


def load_openpi_weights(model, params, *, backbone_only=False):
    """Copy weights after checking every shape; return the number of arrays.

    backbone_only=True loads SigLIP + Gemma and leaves the robotics weights at
    their initialization. False requires a complete pi0.5 checkpoint.
    pi0, LoRA adapters, and Hugging Face state dictionaries are not this format.
    """
    params = numpy_tree(params)
    pending = []
    c = model.config

    def check_shape(array, expected):
        if array.shape != expected:
            raise ValueError(f"Weight shape mismatch: expected {expected}, got {array.shape}")

    def put(variable, array):
        check_shape(array, variable.shape)
        pending.append((variable, array))

    def linear(layer, weights):
        put(layer.kernel, weights["kernel"])
        if layer.bias is not None:
            put(layer.bias, weights["bias"])

    def norm(layer, weights):
        if hasattr(layer, "modulation"):
            linear(layer.modulation, weights["Dense_0"])
            return
        put(layer.scale, weights["scale"])
        if hasattr(layer, "bias"):
            put(layer.bias, weights["bias"])

    def layer_at(tree, index, depth):
        result = {}
        for name, array in tree.items():
            if isinstance(array, dict):
                result[name] = layer_at(array, index, depth)
            else:
                if not array.ndim or array.shape[0] != depth:
                    raise ValueError(f"Expected {depth} stacked layers at {name}, got {array.shape}")
                result[name] = array[index]
        return result

    img, llm = params["PaliGemma"]["img"], params["PaliGemma"]["llm"]
    linear(model.vision.patch, img["embedding"])
    put(model.vision.position, img["pos_embedding"])
    encoder = img["Transformer"]
    for i, block in enumerate(model.vision.blocks):
        weights = layer_at(encoder["encoderblock"], i, c.vision_depth)
        norm(block.norm1, weights["LayerNorm_0"])
        norm(block.norm2, weights["LayerNorm_1"])
        attn = weights["MultiHeadDotProductAttention_0"]
        for name, key in (("q", "query"), ("k", "key"), ("v", "value"), ("out", "out")):
            layer = getattr(block, name)
            head_width = c.vision_width // c.vision_heads
            kernel_shape = (c.vision_width, c.vision_heads, head_width)
            bias_shape = (c.vision_heads, head_width)
            if name == "out":
                kernel_shape = (c.vision_heads, head_width, c.vision_width)
                bias_shape = (c.vision_width,)
            check_shape(attn[key]["kernel"], kernel_shape)
            check_shape(attn[key]["bias"], bias_shape)
            put(layer.kernel, attn[key]["kernel"].reshape(layer.kernel.shape))
            put(layer.bias, attn[key]["bias"].reshape(layer.bias.shape))
        linear(block.up, weights["MlpBlock_0"]["Dense_0"])
        linear(block.down, weights["MlpBlock_0"]["Dense_1"])
    norm(model.vision.norm, encoder["encoder_norm"])
    linear(model.vision.projection, img["head"])
    put(model.embedding, llm["embedder"]["input_embedding"])
    norm(model.vlm_norm, llm["final_norm"])

    for i, block in enumerate(model.blocks):
        weights = layer_at(llm["layers"], i, c.depth)
        experts = [(block.vlm, "")] if backbone_only else [(block.vlm, ""), (block.action, "_1")]
        for expert, suffix in experts:
            norm(expert.attn_norm, weights["pre_attention_norm" + suffix])
            norm(expert.ffn_norm, weights["pre_ffw_norm" + suffix])
            attn = weights["attn"]
            # OpenPI: [heads, width, head_dim]. Here: [width, heads * head_dim].
            width = expert.q.kernel.shape[0]
            q = attn["q_einsum" + suffix]["w"]
            kv = attn["kv_einsum" + suffix]["w"]
            out = attn["attn_vec_einsum" + suffix]["w"]
            check_shape(q, (c.heads, width, c.head_dim))
            check_shape(kv, (2, c.kv_heads, width, c.head_dim))
            check_shape(out, (c.heads, c.head_dim, width))
            q = q.transpose(1, 0, 2)
            k, v = kv
            put(expert.q.kernel, q.reshape(expert.q.kernel.shape))
            put(expert.k.kernel, k.transpose(1, 0, 2).reshape(expert.k.kernel.shape))
            put(expert.v.kernel, v.transpose(1, 0, 2).reshape(expert.v.kernel.shape))
            put(expert.out.kernel, out.reshape(expert.out.kernel.shape))
            mlp = weights["mlp" + suffix]
            put(expert.mlp.gate.kernel, mlp["gating_einsum"][0])
            put(expert.mlp.up.kernel, mlp["gating_einsum"][1])
            put(expert.mlp.down.kernel, mlp["linear"])

    if not backbone_only:
        norm(model.action_norm, llm["final_norm_1"])
        for ours, original in (("action_in", "action_in_proj"),
                               ("time_in", "time_mlp_in"), ("time_out", "time_mlp_out"),
                               ("action_out", "action_out_proj")):
            linear(getattr(model, ours), params[original])

    # Missing keys or bad shapes above leave the model unchanged.
    with torch.no_grad():
        for variable, array in pending:
            variable.copy_(torch.as_tensor(array.copy(), dtype=variable.dtype, device=variable.device))
    return len(pending)
