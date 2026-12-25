"""Manual FP32 Qwen2 operations on unpadded, full sequences. No KV cache."""
import math
import torch


def causal_attention(q, k, v):
    """Inputs [..., n, r] with matching head counts. Return output and weights."""
    n, width = q.shape[-2:]
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(width)
    future = torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1)
    weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    return weights @ v, weights


def split_heads(x, heads):
    b, n, width = x.shape
    return x.reshape(b, n, heads, width // heads).transpose(1, 2)


def join_heads(x):
    b, heads, n, width = x.shape
    return x.transpose(1, 2).reshape(b, n, heads * width)


def grouped_attention(q, k, v):
    """Share each KV head with a contiguous group of query heads."""
    queries, kv_heads = q.shape[1], k.shape[1]
    if queries % kv_heads or k.shape != v.shape:
        raise ValueError("Expected matched K/V and an integer number of queries per KV head")
    group = queries // kv_heads
    return causal_attention(q, k.repeat_interleave(group, 1), v.repeat_interleave(group, 1))


def linear(x, layer):
    if layer.bias is None:
        return x @ layer.weight.T
    # Fused bias addition matches Linear's FP32 rounding for a contiguous input.
    flat = x.reshape(-1, x.shape[-1])
    return torch.addmm(layer.bias, flat, layer.weight.T).reshape(*x.shape[:-1], -1)


def raw_qkv(x, attn):
    return tuple(linear(x, projection) for projection in (attn.q_proj, attn.k_proj, attn.v_proj))


def rope_frequencies(width, base, device):
    """Default (unscaled) Qwen2 RoPE. One angular frequency per pair."""
    if width % 2:
        raise ValueError("RoPE requires an even head width")
    exponents = torch.arange(0, width, 2, device=device, dtype=torch.float32) / width
    return 1.0 / (base ** exponents)


def rotate(x, positions, freqs):
    """[B,H,n,r] split into pairs (j, j+r/2). positions has shape [1 or B,n]."""
    angles = positions.float()[..., None] * freqs
    cos, sin = angles.cos()[:, None], angles.sin()[:, None]
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


def projected_heads(x, attn, positions):
    config = attn.config
    if config.rope_parameters["rope_type"] != "default":
        raise ValueError("The manual reference implements default RoPE only")
    q, k, v = raw_qkv(x, attn)
    q = split_heads(q, config.num_attention_heads)
    k = split_heads(k, config.num_key_value_heads)
    v = split_heads(v, config.num_key_value_heads)
    freqs = rope_frequencies(attn.head_dim, config.rope_parameters["rope_theta"], x.device)
    return rotate(q, positions, freqs), rotate(k, positions, freqs), v


def manual_attention(x, attn, positions):
    heads, weights = grouped_attention(*projected_heads(x, attn, positions))
    return linear(join_heads(heads), attn.o_proj), weights


def rms_norm(x, norm):
    variance = x.float().square().mean(dim=-1, keepdim=True)
    scaled = x.float() * torch.rsqrt(variance + norm.variance_epsilon)
    return scaled.to(x.dtype) * norm.weight


def silu(x):
    return x * x.sigmoid()


def gated_mlp(x, mlp):
    gate = silu(linear(x, mlp.gate_proj))
    up = linear(x, mlp.up_proj)
    return linear(gate * up, mlp.down_proj)


def manual_block(x, block, positions):
    attn_in = rms_norm(x, block.input_layernorm)
    update, _ = manual_attention(attn_in, block.self_attn, positions)
    residual = x + update
    mlp_in = rms_norm(residual, block.post_attention_layernorm)
    return residual + gated_mlp(mlp_in, block.mlp)
