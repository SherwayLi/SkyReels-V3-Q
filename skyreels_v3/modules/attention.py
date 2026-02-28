# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import torch
import warnings

try:
    from sageattention import sageattn
    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False
    warnings.warn("SageAttention not found! Falling back to PyTorch SDPA.")

__all__ = [
    "flash_attention",
    "attention",
]

def flash_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    # 1. 强制类型转换，确保跑在 4090 上的张量是 bfloat16 且内存连续
    q = q.to(dtype).contiguous()
    k = k.to(dtype).contiguous()
    v = v.to(dtype).contiguous()

    if q_scale is not None:
        q = q * q_scale

    # 2. 获取 head_dim
    head_dim = q.shape[-1]

    # 3. 动态路由机制
    # 如果 Sage 存在，并且 head_dim 是它支持的维度 (针对核心 DiT 网络)
    if SAGE_ATTN_AVAILABLE and head_dim in [64, 96, 128]:
        # torch.cuda.nvtx.range_push(f"SageAttention-{list(q.shape)}")
        x = sageattn(q, k, v, tensor_layout="NHD", is_causal=causal)
        # torch.cuda.nvtx.range_pop()
    else:
        # 针对 CLIP (head_dim=80) 或其他不支持的维度，降级回 PyTorch 原生 SDPA
        # torch.cuda.nvtx.range_push(f"SDPA-{list(q.shape)}")
        q_sdpa = q.transpose(1, 2) # 转换为 [B, H, L, D]
        k_sdpa = k.transpose(1, 2)
        v_sdpa = v.transpose(1, 2)
        
        # PyTorch 2.0+ 原生的 SDPA，底层也会自动调用 FlashAttention 的通用版本
        x = torch.nn.functional.scaled_dot_product_attention(
            q_sdpa, k_sdpa, v_sdpa, is_causal=causal, dropout_p=dropout_p
        )
        x = x.transpose(1, 2).contiguous() # 转回 [B, L, H, D]
        # torch.cuda.nvtx.range_pop()

    return x

def attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    fa_version=None,
):
    return flash_attention(
        q=q, k=k, v=v, q_lens=q_lens, k_lens=k_lens, dropout_p=dropout_p,
        softmax_scale=softmax_scale, q_scale=q_scale, causal=causal,
        window_size=window_size, deterministic=deterministic, dtype=dtype, version=fa_version
    )