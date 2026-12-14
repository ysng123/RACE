"""PyTorch SDPA adapters for the original video-model attention interfaces."""

from contextlib import contextmanager
from importlib import import_module

import torch
import torch.nn.functional as F


def _hunyuan_sdpa(q, k, v, causal):
    output = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        dropout_p=0.0, is_causal=causal,
    )
    return output.transpose(1, 2)


def hunyuan_attention(q, k, v, mode="flash", drop_rate=0, attn_mask=None,
                      causal=False, cu_seqlens_q=None, cu_seqlens_kv=None,
                      max_seqlen_q=None, max_seqlen_kv=None, batch_size=1):
    """Preserve HunyuanVideo's two independent packed attention sequences."""
    if drop_rate != 0:
        raise ValueError("HunyuanVideo inference requires zero attention dropout")
    if mode == "torch":
        output = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=attn_mask, dropout_p=0.0, is_causal=causal,
        ).transpose(1, 2)
    elif mode == "flash":
        if batch_size != 1 or q.shape[0] != 1 or k.shape[0] != 1:
            raise ValueError("packed SDPA supports one video at a time")
        if cu_seqlens_q is None or cu_seqlens_kv is None:
            raise ValueError("packed attention requires cumulative sequence lengths")
        if max_seqlen_q != q.shape[1] or max_seqlen_kv != k.shape[1]:
            raise ValueError("packed attention lengths do not match the input")
        if cu_seqlens_q.numel() != 3 or cu_seqlens_kv.numel() != 3:
            raise ValueError("expected valid tokens and padding as two sequences")
        valid_q = int(cu_seqlens_q[1].item())
        valid_kv = int(cu_seqlens_kv[1].item())
        # Image + valid text tokens must not attend to trailing text padding.
        valid = _hunyuan_sdpa(q[:, :valid_q], k[:, :valid_kv], v[:, :valid_kv], causal)
        if valid_q == q.shape[1]:
            output = valid
        else:
            padding = _hunyuan_sdpa(q[:, valid_q:], k[:, valid_kv:], v[:, valid_kv:], causal)
            output = torch.cat((valid, padding), dim=1)
    else:
        raise NotImplementedError(f"unsupported attention mode: {mode}")
    batch, sequence, heads, head_dim = output.shape
    return output.reshape(batch, sequence, heads * head_dim)


def wan_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0.0,
                  softmax_scale=None, q_scale=None, causal=False,
                  window_size=(-1, -1), deterministic=False,
                  dtype=torch.bfloat16, version=None):
    """Global SDPA for Wan's transformer and CLIP image encoder."""
    del deterministic, version
    if q_lens is not None and not torch.all(q_lens == q.shape[1]):
        raise NotImplementedError("Wan SDPA does not support padded queries")
    if k_lens is not None and not torch.all(k_lens == k.shape[1]):
        raise NotImplementedError("Wan SDPA does not support padded keys")
    if window_size != (-1, -1):
        raise NotImplementedError("Wan SDPA requires global attention")
    output_dtype = q.dtype
    # Match the upstream cast: preserve FP16 CLIP and BF16 transformer inputs.
    half_dtypes = (torch.float16, torch.bfloat16)
    q, k, v = (value if value.dtype in half_dtypes else value.to(dtype) for value in (q, k, v))
    q = q.to(v.dtype).transpose(1, 2)
    k = k.to(v.dtype).transpose(1, 2)
    v = v.transpose(1, 2)
    if q_scale is not None:
        q = q * q_scale
    output = F.scaled_dot_product_attention(
        q, k, v, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale,
    )
    return output.transpose(1, 2).contiguous().to(output_dtype)


@contextmanager
def attention_backend(model, backend="auto"):
    """Select attention for one generation and restore upstream functions on exit.

    These bindings are process-wide while the context is active. ``auto`` uses
    SDPA on Blackwell (CUDA capability 10+) and upstream FlashAttention elsewhere.
    """
    if model == "hunyuan":
        targets = (("hyvideo.modules.models", "attention", hunyuan_attention),
                   ("hyvideo.modules.token_refiner", "attention", hunyuan_attention))
    elif model == "wan":
        targets = (("wan.modules.model", "flash_attention", wan_attention),
                   ("wan.modules.clip", "flash_attention", wan_attention))
    else:
        raise ValueError(f"unsupported video model: {model}")
    if backend == "auto":
        backend = "sdpa" if torch.cuda.get_device_capability()[0] >= 10 else "flash"
    if backend not in {"sdpa", "flash"}:
        raise ValueError(f"unsupported attention backend: {backend}")
    originals = []
    try:
        if backend == "sdpa":
            for module_name, name, function in targets:
                module = import_module(module_name)
                originals.append((module, name, getattr(module, name)))
                setattr(module, name, function)
        yield backend
    finally:
        for module, name, function in reversed(originals):
            setattr(module, name, function)
