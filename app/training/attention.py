"""SDPA attention that never falls back to the O(L^2)-memory math kernel on T4.

transformers' ``sdpa`` attention passes ``enable_gqa=True`` to
``scaled_dot_product_attention`` whenever there is no attention mask (our case:
right-padded rows, pure causal attention). Qwen3 is GQA (16 query / 8 KV heads).
With ``enable_gqa`` PyTorch can only use the flash kernel (sm80+) or the math
kernel; the T4 is sm75, so it takes the math kernel, which materialises the
fp32 [batch, heads, L, L] attention matrix and saves it for backward in every
layer: ~14 GiB for 4 rows x 1024 tokens -> CUDA OOM.

Repeating the KV heads ourselves (as transformers does when a mask is given)
lets PyTorch pick the memory-efficient kernel, which supports sm75, fp16,
``is_causal`` and backward, at O(L) memory. Numerically the same attention.

``install()`` replaces the ``sdpa`` entry of transformers' attention registry in
the current process only (the harness's own evaluation processes are untouched).
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

_installed = False


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def sdpa_attention_no_gqa(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    n_rep = getattr(module, "num_key_value_groups", 1)
    key = _repeat_kv(key, n_rep)
    value = _repeat_kv(value, n_rep)
    q_len = query.shape[2]
    if is_causal is None:
        is_causal = getattr(module, "is_causal", True)
    is_causal = bool(q_len > 1 and attention_mask is None and is_causal)
    if is_causal and key.shape[2] > q_len:  # same crop as transformers (empty-cache prefill)
        key, value = key[:, :, :q_len], value[:, :, :q_len]
    out = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=dropout,
        scale=scaling,
        is_causal=is_causal,
    )
    return out.transpose(1, 2).contiguous(), None


def install() -> None:
    """Use :func:`sdpa_attention_no_gqa` for every ``attn_implementation="sdpa"`` model."""
    global _installed
    if _installed:
        return
    from transformers import AttentionInterface

    AttentionInterface.register("sdpa", sdpa_attention_no_gqa)
    _installed = True
    log.info("sdpa attention: KV heads repeated, no enable_gqa (memory-efficient kernel on sm75)")


def efficient_kernel_ok(device: torch.device) -> bool | str:
    """Can this GPU run causal fp16 attention fwd+bwd on the memory-efficient kernel?

    Diagnostic only (logged at worker startup): if it is False, attention falls
    back to the math kernel and long rows need much more memory.
    """
    if device.type != "cuda":
        return "n/a"
    from torch.nn.attention import SDPBackend, sdpa_kernel

    try:
        q = torch.randn(1, 16, 64, 128, device=device, dtype=torch.float16, requires_grad=True)
        k = torch.randn(1, 16, 64, 128, device=device, dtype=torch.float16, requires_grad=True)
        v = torch.randn(1, 16, 64, 128, device=device, dtype=torch.float16, requires_grad=True)
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            F.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward()
        torch.cuda.synchronize(device)
        return True
    except RuntimeError as exc:
        log.warning("memory-efficient SDPA kernel unavailable on %s: %s", device, exc)
        return False
