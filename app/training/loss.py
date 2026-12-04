"""Fused, chunked lm_head + weighted cross-entropy.

Only positions that predict an answer token are passed in (``hidden`` is
``[M, H]``), so no logits are ever materialised for prompt tokens, and at most
``chunk`` x vocab logits exist at once (Qwen3's vocabulary is 151,936).

Numerics follow HF's ``Qwen3ForCausalLM`` loss: logits come out of the fp16
lm_head GEMM, are upcast to fp32, and cross-entropy is taken in fp32.

The total returned is ``sum_t w_t * CE_t``. With ``w_t = scale_j / N_j`` for a
token of job j (N_j = answer tokens in job j's optimizer step), the gradient of
the total w.r.t. job j's adapter is ``scale_j`` times the gradient of job j's
step loss (mean over its step's answer tokens), however the step's rows are
split over micro-batches. The gradient w.r.t. ``hidden`` is computed chunk by
chunk inside the forward (the weights are already known), so backward only
rescales it.
"""

from __future__ import annotations

import torch


class _WeightedLMHeadCE(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        token_weights: torch.Tensor,
        chunk: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = hidden.shape[0]
        losses = torch.empty(m, dtype=torch.float32, device=hidden.device)
        grad_hidden = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        for s in range(0, m, chunk):
            e = min(s + chunk, m)
            logits = (hidden[s:e] @ weight.t()).float()  # [c, V]
            tgt = targets[s:e].unsqueeze(1)
            lse = torch.logsumexp(logits, dim=-1)
            losses[s:e] = lse - logits.gather(1, tgt).squeeze(1)
            if grad_hidden is not None:
                probs = logits.sub_(lse.unsqueeze(1)).exp_()  # softmax, in place
                probs.scatter_add_(1, tgt, probs.new_full(tgt.shape, -1.0))
                probs.mul_(token_weights[s:e].unsqueeze(1))
                grad_hidden[s:e] = probs.to(hidden.dtype) @ weight
            del logits
        total = (losses * token_weights).sum()
        ctx.save_for_backward(grad_hidden)
        ctx.mark_non_differentiable(losses)
        return total, losses

    @staticmethod
    def backward(ctx, grad_total: torch.Tensor, _grad_losses: torch.Tensor):  # type: ignore[override]
        (grad_hidden,) = ctx.saved_tensors
        if grad_hidden is None:
            return None, None, None, None, None
        # grad_total is 1.0 for total.backward(); the multiply keeps the function general.
        return grad_hidden * grad_total.to(grad_hidden.dtype), None, None, None, None


def weighted_lm_loss(
    hidden: torch.Tensor,
    lm_weight: torch.Tensor,
    targets: torch.Tensor,
    token_weights: torch.Tensor,
    chunk: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (weighted total for backward, per-token CE in fp32, detached)."""
    return _WeightedLMHeadCE.apply(hidden, lm_weight, targets, token_weights, chunk)
