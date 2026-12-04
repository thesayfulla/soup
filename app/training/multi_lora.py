"""Shared-base multi-LoRA linear layer.

A micro-batch holds rows (sequences) of several jobs, grouped so that each job
owns a contiguous row range ``[start, end)``. For a frozen base linear ``W`` and
the adapters ``(A_j, B_j, s_j)`` of the jobs in the batch, the layer computes::

    y          = x @ W^T                                   (ONE shared GEMM)
    out[rows_j] = y[rows_j] + s_j * (x[rows_j] @ A_j^T) @ B_j^T     for each job j

Rows of jobs whose adapter does not target this module get ``y`` unchanged.
This mirrors PEFT's LoRA forward (``result + lora_B(lora_A(x)) * scaling`` with
the LoRA branch in the adapter dtype, fp32 by default, then cast back to the
base dtype).

Gradients (custom backward, ``g = dL/d out``)::

    dL/dB_j = s_j * g[rows_j]^T @ (x[rows_j] @ A_j^T)
    dL/dA_j = s_j * (g[rows_j] @ B_j)^T @ x[rows_j]
    dL/dx[rows_j] = W-part (autograd, shared)  +  s_j * (g[rows_j] @ B_j) @ A_j

Isolation follows structurally: adapter j's gradient is a function of
``x[rows_j]`` and ``g[rows_j]`` only. Rows of different sequences never mix in a
transformer forward (per-row attention, row-wise norms/MLP), and ``g[rows_j]``
only carries job j's loss because every loss token is weighted by its own job's
normaliser. Gradients are accumulated directly into the job's private fp32
gradient buffer (``AdapterState.grad_A/grad_B``), so a job's gradient tensor
is never touched by any other job's rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from app.training.lora import AdapterState


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    adapter: AdapterState


@dataclass
class BatchContext:
    segments: list[Segment]
    # A scalar that requires grad. Passing it into every LoRA op makes autograd
    # record the op even where neither x nor y requires grad (the first layer).
    anchor: torch.Tensor
    compute_dtype: torch.dtype = torch.float32


class ContextHolder:
    """The batch context currently being forwarded (owned by the engine)."""

    def __init__(self) -> None:
        self.ctx: BatchContext | None = None


class MultiLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, name: str, holder: ContextHolder) -> None:
        super().__init__()
        self.base = base
        self.name = name
        self.holder = holder
        self.in_features = base.in_features
        self.out_features = base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        ctx = self.holder.ctx
        if ctx is None:
            return y
        plan = [s for s in ctx.segments if self.name in s.adapter.module_names]
        if not plan:
            return y
        return _MultiLoRAFunction.apply(x, y, ctx.anchor, self.name, plan, ctx.compute_dtype)


class _MultiLoRAFunction(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        y: torch.Tensor,
        anchor: torch.Tensor,
        name: str,
        plan: list[Segment],
        cdtype: torch.dtype,
    ) -> torch.Tensor:
        in_f, out_f = x.shape[-1], y.shape[-1]
        pieces: list[torch.Tensor] = []
        xas: list[torch.Tensor] = []
        cursor = 0
        for seg in plan:
            if seg.start > cursor:
                pieces.append(y[cursor : seg.start])
            ad = seg.adapter
            a = ad.A[name].to(cdtype)
            b = ad.B[name].to(cdtype)
            xs = x[seg.start : seg.end].reshape(-1, in_f).to(cdtype)
            ys = y[seg.start : seg.end].reshape(-1, out_f).to(cdtype)
            xa = xs @ a.t()
            out = torch.addmm(ys, xa, b.t(), alpha=ad.scaling)
            pieces.append(out.to(y.dtype).view(seg.end - seg.start, *y.shape[1:]))
            xas.append(xa)
            cursor = seg.end
        if cursor < y.shape[0]:
            pieces.append(y[cursor:])
        result = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)

        ctx.save_for_backward(x)
        ctx.xas = xas
        ctx.plan = plan
        ctx.name = name
        ctx.cdtype = cdtype
        return result

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        (x,) = ctx.saved_tensors
        name: str = ctx.name
        cdtype: torch.dtype = ctx.cdtype
        in_f, out_f = x.shape[-1], grad_out.shape[-1]
        need_x = ctx.needs_input_grad[0]
        grad_x = torch.zeros_like(x) if need_x else None

        for seg, xa in zip(ctx.plan, ctx.xas, strict=True):
            ad: AdapterState = seg.adapter
            s = ad.scaling
            a = ad.A[name].to(cdtype)
            b = ad.B[name].to(cdtype)
            g = grad_out[seg.start : seg.end].reshape(-1, out_f).to(cdtype)
            xs = x[seg.start : seg.end].reshape(-1, in_f).to(cdtype)
            gxa = g @ b  # [n, r]
            if cdtype == torch.float32:
                ad.grad_B[name].addmm_(g.t(), xa, alpha=s)
                ad.grad_A[name].addmm_(gxa.t(), xs, alpha=s)
            else:
                ad.grad_B[name].add_((g.t() @ xa).float(), alpha=s)
                ad.grad_A[name].add_((gxa.t() @ xs).float(), alpha=s)
            if grad_x is not None:
                gx = (gxa @ a).mul_(s)
                grad_x[seg.start : seg.end] = gx.view(seg.end - seg.start, *x.shape[1:]).to(x.dtype)

        ctx.xas = None
        ctx.plan = None
        # The base output y receives grad_out unchanged (out = y + lora).
        return grad_x, grad_out, None, None, None, None
