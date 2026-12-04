"""Per-job LoRA adapter state: parameters, gradients, optimizer.

Every job owns one ``AdapterState``. Its LoRA matrices live in ONE contiguous
fp32 buffer (``param``) and its gradients in a second buffer (``param.grad``);
each module's ``A`` (r x in) and ``B`` (out x r) are views into them. Nothing
in here is shared between jobs:

* the multi-LoRA backward writes a job's gradients only into that job's
  gradient buffer (see ``multi_lora.py``);
* ``torch.optim.AdamW`` is instantiated per job over that job's buffer, so the
  moments never mix;
* clipping uses the norm of that job's buffer only (= the global grad norm over
  all of the adapter's tensors, exactly what ``clip_grad_norm_`` computes).

AdamW is elementwise, so one optimizer over the flat buffer is mathematically
identical to one over the per-module tensors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

ADAMW_BETAS = (0.9, 0.999)
ADAMW_EPS = 1e-8
ADAMW_WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0


@dataclass(frozen=True)
class ModuleGeom:
    """A LoRA-able linear layer of the base model."""

    name: str  # e.g. "model.layers.3.self_attn.q_proj"
    target: str  # e.g. "q_proj"
    in_features: int
    out_features: int


def adapter_numel(geoms: list[ModuleGeom], rank: int, targets: tuple[str, ...]) -> int:
    return sum(rank * (g.in_features + g.out_features) for g in geoms if g.target in targets)


def adapter_bytes(geoms: list[ModuleGeom], rank: int, targets: tuple[str, ...]) -> int:
    # fp32 param + grad + exp_avg + exp_avg_sq
    return 16 * adapter_numel(geoms, rank, targets)


class AdapterState:
    def __init__(
        self,
        *,
        job_id: str,
        rank: int,
        alpha: float,
        targets: tuple[str, ...],
        geoms: list[ModuleGeom],
        seed: int,
        lr: float,
        device: torch.device | str,
    ) -> None:
        self.job_id = job_id
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank  # PEFT: lora_alpha / r
        self.targets = targets
        self.modules = [g for g in geoms if g.target in targets]
        if not self.modules:
            raise ValueError("adapter targets no module of the base model")
        self.module_names = frozenset(g.name for g in self.modules)

        self._offsets: dict[str, tuple[int, int, int]] = {}
        cursor = 0
        for g in self.modules:
            a_end = cursor + rank * g.in_features
            b_end = a_end + g.out_features * rank
            self._offsets[g.name] = (cursor, a_end, b_end)
            cursor = b_end
        self.numel = cursor

        flat = torch.empty(self.numel, dtype=torch.float32)
        self._init_weights(flat, seed)
        device = torch.device(device)
        self.param = nn.Parameter(flat.to(device), requires_grad=False)
        self.param.grad = torch.zeros_like(self.param)
        self.optimizer = torch.optim.AdamW(
            [self.param],
            lr=lr,
            betas=ADAMW_BETAS,
            eps=ADAMW_EPS,
            weight_decay=ADAMW_WEIGHT_DECAY,
            fused=device.type == "cuda",
        )
        self._build_views()

    # ------------------------------------------------------------------ init
    def _init_weights(self, flat: torch.Tensor, seed: int) -> None:
        """PEFT default init: A ~ kaiming_uniform(a=sqrt(5)), B = 0.

        Drawn on CPU from a generator seeded only by the job seed, so a repeated
        job gets the same initial adapter whatever else is running.
        """
        gen = torch.Generator(device="cpu").manual_seed(seed % (1 << 63))
        for g in self.modules:
            a0, a1, b1 = self._offsets[g.name]
            a = flat[a0:a1].view(self.rank, g.in_features)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=gen)
            flat[a1:b1].zero_()

    def _build_views(self) -> None:
        p, gr = self.param.data, self.param.grad
        assert gr is not None
        self.A: dict[str, torch.Tensor] = {}
        self.B: dict[str, torch.Tensor] = {}
        self.grad_A: dict[str, torch.Tensor] = {}
        self.grad_B: dict[str, torch.Tensor] = {}
        for g in self.modules:
            a0, a1, b1 = self._offsets[g.name]
            self.A[g.name] = p[a0:a1].view(self.rank, g.in_features)
            self.B[g.name] = p[a1:b1].view(g.out_features, self.rank)
            self.grad_A[g.name] = gr[a0:a1].view(self.rank, g.in_features)
            self.grad_B[g.name] = gr[a1:b1].view(g.out_features, self.rank)

    # ------------------------------------------------------------------ memory
    @property
    def device(self) -> torch.device:
        return self.param.device

    @property
    def nbytes(self) -> int:
        return 16 * self.numel

    def to(self, device: torch.device | str) -> None:
        """Move parameters, gradients and optimizer moments (pause/offload/resume)."""
        device = torch.device(device)
        if device == self.param.device:
            return
        grad = self.param.grad
        assert grad is not None
        self.param.data = self.param.data.to(device)
        self.param.grad = grad.to(device)
        state = self.optimizer.state.get(self.param, {})
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)
        self._build_views()

    # ------------------------------------------------------------------ step
    def grad_norm(self) -> torch.Tensor:
        assert self.param.grad is not None
        return torch.linalg.vector_norm(self.param.grad, 2.0)

    def apply_step(self, coef: float) -> None:
        """Scale gradients by ``coef`` (unscale + clip), take one AdamW step, zero grads."""
        assert self.param.grad is not None
        if coef != 1.0:
            self.param.grad.mul_(coef)
        self.optimizer.step()
        self.param.grad.zero_()

    def zero_grad(self) -> None:
        assert self.param.grad is not None
        self.param.grad.zero_()

    # ------------------------------------------------------------------ export
    def peft_state_dict(self) -> dict[str, torch.Tensor]:
        """Weights under PEFT's saved key names (adapter name stripped), fp32, CPU."""
        flat = self.param.detach().to("cpu", copy=True)
        out: dict[str, torch.Tensor] = {}
        for g in self.modules:
            a0, a1, b1 = self._offsets[g.name]
            out[f"base_model.model.{g.name}.lora_A.weight"] = (
                flat[a0:a1].view(self.rank, g.in_features).clone()
            )
            out[f"base_model.model.{g.name}.lora_B.weight"] = (
                flat[a1:b1].view(g.out_features, self.rank).clone()
            )
        return out
