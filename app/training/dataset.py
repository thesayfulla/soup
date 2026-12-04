"""Training job specification and per-job step plan.

The step plan depends only on the job itself (example count, batch size,
epochs, seed) -- never on which other jobs share the GPU. That is what makes a
repeated job reproduce the same data order regardless of its neighbours.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from app.training.formatting import TokenizedExample


@dataclass
class TrainJobSpec:
    """Everything a GPU worker needs to train one job (picklable)."""

    job_id: str
    tier: str
    arrival: float
    deadline: float
    rank: int
    alpha: float
    targets: tuple[str, ...]
    lr: float
    epochs: int
    batch_size: int
    seed: int
    examples: list[TokenizedExample]
    base_model_name: str = "Qwen/Qwen3-0.6B"

    @property
    def total_steps(self) -> int:
        return math.ceil(len(self.examples) / self.batch_size) * self.epochs

    @property
    def total_tokens(self) -> int:
        return sum(ex.length for ex in self.examples) * self.epochs

    @property
    def tokens_per_step(self) -> float:
        return self.total_tokens / max(1, self.total_steps)


class StepPlan:
    """Which examples form optimizer step ``k``.

    Each epoch is an independent seeded permutation of all examples, cut into
    ``ceil(n / batch_size)`` consecutive batches; the last batch of an epoch takes
    the remainder. Total steps = ceil(n / batch_size) * epochs.
    """

    def __init__(self, n_examples: int, batch_size: int, epochs: int, seed: int) -> None:
        if n_examples <= 0 or batch_size <= 0 or epochs <= 0:
            raise ValueError("n_examples, batch_size and epochs must be positive")
        self.n = n_examples
        self.batch_size = batch_size
        self.epochs = epochs
        self.seed = seed
        self.steps_per_epoch = math.ceil(n_examples / batch_size)
        self.total_steps = self.steps_per_epoch * epochs
        self._perms: dict[int, list[int]] = {}

    def _perm(self, epoch: int) -> list[int]:
        perm = self._perms.get(epoch)
        if perm is None:
            perm = list(range(self.n))
            random.Random((self.seed % (1 << 61)) * 1_000_003 + epoch).shuffle(perm)
            self._perms = {epoch: perm}  # only the current epoch is ever needed
        return perm

    def indices(self, step: int) -> list[int]:
        if not 0 <= step < self.total_steps:
            raise IndexError(step)
        epoch, k = divmod(step, self.steps_per_epoch)
        perm = self._perm(epoch)
        return perm[k * self.batch_size : (k + 1) * self.batch_size]
