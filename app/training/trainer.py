"""Multi-LoRA training engine.

Execution model (per device):

* A *round* trains a set of rows chosen by the worker's scheduling policy. A
  job contributes rows of its **current optimizer step** only.
* The round's rows are sorted by length and cut into micro-batches of at most
  ``micro_batch_tokens`` padded tokens. Each micro-batch is one shared
  forward/backward of the frozen base; inside it, rows are grouped by job so
  every job owns a contiguous row range (``Segment``).
* Right padding + plain causal attention: a real token only attends to earlier
  positions of its own row, which are all real, so padding never affects a
  trained logit. Rows never interact.
* Gradients accumulate in each job's own fp32 buffer across micro-batches and
  rounds. When all rows of a job's step have been processed the step is
  *finalised*: unscale, check finiteness, clip at 1.0 (this job's norm only),
  AdamW. A step with a non-finite gradient (fp16 overflow) is discarded and
  recomputed with a halved loss scale for that job only -- it is never skipped.

Step loss = mean over all answer tokens of the step's examples. Every token of
job j is weighted ``loss_scale_j / N_j`` where ``N_j`` is the number of answer
tokens in the whole step, so the accumulated gradient equals the step-loss
gradient regardless of how the step is split (see ``loss.py``).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field

import torch
from transformers import PreTrainedModel

from app.core.config import Settings
from app.training.dataset import StepPlan, TrainJobSpec
from app.training.formatting import TokenizedExample
from app.training.lora import MAX_GRAD_NORM, AdapterState, ModuleGeom
from app.training.loss import weighted_lm_loss
from app.training.multi_lora import BatchContext, ContextHolder, Segment

log = logging.getLogger(__name__)

def lora_compute_dtype(name: str, device: torch.device) -> torch.dtype:
    """``auto``: fp16 on CUDA (like the baseline's autocast LoRA matmuls), else fp32."""
    if name == "auto":
        return torch.float16 if torch.device(device).type == "cuda" else torch.float32
    return {"float16": torch.float16, "float32": torch.float32}[name]


MAX_OVERFLOW_RETRIES = 12
MIN_LOSS_SCALE = 2.0**-8


@dataclass
class JobRuntime:
    """Training progress of one job on one device."""

    spec: TrainJobSpec
    plan: StepPlan
    loss_scale: float
    adapter: AdapterState | None = None
    step: int = 0  # optimizer steps completed
    step_rows: list[int] = field(default_factory=list)  # examples with answer tokens
    step_tokens: int = 0  # N: answer tokens in the current step
    row_ptr: int = 0  # rows of the current step already back-propagated
    loss_sum: torch.Tensor | None = None  # sum of CE over processed rows (device)
    last_loss: float | None = None
    overflow_retries: int = 0
    overflows_total: int = 0
    started_at: float | None = None

    @classmethod
    def create(cls, spec: TrainJobSpec, loss_scale: float) -> JobRuntime:
        plan = StepPlan(len(spec.examples), spec.batch_size, spec.epochs, spec.seed)
        rt = cls(spec=spec, plan=plan, loss_scale=loss_scale)
        rt._load_step()
        return rt

    @property
    def job_id(self) -> str:
        return self.spec.job_id

    @property
    def finished(self) -> bool:
        return self.step >= self.plan.total_steps

    @property
    def remaining_rows(self) -> list[int]:
        return self.step_rows[self.row_ptr :]

    @property
    def step_complete(self) -> bool:
        return not self.finished and self.row_ptr >= len(self.step_rows)

    def remaining_tokens(self) -> int:
        done_frac = self.step / max(1, self.plan.total_steps)
        return int(self.spec.total_tokens * (1.0 - done_frac))

    def _load_step(self) -> None:
        if self.finished:
            self.step_rows, self.step_tokens = [], 0
            return
        examples = self.spec.examples
        idx = self.plan.indices(self.step)
        self.step_rows = [i for i in idx if examples[i].n_loss_tokens > 0]
        self.step_tokens = sum(examples[i].n_loss_tokens for i in self.step_rows)
        self.row_ptr = 0
        self.loss_sum = None

    def restart_step(self) -> None:
        """Discard partial gradients of the current step and redo it from scratch."""
        if self.adapter is not None:
            self.adapter.zero_grad()
        self.row_ptr = 0
        self.loss_sum = None


@dataclass(frozen=True)
class RowWork:
    job: JobRuntime
    example: TokenizedExample
    weight: float  # loss_scale / N_step


@dataclass
class StepResult:
    job: JobRuntime
    completed: bool  # False: overflow, the step will be recomputed (or the job failed)
    loss: float | None
    error: str | None = None  # set when the job cannot continue


@dataclass
class EngineStats:
    rounds: int = 0
    micro_batches: int = 0
    real_tokens: int = 0
    padded_tokens: int = 0
    loss_tokens: int = 0
    optimizer_steps: int = 0
    overflow_redos: int = 0
    busy_s: float = 0.0


class MultiLoRATrainer:
    def __init__(
        self,
        model: PreTrainedModel,
        holder: ContextHolder,
        geoms: list[ModuleGeom],
        device: torch.device,
        settings: Settings,
        pad_token_id: int,
    ) -> None:
        self.model = model
        self.holder = holder
        self.geoms = geoms
        self.device = device
        self.settings = settings
        self.pad_token_id = pad_token_id
        self.micro_batch_tokens = settings.micro_batch_tokens
        self.lm_weight = model.get_output_embeddings().weight
        self.compute_dtype = lora_compute_dtype(settings.lora_compute_dtype, device)
        self.stats = EngineStats()
        self._pin = device.type == "cuda"

    # ------------------------------------------------------------------ adapters
    def materialize(self, job: JobRuntime) -> None:
        """Create the job's adapter (fresh PEFT-default init) on first use."""
        if job.adapter is None:
            spec = job.spec
            job.adapter = AdapterState(
                job_id=spec.job_id,
                rank=spec.rank,
                alpha=spec.alpha,
                targets=spec.targets,
                geoms=self.geoms,
                seed=spec.seed,
                lr=spec.lr,
                device=self.device,
            )
            job.started_at = time.time()
        else:
            job.adapter.to(self.device)

    # ------------------------------------------------------------------ planning
    @staticmethod
    def plan_rows(job: JobRuntime, budget_tokens: int, first: bool) -> list[RowWork]:
        """Rows of ``job``'s current step that fit into ``budget_tokens``."""
        rows: list[RowWork] = []
        if job.finished or job.step_tokens == 0:
            return rows
        weight = job.loss_scale / job.step_tokens
        used = 0
        examples = job.spec.examples
        for i in job.remaining_rows:
            ex = examples[i]
            if used + ex.length > budget_tokens and (rows or not first):
                break
            rows.append(RowWork(job, ex, weight))
            used += ex.length
            first = False
        return rows

    # ------------------------------------------------------------------ execution
    def run_round(self, rows: list[RowWork]) -> None:
        """Forward/backward all rows; accumulates grads and per-job loss sums.

        On success the rows are committed (each job's row pointer advances). If
        this raises (e.g. CUDA OOM), the caller must ``restart_step()`` every job
        in ``rows`` -- their gradient buffers may hold a partial round.
        """
        if not rows:
            return
        t0 = time.perf_counter()
        for mb in self._micro_batches(rows):
            self._run_micro_batch(mb)
        taken: dict[int, int] = {}
        owners: dict[int, JobRuntime] = {}
        for r in rows:
            key = id(r.job)
            taken[key] = taken.get(key, 0) + 1
            owners[key] = r.job
        for key, n in taken.items():
            owners[key].row_ptr += n
        self.stats.rounds += 1
        self.stats.busy_s += time.perf_counter() - t0

    def _micro_batches(self, rows: list[RowWork]) -> list[list[RowWork]]:
        """Split a round's rows into micro-batches of <= ``micro_batch_tokens`` padded tokens.

        Rows are sorted by length (descending) and cut into contiguous groups that
        minimise ``sum(padded tokens) + micro_batch_overhead_tokens * groups`` (exact
        DP, O(rows x group size)). A greedy fill lets one long row set the padded
        length of many short ones (~35% padding measured on the harness); one more
        micro-batch only costs its fixed launch overhead.
        """
        ordered = sorted(rows, key=lambda r: r.example.length, reverse=True)
        n = len(ordered)
        if n == 0:
            return []
        lens = [r.example.length for r in ordered]
        cap = self.micro_batch_tokens
        c0 = self.settings.micro_batch_overhead_tokens
        best = [0.0] + [math.inf] * n
        cut = [0] * (n + 1)
        for i in range(1, n + 1):  # best split of ordered[:i]; last group is ordered[j:i]
            for j in range(i - 1, -1, -1):
                size = (i - j) * lens[j]  # padded to its longest (first) row
                if size > cap and i - j > 1:
                    break  # j further left: more rows and a longer pad, only bigger
                cost = best[j] + c0 + size
                if cost < best[i]:
                    best[i], cut[i] = cost, j
        batches: list[list[RowWork]] = []
        i = n
        while i > 0:
            batches.append(ordered[cut[i] : i])
            i = cut[i]
        batches.reverse()
        return batches

    def _run_micro_batch(self, rows: list[RowWork]) -> None:
        # Group rows by job (stable) so each job owns a contiguous row range.
        order: dict[str, int] = {}
        for r in rows:
            order.setdefault(r.job.job_id, len(order))
        rows = sorted(rows, key=lambda r: order[r.job.job_id])
        jobs = [None] * len(order)
        for r in rows:
            jobs[order[r.job.job_id]] = r.job

        n_rows = len(rows)
        max_len = max(r.example.length for r in rows)
        ids = torch.full((n_rows, max_len), self.pad_token_id, dtype=torch.long)
        flat_pos: list[int] = []
        targets: list[int] = []
        weights: list[float] = []
        tok_job: list[int] = []
        segments: list[Segment] = []
        seg_start = 0
        for b, r in enumerate(rows):
            ex = r.example
            ids[b, : ex.length] = torch.tensor(ex.input_ids, dtype=torch.long)
            base = b * max_len
            flat_pos.extend(base + p for p in ex.loss_positions)
            targets.extend(ex.targets)
            weights.extend([r.weight] * ex.n_loss_tokens)
            tok_job.extend([order[r.job.job_id]] * ex.n_loss_tokens)
            last = b + 1 == n_rows or rows[b + 1].job is not r.job
            if last:
                assert r.job.adapter is not None
                segments.append(Segment(seg_start, b + 1, r.job.adapter))
                seg_start = b + 1

        dev = self.device
        ids_d = self._to_device(ids)
        pos_d = self._to_device(torch.tensor(flat_pos, dtype=torch.long))
        tgt_d = self._to_device(torch.tensor(targets, dtype=torch.long))
        w_d = self._to_device(torch.tensor(weights, dtype=torch.float32))
        job_d = self._to_device(torch.tensor(tok_job, dtype=torch.long))

        anchor = torch.zeros((), device=dev, requires_grad=True)
        self.holder.ctx = BatchContext(segments, anchor, self.compute_dtype)
        try:
            hidden = self.model.model(input_ids=ids_d, use_cache=False).last_hidden_state
        finally:
            self.holder.ctx = None
        h = hidden.reshape(-1, hidden.shape[-1]).index_select(0, pos_d)
        total, losses = weighted_lm_loss(
            h, self.lm_weight, tgt_d, w_d, self.settings.loss_chunk_tokens
        )
        total.backward()

        sums = torch.zeros(len(jobs), dtype=torch.float32, device=dev)
        sums.index_add_(0, job_d, losses)
        for j, job in enumerate(jobs):
            assert job is not None
            job.loss_sum = sums[j] if job.loss_sum is None else job.loss_sum + sums[j]

        self.stats.micro_batches += 1
        self.stats.real_tokens += sum(r.example.length for r in rows)
        self.stats.padded_tokens += n_rows * max_len
        self.stats.loss_tokens += len(targets)

    def _to_device(self, t: torch.Tensor) -> torch.Tensor:
        if self._pin:
            return t.pin_memory().to(self.device, non_blocking=True)
        return t.to(self.device)

    # ------------------------------------------------------------------ steps
    def finalize_steps(self, jobs: list[JobRuntime]) -> list[StepResult]:
        """Complete the optimizer step of every job whose step rows are all done.

        One host synchronisation for all jobs: their grad norms and loss sums.
        """
        if not jobs:
            return []
        zero = torch.zeros((), device=self.device)
        stats = []
        for job in jobs:
            assert job.adapter is not None
            ls = job.loss_sum if job.loss_sum is not None else zero
            stats.append(torch.stack([job.adapter.grad_norm(), ls.float()]))
        values = torch.stack(stats).tolist()

        results: list[StepResult] = []
        for job, (norm_scaled, loss_sum) in zip(jobs, values, strict=True):
            adapter = job.adapter
            assert adapter is not None
            if not (math.isfinite(norm_scaled) and math.isfinite(loss_sum)):
                results.append(self._handle_overflow(job, norm_scaled, loss_sum))
                continue
            # unscale + clip_grad_norm_(max_norm=1.0) semantics, folded into one multiply
            true_norm = norm_scaled / job.loss_scale
            clip = min(1.0, MAX_GRAD_NORM / (true_norm + 1e-6))
            adapter.apply_step(clip / job.loss_scale)
            loss = loss_sum / job.step_tokens if job.step_tokens > 0 else None
            if loss is not None:
                job.last_loss = loss
            job.step += 1
            job.overflow_retries = 0
            job._load_step()
            self.stats.optimizer_steps += 1
            results.append(StepResult(job, True, loss))
        return results

    def _handle_overflow(self, job: JobRuntime, norm: float, loss_sum: float) -> StepResult:
        """Discard the step's gradient and recompute it with a halved loss scale."""
        job.overflow_retries += 1
        job.overflows_total += 1
        self.stats.overflow_redos += 1
        job.restart_step()
        forward_overflow = not math.isfinite(loss_sum)  # not fixable by the loss scale
        if job.overflow_retries > MAX_OVERFLOW_RETRIES or (
            forward_overflow and job.overflow_retries > 2
        ):
            return StepResult(
                job,
                False,
                None,
                error=f"non-finite loss/gradient persists at step {job.step} "
                f"(loss_sum={loss_sum}, grad_norm={norm})",
            )
        job.loss_scale = max(MIN_LOSS_SCALE, job.loss_scale / 2.0)
        log.warning(
            "job %s step %d: non-finite gradient (norm=%s, loss_sum=%s); "
            "recomputing the step with loss scale %g",
            job.job_id,
            job.step,
            norm,
            loss_sum,
            job.loss_scale,
        )
        return StepResult(job, False, None)

    def jobs_with_complete_steps(self, jobs: list[JobRuntime]) -> list[JobRuntime]:
        return [j for j in jobs if j.step_complete and j.adapter is not None]
