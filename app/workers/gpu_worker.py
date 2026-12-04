"""Device worker: one frozen base model, many jobs, shared training rounds.

The worker owns everything about training on its device: the base model, the
jobs' adapters/optimizers, memory residency and adapter export. It receives
jobs from the global scheduler and reports progress as events.

Round loop:

1. Order unfinished jobs by ``policy.priority_key`` (fast first, then EDF;
   batch jobs already past their window only get the round's leftover budget).
2. Fill a round of at most ``round_tokens`` real tokens with rows of each job's
   current optimizer step, in priority order. A round led by fast jobs takes
   batch rows only up to ``min(fast_fill_tokens, fast tokens)``, so it stays
   short. Jobs that do not fit are paused at their step boundary with
   gradients/optimizer state intact (= preemption).
3. Make the round's adapters resident (offloading paused adapters to CPU RAM if
   the adapter memory budget would be exceeded), run the shared round,
   finalise completed steps, emit events, export finished adapters.
"""

from __future__ import annotations

import logging
import queue
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch

from app.core.config import Settings
from app.core.logging import configure_logging
from app.scheduler.policy import priority_key
from app.storage.artifacts import ArtifactStore
from app.training.attention import efficient_kernel_ok
from app.training.dataset import TrainJobSpec
from app.training.export import adapter_config_bytes, adapter_weights_bytes
from app.training.formatting import TokenizedExample
from app.training.lora import adapter_bytes
from app.training.model import inject_multi_lora, load_base_model, resolve_dtype
from app.training.trainer import EngineStats, JobRuntime, MultiLoRATrainer, RowWork
from app.workers import protocol as P

log = logging.getLogger(__name__)

MAX_JOB_ERRORS = 3
MIN_MICRO_BATCH_TOKENS = 256


class GPUWorker:
    def __init__(
        self,
        worker_id: int,
        device: str,
        settings: Settings,
        cmd_q: Any,
        evt_q: Any,
        pad_token_id: int,
    ) -> None:
        self.worker_id = worker_id
        self.device = torch.device(device)
        self.settings = settings
        self.cmd_q = cmd_q
        self.evt_q = evt_q
        self.pad_token_id = pad_token_id
        self.jobs: dict[str, JobRuntime] = {}
        self.errors: dict[str, int] = {}
        self.store = ArtifactStore(settings.artifacts_dir)
        self.exporter = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"export{worker_id}")
        self.adapter_budget = int(settings.adapter_memory_gb * (1 << 30))
        self.trainer: MultiLoRATrainer | None = None
        self._stop = False
        self._now: float | None = None  # clock of the current round (job lateness)
        self._last_stats = 0.0
        self._started = time.time()
        self.jobs_done = 0
        self.jobs_failed = 0
        self.offloads = 0
        self.oom_events = 0
        self.warmup_tokens_per_s: float | None = None

    # ------------------------------------------------------------------ setup
    def setup(self) -> None:
        t0 = time.time()
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        dtype = resolve_dtype(self.settings.base_dtype, self.device)
        model = load_base_model(
            self.settings.model_source(), self.device, dtype, local_files_only=True
        )
        holder, geoms = inject_multi_lora(model)
        self.trainer = MultiLoRATrainer(
            model, holder, geoms, self.device, self.settings, self.pad_token_id
        )
        load_s = time.time() - t0
        sdpa_ok = efficient_kernel_ok(self.device)  # before warm-up: logged even if it OOMs
        log.info("worker %d: memory-efficient SDPA kernel usable: %s", self.worker_id, sdpa_ok)
        if self.settings.warmup:
            self._warmup()
        info = {
            "dtype": str(dtype),
            "load_s": round(load_s, 2),
            "setup_s": round(time.time() - t0, 2),
            "warmup_tokens_per_s": self.warmup_tokens_per_s,
        }
        if self.device.type == "cuda":
            info["gpu"] = torch.cuda.get_device_name(self.device)
            info["sdpa_mem_efficient"] = sdpa_ok
            info["mem_allocated_mb"] = round(torch.cuda.memory_allocated(self.device) / 2**20)
        log.info("worker %d ready on %s: %s", self.worker_id, self.device, info)
        self.evt_q.put(P.WorkerReady(self.worker_id, str(self.device), info))

    def _warmup(self) -> None:
        """Exercise kernels/allocator on synthetic rows at several lengths."""
        trainer = self.trainer
        assert trainer is not None
        gen = torch.Generator().manual_seed(0)
        examples = []
        for length in (64, 128, 256, 512, 1024, 96, 200, 300):
            ids = torch.randint(100, 20_000, (length,), generator=gen).tolist()
            half = length // 2
            examples.append(
                TokenizedExample(tuple(ids), tuple(range(half, length - 1)), tuple(ids[half + 1 :]))
            )
        spec = TrainJobSpec(
            job_id="__warmup__",
            tier="batch",
            arrival=0.0,
            deadline=0.0,
            rank=16,
            alpha=32.0,
            targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
            lr=1e-4,
            epochs=1,
            batch_size=4,
            seed=0,
            examples=examples,
        )
        job = JobRuntime.create(spec, self.settings.init_loss_scale)
        trainer.materialize(job)
        self._sync()
        t0 = time.perf_counter()
        tokens = 0
        while not job.finished:
            rows = trainer.plan_rows(job, self.settings.round_tokens, first=True)
            tokens += sum(r.example.length for r in rows)
            trainer.run_round(rows)
            trainer.finalize_steps(trainer.jobs_with_complete_steps([job]))
        self._sync()
        elapsed = time.perf_counter() - t0
        self.warmup_tokens_per_s = round(tokens / elapsed, 1) if elapsed > 0 else None
        job.adapter = None
        trainer.stats = EngineStats()  # warmup does not count in service stats
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ main loop
    def run(self) -> None:
        self.setup()
        try:
            while not self._stop:
                self._drain_commands(block=not self.jobs)
                if self._stop:
                    break
                if self.jobs:
                    self._round()
                self._maybe_emit_stats()
        finally:
            self.exporter.shutdown(wait=True)

    def _drain_commands(self, block: bool) -> None:
        try:
            msg = self.cmd_q.get(timeout=0.5) if block else self.cmd_q.get_nowait()
        except queue.Empty:
            return
        while True:
            self._handle(msg)
            try:
                msg = self.cmd_q.get_nowait()
            except queue.Empty:
                return

    def _handle(self, msg: object) -> None:
        if isinstance(msg, P.AddJob):
            job = JobRuntime.create(msg.spec, self.settings.init_loss_scale)
            self.jobs[job.job_id] = job
            log.info(
                "worker %d: accepted %s (%s, %d steps)",
                self.worker_id,
                job.job_id,
                job.spec.tier,
                job.plan.total_steps,
            )
        elif isinstance(msg, P.Shutdown):
            self._stop = True
        else:
            log.error("worker %d: unknown command %r", self.worker_id, msg)

    # ------------------------------------------------------------------ rounds
    def _job_key(self, job: JobRuntime) -> tuple:
        s = job.spec
        return priority_key(s.tier, s.deadline, job.remaining_tokens(), s.arrival, self._now)

    def _job_bytes(self, job: JobRuntime) -> int:
        assert self.trainer is not None
        return adapter_bytes(self.trainer.geoms, job.spec.rank, job.spec.targets)

    def _round(self) -> None:
        trainer = self.trainer
        assert trainer is not None
        self._now = time.time()
        ordered = sorted(self.jobs.values(), key=self._job_key)
        fast_first = bool(ordered) and ordered[0].spec.tier == "fast"
        budget = self.settings.round_tokens
        fast_tokens = 0
        filling = False
        rows: list[RowWork] = []
        participants: list[JobRuntime] = []
        mem = 0
        for job in ordered:
            if fast_first and not filling and job.spec.tier != "fast":
                # Fast round: batch rows only as a small fill, the fast step stays short.
                filling = True
                fill = min(self.settings.fast_fill_tokens, fast_tokens)
                budget = min(budget, max(fill, MIN_MICRO_BATCH_TOKENS))
            if budget <= 0:
                break
            need = self._job_bytes(job)
            if participants and mem + need > self.adapter_budget:
                continue  # does not fit next to higher-priority jobs: paused this round
            if job.step_tokens == 0:
                participants.append(job)  # step without answer tokens: finalise only
                mem += need
                continue
            picked = trainer.plan_rows(job, budget, first=not rows)
            if not picked:
                continue
            used = sum(r.example.length for r in picked)
            rows.extend(picked)
            budget -= used
            if job.spec.tier == "fast":
                fast_tokens += used
            participants.append(job)
            mem += need
        if not participants:
            return

        self._make_resident(participants)
        try:
            trainer.run_round(rows)
        except torch.OutOfMemoryError:
            self._on_oom(participants)
            return
        except Exception as exc:
            log.exception("worker %d: round failed", self.worker_id)
            self._on_round_error(participants, exc)
            return

        results = trainer.finalize_steps(trainer.jobs_with_complete_steps(participants))
        for res in results:
            if res.error is not None:
                self._fail(res.job, res.error)
            elif res.completed:
                self.evt_q.put(
                    P.JobProgress(self.worker_id, res.job.job_id, res.job.step, res.job.last_loss)
                )
        finished = [j for j in participants if j.finished and j.job_id in self.jobs]
        for job in finished:
            self._finish(job)
        if finished:
            self._maybe_emit_stats(force=True)

    def _make_resident(self, participants: list[JobRuntime]) -> None:
        trainer = self.trainer
        assert trainer is not None
        wanted = {j.job_id for j in participants}
        need = sum(
            self._job_bytes(j)
            for j in participants
            if j.adapter is None or j.adapter.device != self.device
        )
        resident = [
            j
            for j in self.jobs.values()
            if j.adapter is not None and j.adapter.device == self.device
        ]
        used = sum(j.adapter.nbytes for j in resident if j.adapter is not None)
        # Offload paused adapters, lowest priority first, until the round fits.
        victims = sorted(
            (j for j in resident if j.job_id not in wanted), key=self._job_key, reverse=True
        )
        for victim in victims:
            if used + need <= self.adapter_budget:
                break
            assert victim.adapter is not None
            victim.adapter.to("cpu")
            used -= victim.adapter.nbytes
            self.offloads += 1
            log.info("worker %d: offloaded paused adapter %s to CPU", self.worker_id, victim.job_id)
        for job in participants:
            first = job.adapter is None
            trainer.materialize(job)
            if first:
                self.evt_q.put(P.JobStarted(self.worker_id, job.job_id, time.time()))

    def _on_oom(self, participants: list[JobRuntime]) -> None:
        trainer = self.trainer
        assert trainer is not None
        self.oom_events += 1
        for job in participants:
            job.restart_step()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        new = max(MIN_MICRO_BATCH_TOKENS, trainer.micro_batch_tokens // 2)
        log.warning(
            "worker %d: CUDA OOM, micro_batch_tokens %d -> %d (steps restarted)",
            self.worker_id,
            trainer.micro_batch_tokens,
            new,
        )
        if new == trainer.micro_batch_tokens:
            for job in participants:
                self._count_error(job, "CUDA out of memory at minimum micro-batch size")
        trainer.micro_batch_tokens = new

    def _on_round_error(self, participants: list[JobRuntime], exc: Exception) -> None:
        msg = f"{type(exc).__name__}: {exc}"
        for job in participants:
            job.restart_step()
            self._count_error(job, msg)

    def _count_error(self, job: JobRuntime, msg: str) -> None:
        self.errors[job.job_id] = self.errors.get(job.job_id, 0) + 1
        if self.errors[job.job_id] >= MAX_JOB_ERRORS:
            self._fail(job, msg)

    def _fail(self, job: JobRuntime, msg: str) -> None:
        log.error("worker %d: job %s FAILED: %s", self.worker_id, job.job_id, msg)
        self.jobs.pop(job.job_id, None)
        job.adapter = None
        self.jobs_failed += 1
        self.evt_q.put(P.JobFailed(self.worker_id, job.job_id, msg))

    # ------------------------------------------------------------------ export
    def _finish(self, job: JobRuntime) -> None:
        assert job.adapter is not None
        state = job.adapter.peft_state_dict()  # CPU copy; GPU memory freed below
        job.adapter = None
        self.jobs.pop(job.job_id, None)
        self.jobs_done += 1
        self.exporter.submit(self._export, job.spec, state, job.last_loss)

    def _export(self, spec: TrainJobSpec, state: dict, loss: float | None) -> None:
        try:
            config = adapter_config_bytes(
                rank=spec.rank,
                alpha=spec.alpha,
                targets=spec.targets,
                base_model_name=spec.base_model_name,
            )
            path = self.store.write_adapter(spec.job_id, config, adapter_weights_bytes(state))
        except Exception as exc:
            log.exception("worker %d: export of %s failed", self.worker_id, spec.job_id)
            self.evt_q.put(P.JobFailed(self.worker_id, spec.job_id, f"export failed: {exc}"))
            return
        self.evt_q.put(P.JobDone(self.worker_id, spec.job_id, str(path), loss, time.time()))

    # ------------------------------------------------------------------ stats
    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _maybe_emit_stats(self, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_stats < self.settings.stats_interval_s:
            return
        self._last_stats = now
        trainer = self.trainer
        assert trainer is not None
        st = trainer.stats
        uptime = now - self._started
        stats: dict[str, Any] = {
            "device": str(self.device),
            "jobs_active": len(self.jobs),
            "jobs_resident": sum(
                1
                for j in self.jobs.values()
                if j.adapter is not None and j.adapter.device == self.device
            ),
            "jobs_done": self.jobs_done,
            "jobs_failed": self.jobs_failed,
            "rounds": st.rounds,
            "micro_batches": st.micro_batches,
            "optimizer_steps": st.optimizer_steps,
            "real_tokens": st.real_tokens,
            "padded_tokens": st.padded_tokens,
            "loss_tokens": st.loss_tokens,
            "padding_efficiency": round(st.real_tokens / st.padded_tokens, 4)
            if st.padded_tokens
            else None,
            "busy_s": round(st.busy_s, 2),
            "busy_fraction": round(st.busy_s / uptime, 4) if uptime > 0 else None,
            "tokens_per_busy_s": round(st.real_tokens / st.busy_s, 1) if st.busy_s else None,
            "overflow_redos": st.overflow_redos,
            "offloads": self.offloads,
            "oom_events": self.oom_events,
            "micro_batch_tokens": trainer.micro_batch_tokens,
            "warmup_tokens_per_s": self.warmup_tokens_per_s,
        }
        if self.device.type == "cuda":
            stats["mem_allocated_mb"] = round(torch.cuda.memory_allocated(self.device) / 2**20)
            stats["mem_reserved_mb"] = round(torch.cuda.memory_reserved(self.device) / 2**20)
            stats["mem_peak_mb"] = round(torch.cuda.max_memory_allocated(self.device) / 2**20)
        self.evt_q.put(P.WorkerStats(self.worker_id, stats))


def worker_entry(
    worker_id: int,
    device: str,
    settings: Settings,
    cmd_q: Any,
    evt_q: Any,
    pad_token_id: int,
    own_process: bool = True,
) -> None:
    """Process/thread target."""
    if own_process:
        configure_logging(settings.log_level, prefix=f"worker{worker_id}")
    try:
        GPUWorker(worker_id, device, settings, cmd_q, evt_q, pad_token_id).run()
    except BaseException as exc:
        log.critical("worker %d crashed:\n%s", worker_id, traceback.format_exc())
        evt_q.put(P.WorkerCrashed(worker_id, f"{type(exc).__name__}: {exc}"))
        raise
