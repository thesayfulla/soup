"""Orchestration in the API process.

Wires together: JobManager (public job state), the tokenizer stage, the global
Scheduler, the WorkerPool and the ArtifactStore. The HTTP layer only calls the
public methods here; it never touches training.

Flow of a job::

    POST -> validate (400) -> JobManager.create (queued) -> tokenizer thread
         -> Scheduler.submit -> WorkerPool.send(device) -> worker trains
    worker events -> handle_event -> JobManager transitions + Scheduler loads
"""

from __future__ import annotations

import itertools
import logging
import queue
import statistics
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.scheduler.policy import TIER_RANK, advisory_deadline
from app.scheduler.scheduler import Scheduler
from app.schemas.job import JobRequest
from app.services.job_manager import JobManager, JobRecord, JobStatus, total_steps_for
from app.storage.artifacts import ArtifactStore
from app.training.dataset import TrainJobSpec
from app.training.formatting import tokenize_example
from app.training.lora import ModuleGeom, adapter_bytes
from app.workers import protocol as P
from app.workers.worker_pool import WorkerPool

log = logging.getLogger(__name__)

# Rough tokens per alpaca example, only for the advisory deadline before tokenisation.
_EST_TOKENS_PER_CHAR = 0.3


class AdapterNotReady(Exception):
    pass


@dataclass
class _Pending:
    record: JobRecord
    request: JobRequest


class JobService:
    def __init__(
        self,
        settings: Settings,
        tokenizer: Any,
        geoms: list[ModuleGeom],
        devices: list[str],
    ) -> None:
        self.settings = settings
        self.tokenizer = tokenizer
        self.geoms = geoms
        self.devices = devices
        self.jobs = JobManager()
        self.store = ArtifactStore(settings.artifacts_dir)
        self.pool = WorkerPool(settings, devices, _pad_id(tokenizer), self.handle_event)
        self.scheduler = Scheduler(
            settings,
            len(devices),
            send=self.pool.send,
            adapter_bytes=lambda s: adapter_bytes(self.geoms, s.rank, s.targets),
        )
        # (tier rank, arrival seq, item): a fast job is tokenised before queued
        # batch jobs (a burst of 50 batch jobs must not delay it); FIFO per tier.
        self._tok_q: queue.PriorityQueue[tuple[int, int, _Pending | None]] = (
            queue.PriorityQueue()
        )
        self._tok_seq = itertools.count()
        self._tok_thread = threading.Thread(
            target=self._tokenize_loop, name="tokenizer", daemon=True
        )
        self._worker_stats: dict[int, dict] = {}
        self._started_at = time.time()
        self.ready_at: float | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self, ready_timeout: float = 600.0) -> None:
        self._tok_thread.start()
        self.pool.start()
        ready = self.pool.wait_ready(ready_timeout)
        self.ready_at = time.time()
        log.info(
            "service ready in %.1fs: %s",
            self.ready_at - self._started_at,
            {i: (r.device, r.info) for i, r in ready.items()},
        )

    def stop(self) -> None:
        self._tok_q.put((len(TIER_RANK), next(self._tok_seq), None))
        self.pool.stop()

    # ------------------------------------------------------------------ API operations
    def submit(self, request: JobRequest) -> tuple[JobRecord, str]:
        now = time.time()
        train = request.train
        chars = sum(
            len(e.instruction) + len(e.input or "") + len(e.output) for e in request.examples
        )
        est_tokens = (
            int(
                min(
                    chars * _EST_TOKENS_PER_CHAR + 30 * len(request.examples),
                    train.max_len * len(request.examples),
                )
            )
            * train.epochs
        )
        record, token = self.jobs.create(
            tier=request.tier,
            total_steps=total_steps_for(len(request.examples), train.batch_size, train.epochs),
            n_examples=len(request.examples),
            rank=request.lora.r,
            deadline=advisory_deadline(
                request.tier,
                now,
                est_tokens,
                baseline_tokens_per_s=self.settings.baseline_tokens_per_s,
                batch_window_s=self.settings.batch_window_s,
                fast_min_deadline_s=self.settings.fast_min_deadline_s,
            ),
            client_job_id=request.job_id,
            now=now,
        )
        rank = TIER_RANK.get(record.tier, 1)
        self._tok_q.put((rank, next(self._tok_seq), _Pending(record, request)))
        return record, token

    def adapter_path(self, record: JobRecord) -> Path:
        if record.status != JobStatus.DONE or record.artifact_dir is None:
            raise AdapterNotReady(record.status.value)
        return Path(record.artifact_dir)

    # ------------------------------------------------------------------ tokenizer stage
    def _tokenize_loop(self) -> None:
        while True:
            _, _, item = self._tok_q.get()
            if item is None:
                return
            try:
                spec = self._build_spec(item.record, item.request)
            except Exception as exc:
                log.exception("tokenisation failed for %s", item.record.job_id)
                self.jobs.mark_failed(item.record.job_id, f"tokenisation failed: {exc}")
                continue
            self.scheduler.submit(spec)

    def _build_spec(self, record: JobRecord, req: JobRequest) -> TrainJobSpec:
        examples = [
            tokenize_example(self.tokenizer, ex.model_dump(), req.train.max_len)
            for ex in req.examples
        ]
        total_tokens = sum(e.length for e in examples) * req.train.epochs
        return TrainJobSpec(
            job_id=record.job_id,
            tier=req.tier,
            arrival=record.created_at,
            deadline=advisory_deadline(
                req.tier,
                record.created_at,
                total_tokens,
                baseline_tokens_per_s=self.settings.baseline_tokens_per_s,
                batch_window_s=self.settings.batch_window_s,
                fast_min_deadline_s=self.settings.fast_min_deadline_s,
            ),
            rank=req.lora.r,
            alpha=req.lora.alpha,
            targets=tuple(req.lora.targets),
            lr=req.train.lr,
            epochs=req.train.epochs,
            batch_size=req.train.batch_size,
            seed=req.train.seed,
            examples=examples,
            base_model_name=self.settings.model_name,
        )

    # ------------------------------------------------------------------ worker events
    def handle_event(self, evt: object) -> None:
        if isinstance(evt, P.JobStarted):
            self.jobs.mark_running(evt.job_id, self.devices[evt.worker_id], evt.at)
        elif isinstance(evt, P.JobProgress):
            self.jobs.update_progress(evt.job_id, evt.done_steps, evt.loss)
            self.scheduler.on_progress(evt.job_id, evt.done_steps)
        elif isinstance(evt, P.JobDone):
            self.jobs.mark_done(evt.job_id, evt.artifact_path, evt.loss, evt.at)
            self.scheduler.on_finished(evt.job_id)
            rec = self.jobs.snapshot(evt.job_id)
            if rec is not None:
                log.info(
                    "job %s done (%s) in %.1fs, final loss %s",
                    rec.job_id,
                    rec.tier,
                    (rec.done_at or 0) - rec.created_at,
                    rec.loss,
                )
        elif isinstance(evt, P.JobFailed):
            self.jobs.mark_failed(evt.job_id, evt.error)
            self.scheduler.on_finished(evt.job_id)
        elif isinstance(evt, P.WorkerStats):
            self._worker_stats[evt.worker_id] = evt.stats
        elif isinstance(evt, P.WorkerCrashed):
            log.critical("worker %d crashed: %s", evt.worker_id, evt.error)
            requeued = self.scheduler.on_device_lost(evt.worker_id)
            if requeued:
                log.warning("requeued %d jobs of worker %d", len(requeued), evt.worker_id)
        elif isinstance(evt, P.WorkerReady):
            pass
        else:
            log.error("unknown event %r", evt)

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        now = time.time()
        records = self.jobs.all_snapshots()
        done = [r for r in records if r.status == JobStatus.DONE and r.done_at]
        by_tier: dict[str, dict] = {}
        for tier in ("fast", "batch"):
            lat = sorted(r.done_at - r.created_at for r in done if r.tier == tier)  # type: ignore[operator]
            by_tier[tier] = {
                "done": len(lat),
                "latency_p50_s": round(statistics.median(lat), 2) if lat else None,
                "latency_p95_s": round(_pct(lat, 0.95), 2) if lat else None,
                "latency_max_s": round(lat[-1], 2) if lat else None,
            }
        return {
            "status": "ready" if self.ready_at else "starting",
            "uptime_s": round(now - self._started_at, 1),
            "ready_s": round(self.ready_at - self._started_at, 1) if self.ready_at else None,
            "jobs": self.jobs.counts(),
            "tiers": by_tier,
            "scheduler": self.scheduler.snapshot(),
            "workers": {str(k): v for k, v in sorted(self._worker_stats.items())},
            "settings": {
                "round_tokens": self.settings.round_tokens,
                "micro_batch_tokens": self.settings.micro_batch_tokens,
                "adapter_memory_gb": self.settings.adapter_memory_gb,
                "lora_compute_dtype": self.settings.lora_compute_dtype,
                "devices": self.devices,
                "worker_mode": self.settings.worker_mode,
            },
        }


def _pct(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    k = min(len(sorted_values) - 1, max(0, round(q * (len(sorted_values) - 1))))
    return sorted_values[k]


def _pad_id(tokenizer: Any) -> int:
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = tokenizer.eos_token_id
    return int(pad)
