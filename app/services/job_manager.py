"""Authoritative job registry of the API process.

Owns every job's public state. All mutation goes through methods that hold one
lock and enforce the state machine::

    queued --> running --> done
       \\           \\
        +--> failed  +--> failed

Callers: the HTTP routes (create / read), the tokenizer thread and the worker
event pump (transitions and progress).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from enum import StrEnum

from app.core import security


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


_ALLOWED: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.QUEUED: frozenset({JobStatus.RUNNING, JobStatus.FAILED}),
    JobStatus.RUNNING: frozenset({JobStatus.DONE, JobStatus.FAILED}),
    JobStatus.DONE: frozenset(),
    JobStatus.FAILED: frozenset(),
}


class InvalidTransition(RuntimeError):
    pass


@dataclass
class JobRecord:
    job_id: str
    token_hash: str
    tier: str
    created_at: float
    deadline: float
    total_steps: int
    n_examples: int
    rank: int
    client_job_id: str | None = None
    status: JobStatus = JobStatus.QUEUED
    done_steps: int = 0
    loss: float | None = None
    started_at: float | None = None
    done_at: float | None = None
    device: str | None = None
    artifact_dir: str | None = None
    error: str | None = None
    history: list[tuple[float, str]] = field(default_factory=list)


def total_steps_for(n_examples: int, batch_size: int, epochs: int) -> int:
    return math.ceil(n_examples / batch_size) * epochs


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ create
    def create(
        self,
        *,
        tier: str,
        total_steps: int,
        n_examples: int,
        rank: int,
        deadline: float,
        client_job_id: str | None = None,
        now: float | None = None,
    ) -> tuple[JobRecord, str]:
        """Register a new job. Returns the record and the plaintext token (shown once)."""
        token = security.new_token()
        created = time.time() if now is None else now
        with self._lock:
            job_id = security.new_job_id()
            while job_id in self._jobs:  # astronomically unlikely
                job_id = security.new_job_id()
            record = JobRecord(
                job_id=job_id,
                token_hash=security.hash_token(token),
                tier=tier,
                created_at=created,
                deadline=deadline,
                total_steps=total_steps,
                n_examples=n_examples,
                rank=rank,
                client_job_id=client_job_id,
            )
            record.history.append((created, JobStatus.QUEUED.value))
            self._jobs[job_id] = record
        return record, token

    # ------------------------------------------------------------------ read
    def authorize(self, job_id: str, token: str | None) -> JobRecord | None:
        """Return the job only if ``token`` belongs to it. Never reveals existence."""
        with self._lock:
            record = self._jobs.get(job_id)
            digest = record.token_hash if record is not None else None
            snap = _copy(record) if record is not None else None
        if not security.verify_token(token, digest):
            return None
        return snap

    def snapshot(self, job_id: str) -> JobRecord | None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            return _copy(record)

    def all_snapshots(self) -> list[JobRecord]:
        with self._lock:
            return [_copy(r) for r in self._jobs.values()]

    # ------------------------------------------------------------------ transitions
    def mark_running(self, job_id: str, device: str, at: float | None = None) -> None:
        with self._lock:
            record = self._jobs[job_id]
            if record.status == JobStatus.RUNNING:
                return
            self._transition(record, JobStatus.RUNNING, at)
            record.device = device
            record.started_at = record.history[-1][0]

    def update_progress(self, job_id: str, done_steps: int, loss: float | None) -> None:
        with self._lock:
            record = self._jobs[job_id]
            if record.status not in (JobStatus.QUEUED, JobStatus.RUNNING):
                return
            record.done_steps = max(record.done_steps, min(done_steps, record.total_steps))
            if loss is not None and math.isfinite(loss):
                record.loss = float(loss)

    def mark_done(
        self, job_id: str, artifact_dir: str, loss: float | None, at: float | None = None
    ) -> None:
        with self._lock:
            record = self._jobs[job_id]
            self._transition(record, JobStatus.DONE, at)
            record.done_steps = record.total_steps
            record.artifact_dir = artifact_dir
            if loss is not None and math.isfinite(loss):
                record.loss = float(loss)
            record.done_at = record.history[-1][0]

    def mark_failed(self, job_id: str, error: str, at: float | None = None) -> None:
        with self._lock:
            record = self._jobs[job_id]
            if record.status in (JobStatus.DONE, JobStatus.FAILED):
                return
            self._transition(record, JobStatus.FAILED, at)
            record.error = error

    def counts(self) -> dict[str, int]:
        with self._lock:
            out = {s.value: 0 for s in JobStatus}
            for record in self._jobs.values():
                out[record.status.value] += 1
            return out

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _transition(record: JobRecord, new: JobStatus, at: float | None) -> None:
        if new not in _ALLOWED[record.status]:
            raise InvalidTransition(f"{record.job_id}: {record.status} -> {new}")
        record.status = new
        record.history.append((time.time() if at is None else at, new.value))


def _copy(record: JobRecord) -> JobRecord:
    return JobRecord(**{**record.__dict__, "history": list(record.history)})
