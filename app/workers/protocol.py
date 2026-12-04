"""Messages between the API process and the device workers (all picklable)."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.training.dataset import TrainJobSpec


# ---------------------------------------------------------------- API -> worker
@dataclass
class AddJob:
    spec: TrainJobSpec


@dataclass
class Shutdown:
    pass


# ---------------------------------------------------------------- worker -> API
@dataclass
class WorkerReady:
    worker_id: int
    device: str
    info: dict = field(default_factory=dict)


@dataclass
class JobStarted:
    worker_id: int
    job_id: str
    at: float


@dataclass
class JobProgress:
    worker_id: int
    job_id: str
    done_steps: int
    loss: float | None


@dataclass
class JobDone:
    worker_id: int
    job_id: str
    artifact_path: str
    loss: float | None
    at: float


@dataclass
class JobFailed:
    worker_id: int
    job_id: str
    error: str


@dataclass
class WorkerStats:
    worker_id: int
    stats: dict


@dataclass
class WorkerCrashed:
    worker_id: int
    error: str
