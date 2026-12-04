"""Global dispatcher (API process): decides which device trains which job.

Jobs are bound to a device lazily ("late binding"), which keeps both GPUs
balanced without migrating training state:

* **Fast** jobs are dispatched immediately, to the device with the least
  outstanding fast work. The device's round planner then trains them ahead of
  its batch jobs at the next step boundary (preemption without losing state).
* **Batch** jobs wait in a global EDF queue and are handed to a device only
  while that device's in-flight load (sum of tokens-per-step of its unfinished
  jobs) is below ``round_tokens * dispatch_load_factor``, i.e. just enough
  concurrent jobs to fill a shared round, plus memory and count limits. As soon
  as a device frees capacity, the next batch job goes to the least-loaded device.
* A batch job past its window (see ``policy.is_late``) no longer counts towards
  a device's load, so it never blocks the dispatch of a job that can still be
  on time; the queue itself is ordered at dispatch time, not at submit time,
  so lateness is seen as it happens.

The scheduler only tracks loads; it never touches training state.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from app.core.config import Settings
from app.scheduler.policy import is_late, priority_key
from app.scheduler.priority_queue import PriorityQueue
from app.training.dataset import TrainJobSpec

log = logging.getLogger(__name__)


@dataclass
class _Assigned:
    spec: TrainJobSpec
    adapter_bytes: int
    done_steps: int = 0

    @property
    def remaining_tokens(self) -> float:
        frac = self.done_steps / max(1, self.spec.total_steps)
        return self.spec.total_tokens * (1.0 - frac)


@dataclass
class _Device:
    index: int
    alive: bool = True
    jobs: dict[str, _Assigned] = field(default_factory=dict)

    @property
    def step_load(self) -> float:
        return sum(a.spec.tokens_per_step for a in self.jobs.values())

    def live_step_load(self, now: float) -> float:
        """Per-step tokens of the jobs that can still finish on time."""
        return sum(
            a.spec.tokens_per_step
            for a in self.jobs.values()
            if not is_late(a.spec.tier, a.spec.deadline, now)
        )

    @property
    def remaining(self) -> float:
        return sum(a.remaining_tokens for a in self.jobs.values())

    @property
    def fast_remaining(self) -> float:
        return sum(a.remaining_tokens for a in self.jobs.values() if a.spec.tier == "fast")

    @property
    def adapter_bytes(self) -> int:
        return sum(a.adapter_bytes for a in self.jobs.values())


class Scheduler:
    def __init__(
        self,
        settings: Settings,
        n_devices: int,
        send: Callable[[int, TrainJobSpec], None],
        adapter_bytes: Callable[[TrainJobSpec], int],
        clock: Callable[[], float] = time.time,
    ) -> None:
        if n_devices <= 0:
            raise ValueError("need at least one device")
        self.settings = settings
        self._send = send
        self._adapter_bytes = adapter_bytes
        self._clock = clock
        self._devices = [_Device(i) for i in range(n_devices)]
        self._fast: PriorityQueue[TrainJobSpec] = PriorityQueue()
        # Few dozen entries at most: ordered at dispatch time (lateness changes).
        self._batch: list[TrainJobSpec] = []
        self._where: dict[str, int] = {}
        self._lock = threading.RLock()
        self.dispatched = 0

    # ------------------------------------------------------------------ events
    def submit(self, spec: TrainJobSpec) -> None:
        with self._lock:
            self._enqueue(spec)
            self._dispatch()

    def _enqueue(self, spec: TrainJobSpec) -> None:
        if spec.tier == "fast":
            key = priority_key(spec.tier, spec.deadline, spec.total_tokens, spec.arrival)
            self._fast.push(key, spec)
        else:
            self._batch.append(spec)

    def on_progress(self, job_id: str, done_steps: int) -> None:
        with self._lock:
            dev = self._where.get(job_id)
            if dev is None:
                return
            assigned = self._devices[dev].jobs.get(job_id)
            if assigned is not None:
                assigned.done_steps = done_steps
            if self._batch:  # a job may have turned late and freed load capacity
                self._dispatch()

    def on_finished(self, job_id: str) -> None:
        """Job done or failed: release its capacity and dispatch more work."""
        with self._lock:
            dev = self._where.pop(job_id, None)
            if dev is not None:
                self._devices[dev].jobs.pop(job_id, None)
            self._dispatch()

    def on_device_lost(self, index: int) -> list[str]:
        """Requeue the unfinished jobs of a dead worker (they restart from scratch)."""
        with self._lock:
            device = self._devices[index]
            device.alive = False
            lost = list(device.jobs.values())
            device.jobs.clear()
            for a in lost:
                self._where.pop(a.spec.job_id, None)
                self._enqueue(a.spec)
            if any(d.alive for d in self._devices):
                self._dispatch()
            return [a.spec.job_id for a in lost]

    # ------------------------------------------------------------------ policy
    def _dispatch(self) -> None:
        alive = [d for d in self._devices if d.alive]
        if not alive:
            return
        while len(self._fast):
            spec = self._fast.pop()
            device = min(alive, key=lambda d: (d.fast_remaining, d.step_load, d.index))
            self._assign(device, spec)

        target = self.settings.round_tokens * self.settings.dispatch_load_factor
        budget = int(self.settings.adapter_memory_gb * (1 << 30))
        now = self._clock()
        while self._batch:
            spec = min(
                self._batch,
                key=lambda s: priority_key(s.tier, s.deadline, s.total_tokens, s.arrival, now),
            )
            need = self._adapter_bytes(spec)
            candidates = [
                d
                for d in alive
                if not d.jobs
                or (
                    d.live_step_load(now) < target
                    and len(d.jobs) < self.settings.max_jobs_per_worker
                    and d.adapter_bytes + need <= budget
                )
            ]
            if not candidates:
                break
            device = min(candidates, key=lambda d: (d.remaining, d.index))
            self._batch.remove(spec)
            self._assign(device, spec)

    def _assign(self, device: _Device, spec: TrainJobSpec) -> None:
        device.jobs[spec.job_id] = _Assigned(spec, self._adapter_bytes(spec))
        self._where[spec.job_id] = device.index
        self.dispatched += 1
        log.info(
            "dispatch %s (%s, %d steps, %d tok) -> worker %d [load %.0f tok/step, %d jobs]",
            spec.job_id,
            spec.tier,
            spec.total_steps,
            spec.total_tokens,
            device.index,
            device.step_load,
            len(device.jobs),
        )
        self._send(device.index, spec)

    # ------------------------------------------------------------------ introspection
    def snapshot(self) -> dict:
        with self._lock:
            return {
                "pending_fast": len(self._fast),
                "pending_batch": len(self._batch),
                "dispatched": self.dispatched,
                "devices": [
                    {
                        "index": d.index,
                        "alive": d.alive,
                        "jobs": len(d.jobs),
                        "step_load_tokens": round(d.step_load),
                        "remaining_tokens": round(d.remaining),
                        "adapter_mb": round(d.adapter_bytes / 2**20, 1),
                    }
                    for d in self._devices
                ],
            }
