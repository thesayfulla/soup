"""Starts one worker per device and pumps their events back to the API process.

``process`` mode (production): each worker is a separate spawned OS process
with its own CUDA context and GIL, so two GPUs never contend for one Python
interpreter. ``thread`` mode runs the identical worker code in threads (tests).
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

import torch

from app.core.config import Settings
from app.training.dataset import TrainJobSpec
from app.workers import protocol as P
from app.workers.gpu_worker import worker_entry

log = logging.getLogger(__name__)


def resolve_devices(spec: str) -> list[str]:
    """``auto`` = every CUDA device. Never silently falls back to CPU: training a
    harness load on CPU misses every deadline, so a missing GPU is a startup error.
    CPU runs (tests, local debugging) must ask for it: ``SOUP_DEVICES=cpu``."""
    if spec == "auto":
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        raise RuntimeError(
            f"no CUDA device visible to torch {torch.__version__} "
            f"(cuda build {torch.version.cuda}); set SOUP_DEVICES=cpu to run on CPU"
        )
    return [d.strip() for d in spec.split(",") if d.strip()]


class WorkerPool:
    def __init__(
        self,
        settings: Settings,
        devices: list[str],
        pad_token_id: int,
        on_event: Callable[[object], None],
    ) -> None:
        self.settings = settings
        self.devices = devices
        self.pad_token_id = pad_token_id
        self.on_event = on_event
        self.mode = settings.worker_mode
        self._handles: list[Any] = []
        self._cmd_qs: list[Any] = []
        self._evt_q: Any = None
        self._ready: dict[int, P.WorkerReady] = {}
        self._dead: set[int] = set()
        self._ready_cv = threading.Condition()
        self._pump: threading.Thread | None = None
        self._stopping = False

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self.mode == "process":
            ctx = mp.get_context("spawn")
            self._evt_q = ctx.Queue()
            for i, dev in enumerate(self.devices):
                cmd_q = ctx.Queue()
                proc = ctx.Process(
                    target=worker_entry,
                    args=(i, dev, self.settings, cmd_q, self._evt_q, self.pad_token_id, True),
                    name=f"worker{i}",
                    daemon=True,
                )
                proc.start()
                self._cmd_qs.append(cmd_q)
                self._handles.append(proc)
        elif self.mode == "thread":
            self._evt_q = queue.Queue()
            for i, dev in enumerate(self.devices):
                cmd_q: queue.Queue = queue.Queue()
                th = threading.Thread(
                    target=worker_entry,
                    args=(i, dev, self.settings, cmd_q, self._evt_q, self.pad_token_id, False),
                    name=f"worker{i}",
                    daemon=True,
                )
                th.start()
                self._cmd_qs.append(cmd_q)
                self._handles.append(th)
        else:
            raise ValueError(f"unknown worker_mode {self.mode!r}")
        self._pump = threading.Thread(target=self._pump_loop, name="event-pump", daemon=True)
        self._pump.start()

    def wait_ready(self, timeout: float) -> dict[int, P.WorkerReady]:
        deadline = time.time() + timeout
        with self._ready_cv:
            while len(self._ready) + len(self._dead) < len(self.devices):
                left = deadline - time.time()
                if left <= 0:
                    raise TimeoutError(f"workers not ready after {timeout}s: {self._ready}")
                self._ready_cv.wait(left)
            if self._dead:
                raise RuntimeError(f"workers {sorted(self._dead)} crashed during startup")
            return dict(self._ready)

    def send(self, worker_id: int, spec: TrainJobSpec) -> None:
        self._cmd_qs[worker_id].put(P.AddJob(spec))

    def stop(self, timeout: float = 10.0) -> None:
        self._stopping = True
        for q in self._cmd_qs:
            q.put(P.Shutdown())
        for h in self._handles:
            h.join(timeout)
            if self.mode == "process" and h.is_alive():
                h.terminate()

    # ------------------------------------------------------------------ events
    def _pump_loop(self) -> None:
        while not self._stopping:
            try:
                evt = self._evt_q.get(timeout=1.0)
            except queue.Empty:
                self._check_alive()
                continue
            if isinstance(evt, P.WorkerReady):
                with self._ready_cv:
                    self._ready[evt.worker_id] = evt
                    self._ready_cv.notify_all()
            elif isinstance(evt, P.WorkerCrashed):
                self._mark_dead(evt.worker_id)
            try:
                self.on_event(evt)
            except Exception:
                log.exception("event handler failed for %r", evt)

    def _check_alive(self) -> None:
        if self.mode != "process":
            return
        for i, proc in enumerate(self._handles):
            if i not in self._dead and not proc.is_alive():
                log.critical("worker %d exited unexpectedly (exitcode %s)", i, proc.exitcode)
                self._mark_dead(i)
                self.on_event(P.WorkerCrashed(i, f"process exited with code {proc.exitcode}"))

    def _mark_dead(self, worker_id: int) -> None:
        with self._ready_cv:
            self._dead.add(worker_id)
            self._ready_cv.notify_all()

    @property
    def ready_info(self) -> dict[int, P.WorkerReady]:
        return dict(self._ready)
