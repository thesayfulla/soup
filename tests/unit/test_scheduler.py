from app.core.config import Settings
from app.scheduler.policy import advisory_deadline, priority_key
from app.scheduler.priority_queue import PriorityQueue
from app.scheduler.scheduler import Scheduler
from app.training.dataset import TrainJobSpec
from app.training.formatting import TokenizedExample


def _spec(job_id, tier="batch", arrival=0.0, n=8, length=100, bs=4, deadline=None):
    ex = TokenizedExample(tuple(range(length)), (length - 2,), (1,))
    return TrainJobSpec(
        job_id=job_id,
        tier=tier,
        arrival=arrival,
        deadline=deadline if deadline is not None else arrival + (60 if tier == "fast" else 360),
        rank=8,
        alpha=16,
        targets=("q_proj",),
        lr=1e-4,
        epochs=1,
        batch_size=bs,
        seed=0,
        examples=[ex] * n,
    )


def test_priority_queue_stable_order():
    q: PriorityQueue[str] = PriorityQueue()
    q.push((1, 5.0), "b1")
    q.push((0, 9.0), "f")
    q.push((1, 5.0), "b2")
    q.push((1, 1.0), "b0")
    assert list(q) == ["f", "b0", "b1", "b2"]
    assert [q.pop() for _ in range(4)] == ["f", "b0", "b1", "b2"]


def test_policy_fast_first_then_edf_then_srpt():
    keys = {
        "batch_early": priority_key("batch", 100.0, 10_000, 0.0),
        "batch_late_small": priority_key("batch", 200.0, 10, 0.0),
        "fast_late": priority_key("fast", 500.0, 10_000, 0.0),
        "batch_early_small": priority_key("batch", 100.0, 500, 0.0),
    }
    order = sorted(keys, key=keys.get)
    assert order == ["fast_late", "batch_early_small", "batch_early", "batch_late_small"]


def test_advisory_deadlines():
    kw = dict(baseline_tokens_per_s=1000.0, batch_window_s=360.0, fast_min_deadline_s=60.0)
    assert advisory_deadline("batch", 10.0, 999_999, **kw) == 370.0
    assert advisory_deadline("fast", 10.0, 5_000, **kw) == 70.0  # 3*5s < 60s
    assert advisory_deadline("fast", 10.0, 50_000, **kw) == 160.0  # 3*50s


class _Recorder:
    def __init__(self):
        self.sent: list[tuple[int, str]] = []

    def __call__(self, dev, spec):
        self.sent.append((dev, spec.job_id))


def _scheduler(n_dev=2, round_tokens=1000, **settings):
    rec = _Recorder()
    s = Settings(round_tokens=round_tokens, dispatch_load_factor=1.0, **settings)
    # Fixed clock: spec deadlines are small numbers, nothing is late at t=0.
    return Scheduler(s, n_dev, rec, adapter_bytes=lambda spec: 1 << 20, clock=lambda: 0.0), rec


def test_fast_jobs_dispatch_immediately_and_balance():
    sched, rec = _scheduler()
    sched.submit(_spec("f1", "fast"))
    sched.submit(_spec("f2", "fast"))
    assert [d for d, _ in rec.sent] == [0, 1]


def test_batch_dispatch_is_load_gated_and_released_on_finish():
    sched, rec = _scheduler()
    # each job: 8 examples x 100 tok, bs 4 -> 400 tok/step; target 1000 -> 3 jobs per device
    for i in range(10):
        sched.submit(_spec(f"b{i}"))
    per_dev = [sum(1 for d, _ in rec.sent if d == k) for k in (0, 1)]
    assert per_dev == [3, 3]
    assert sched.snapshot()["pending_batch"] == 4
    first_dev, first_job = rec.sent[0]
    sched.on_finished(first_job)
    assert len(rec.sent) == 7 and rec.sent[-1][0] == first_dev


def test_batch_edf_and_shortest_first_on_ties():
    # target 300 tok/step: one job (400 tok/step) saturates the device
    sched, rec = _scheduler(n_dev=1, round_tokens=300)
    sched.submit(_spec("big", n=64))  # device empty: always accepted
    sched.submit(_spec("late", arrival=100.0))  # deadline in a later 60 s bucket
    sched.submit(_spec("long", n=32))
    sched.submit(_spec("short", n=4))
    sched.on_finished("big")
    sched.on_finished(rec.sent[-1][1])
    sched.on_finished(rec.sent[-1][1])
    assert [j for _, j in rec.sent] == ["big", "short", "long", "late"]


def test_fast_bypasses_load_gate():
    sched, rec = _scheduler(n_dev=1)
    for i in range(5):
        sched.submit(_spec(f"b{i}"))
    n = len(rec.sent)
    sched.submit(_spec("fast", "fast"))
    assert rec.sent[-1] == (0, "fast") and len(rec.sent) == n + 1


def test_memory_budget_limits_dispatch():
    rec = _Recorder()
    s = Settings(round_tokens=10**9, adapter_memory_gb=3 / 1024)  # 3 MiB
    sched = Scheduler(s, 1, rec, adapter_bytes=lambda spec: 1 << 20)
    for i in range(6):
        sched.submit(_spec(f"b{i}"))
    assert len(rec.sent) == 3


def test_dead_device_requeues_jobs():
    sched, rec = _scheduler()
    sched.submit(_spec("a"))
    sched.submit(_spec("b"))
    dev_of_a = dict((j, d) for d, j in rec.sent)["a"]
    lost = sched.on_device_lost(dev_of_a)
    assert lost == ["a"]
    assert rec.sent[-1] == (1 - dev_of_a, "a")


def test_policy_demotes_late_batch_jobs_only():
    now = 1000.0
    late_batch = priority_key("batch", 500.0, 10, 0.0, now)  # window passed
    ontime_batch = priority_key("batch", 1300.0, 10_000, 900.0, now)
    late_fast = priority_key("fast", 500.0, 10_000, 0.0, now)  # fast: never demoted
    assert late_fast < ontime_batch < late_batch
    # without a clock the order is plain EDF
    assert priority_key("batch", 500.0, 10, 0.0) < priority_key("batch", 1300.0, 10, 900.0)


def test_late_jobs_do_not_block_dispatch_of_on_time_jobs():
    clock = {"t": 0.0}
    rec = _Recorder()
    s = Settings(round_tokens=1000, dispatch_load_factor=1.0)
    sched = Scheduler(s, 1, rec, adapter_bytes=lambda spec: 1 << 20, clock=lambda: clock["t"])
    for i in range(3):  # 400 tok/step each -> 3 saturate the device (target 1000)
        sched.submit(_spec(f"old{i}", arrival=0.0))
    sched.submit(_spec("new", arrival=300.0))
    assert [j for _, j in rec.sent] == ["old0", "old1", "old2"]
    clock["t"] = 400.0  # old jobs' windows (360 s) have passed
    sched.on_progress("old0", 1)
    assert rec.sent[-1] == (0, "new")


def test_on_time_batch_job_dispatched_before_late_one():
    clock = {"t": 0.0}
    rec = _Recorder()
    s = Settings(round_tokens=300, dispatch_load_factor=1.0)
    sched = Scheduler(s, 1, rec, adapter_bytes=lambda spec: 1 << 20, clock=lambda: clock["t"])
    sched.submit(_spec("running", n=64, arrival=390.0))  # device empty: accepted
    sched.submit(_spec("late", arrival=0.0))  # window ends at 360
    sched.submit(_spec("ontime", arrival=380.0))
    clock["t"] = 400.0
    sched.on_finished("running")
    assert rec.sent[1][1] == "ontime"


def test_burst_posted_ms_apart_is_shortest_first():
    # The harness posts a burst "at once"; our receive times differ by milliseconds.
    keys = {
        "long_first": priority_key("batch", 360.000, 9_000, 0.000),
        "mid": priority_key("batch", 360.004, 5_000, 0.004),
        "short_last": priority_key("batch", 360.009, 1_000, 0.009),
    }
    assert sorted(keys, key=keys.get) == ["short_last", "mid", "long_first"]


def test_burst_dispatch_order_is_shortest_first():
    sched, rec = _scheduler(n_dev=1, round_tokens=300)
    sched.submit(_spec("first", n=4))  # device empty: always accepted
    for i, n in enumerate((40, 8, 24)):
        sched.submit(_spec(f"b{n}", n=n, arrival=0.001 * (i + 1)))
    for _ in range(3):
        sched.on_finished(rec.sent[-1][1])
    assert [j for _, j in rec.sent] == ["first", "b8", "b24", "b40"]
