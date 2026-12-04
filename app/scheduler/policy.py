"""Scheduling policy: pure functions shared by the global dispatcher (API
process) and the per-device round planner (worker process).

* Fast jobs always precede batch jobs.
* Within a tier: earliest deadline first, with deadlines compared in
  ``DEADLINE_BUCKET_S`` buckets; ties go to the job with the least remaining
  work. Bucketing matters: the harness's burst posts 50 batch jobs "at once",
  but each one's deadline is set when *we* receive it, a few milliseconds
  apart. Compared exactly, EDF degenerates to FIFO; with buckets the burst is
  shortest-first, which maximises the number of jobs finished inside a common
  window (SPT is optimal for a common deadline).
* A batch job whose window has already passed no longer counts towards the
  score, so it drops behind every batch job that can still make its window
  (otherwise EDF hands the GPU to the most hopeless job first and the misses
  cascade). It still trains on spare capacity and is always delivered.
"""

from __future__ import annotations

import math

TIER_RANK = {"fast": 0, "batch": 1}
# Deadlines within the same bucket count as equal (then shortest remaining first).
# Small next to the 360 s batch window, large next to the spread of a burst's POSTs.
DEADLINE_BUCKET_S = 60.0


def estimated_baseline_s(total_tokens: int, baseline_tokens_per_s: float) -> float:
    return total_tokens / max(1.0, baseline_tokens_per_s)


def advisory_deadline(
    tier: str,
    arrival: float,
    total_tokens: int,
    *,
    baseline_tokens_per_s: float,
    batch_window_s: float,
    fast_min_deadline_s: float,
) -> float:
    """The service's own deadline estimate (the harness computes the real one).

    fast: max(60 s, 3 x estimated baseline time); batch: arrival + 6 minutes.
    """
    if tier == "fast":
        est = estimated_baseline_s(total_tokens, baseline_tokens_per_s)
        return arrival + max(fast_min_deadline_s, 3.0 * est)
    return arrival + batch_window_s


def is_late(tier: str, deadline: float, now: float | None) -> bool:
    """A batch job past its window (fast jobs are never demoted)."""
    return tier != "fast" and now is not None and now > deadline


def priority_key(
    tier: str,
    deadline: float,
    remaining_tokens: float,
    arrival: float,
    now: float | None = None,
) -> tuple[int, int, int, float, float]:
    """Smaller sorts first. ``now=None`` ignores lateness (static ordering)."""
    return (
        TIER_RANK.get(tier, 1),
        int(is_late(tier, deadline, now)),
        math.floor(deadline / DEADLINE_BUCKET_S),
        remaining_tokens,
        arrival,
    )
