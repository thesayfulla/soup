"""Scheduling policy: pure functions shared by the global dispatcher (API
process) and the per-device round planner (worker process).

* Fast jobs always precede batch jobs.
* Within a tier: earliest deadline first; ties (e.g. a burst of batch jobs all
  arriving together) go to the job with the least remaining work, which
  maximises the number of jobs finished inside a shared window.
"""

from __future__ import annotations

TIER_RANK = {"fast": 0, "batch": 1}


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


def priority_key(
    tier: str, deadline: float, remaining_tokens: int, arrival: float
) -> tuple[int, float, int, float]:
    """Smaller sorts first."""
    return (TIER_RANK.get(tier, 1), round(deadline, 3), remaining_tokens, arrival)
