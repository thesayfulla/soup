"""Job generators that mimic the brief's scenarios (section 4.3).

Data: databricks/databricks-dolly-15k (a user = one category + a random sample;
instruction/context/response -> instruction/input/output), the same source the
harness uses per the brief. Falls back to synthetic text when the dataset is not
available (e.g. offline). This is OUR test tooling: the service never reads it.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
QV = ["q_proj", "v_proj"]

# Mean baseline seconds per job and the baseline's on-time jobs per GPU-hour
# (brief table 4.2, open seed) -- used only to ESTIMATE ratios locally.
REFERENCE = {
    "steady": {"mean_baseline_s": 19.0, "per_gpu_hour": 182.0},
    "burst": {"mean_baseline_s": 20.0, "per_gpu_hour": 115.0},
    "mixed": {"mean_baseline_s": 26.0, "per_gpu_hour": 128.0},
    "tiny": {"mean_baseline_s": 12.0, "per_gpu_hour": 303.0},
}


def load_pool(seed: int = 0) -> dict[str, list[dict]]:
    """category -> alpaca examples."""
    try:
        from datasets import load_dataset

        ds = load_dataset("databricks/databricks-dolly-15k", split="train")
        pool: dict[str, list[dict]] = {}
        for row in ds:
            pool.setdefault(row["category"], []).append(
                {
                    "instruction": row["instruction"],
                    "input": row["context"] or "",
                    "output": row["response"],
                }
            )
        return pool
    except Exception as exc:
        print(f"[bench.data] dolly unavailable ({exc}); using synthetic examples")
        return {"synthetic": synthetic_examples(4000, seed)}


def synthetic_examples(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    words = [
        "the",
        "a",
        "model",
        "data",
        "river",
        "cloud",
        "train",
        "green",
        "code",
        "music",
        "light",
        "stone",
        "window",
        "garden",
        "quick",
        "answer",
        "question",
        "explain",
        "why",
        "how",
        "when",
        "list",
        "three",
    ]

    def text(lo: int, hi: int) -> str:
        return " ".join(rng.choice(words) for _ in range(rng.randint(lo, hi)))

    return [
        {
            "instruction": text(5, 30),
            "input": text(0, 120) if rng.random() < 0.4 else "",
            "output": text(5, 150),
        }
        for _ in range(n)
    ]


def sample_user(
    pool: dict[str, list[dict]], n: int, rng: random.Random, n_val: int = 0
) -> tuple[list[dict], list[dict]]:
    cats = [c for c, v in pool.items() if len(v) >= n + n_val]
    cat = rng.choice(cats)
    picked = rng.sample(pool[cat], n + n_val)
    return picked[:n], picked[n:]


@dataclass
class PlannedJob:
    arrival: float
    body: dict
    est_baseline_s: float


def _job(rng, pool, tier, n, r, targets, lr, epochs, bs, max_len) -> dict:
    examples, _ = sample_user(pool, n, rng)
    return {
        "job_id": f"lt-{rng.randrange(10**9)}",
        "tier": tier,
        "lora": {"r": r, "alpha": 2 * r, "targets": targets},
        "train": {
            "lr": lr,
            "epochs": epochs,
            "batch_size": bs,
            "max_len": max_len,
            "seed": rng.randrange(2**31),
        },
        "examples": examples,
    }


def _work(body: dict) -> float:
    """Relative work estimate: characters x epochs (to spread the mean baseline time)."""
    chars = sum(
        len(e["instruction"]) + len(e["input"]) + len(e["output"]) for e in body["examples"]
    )
    return (
        max(1.0, min(chars / 4.0, body["train"]["max_len"] * len(body["examples"])))
        * body["train"]["epochs"]
    )


def scenario(name: str, seed: int = 0, pool: dict | None = None) -> list[PlannedJob]:
    rng = random.Random(seed)
    pool = pool or load_pool(seed)
    ref = REFERENCE[name]
    bodies: list[dict] = []
    arrivals: list[float] = []
    if name == "steady":
        rate = 1.5 * 2.0 / ref["mean_baseline_s"]
        t = 0.0
        for _ in range(40):
            tier = "fast" if rng.random() < 0.30 else "batch"
            bodies.append(
                _job(
                    rng,
                    pool,
                    tier,
                    rng.randint(64, 160),
                    16,
                    ALL_LINEAR,
                    rng.choice([1e-4, 2e-4]),
                    1,
                    8,
                    512,
                )
            )
            arrivals.append(t)
            t += rng.expovariate(rate)
    elif name == "burst":
        for _ in range(50):
            bodies.append(
                _job(
                    rng,
                    pool,
                    "batch",
                    rng.randint(64, 256),
                    16,
                    ALL_LINEAR,
                    rng.choice([1e-4, 2e-4]),
                    1,
                    8,
                    512,
                )
            )
            arrivals.append(0.0)
        for i in range(6):
            bodies.append(
                _job(
                    rng,
                    pool,
                    "fast",
                    rng.randint(64, 256),
                    16,
                    ALL_LINEAR,
                    rng.choice([1e-4, 2e-4]),
                    1,
                    8,
                    512,
                )
            )
            arrivals.append(300.0 * i / 6)
    elif name == "mixed":
        rate = 1.5 * 2.0 / ref["mean_baseline_s"]
        t = 0.0
        for _ in range(30):
            tier = "fast" if rng.random() < 0.25 else "batch"
            max_len = rng.choice([128, 256, 512, 1024])
            bs = rng.choice([4, 8, 16])
            if bs * max_len > 2048:
                bs = 2
            targets = rng.choice([QV, ATTENTION, ALL_LINEAR])
            bodies.append(
                _job(
                    rng,
                    pool,
                    tier,
                    rng.randint(32, 320),
                    rng.choice([4, 8, 16, 32, 64]),
                    targets,
                    rng.choice([1e-4, 2e-4]),
                    rng.randint(1, 2),
                    bs,
                    max_len,
                )
            )
            arrivals.append(t)
            t += rng.expovariate(rate)
    elif name == "tiny":
        rate = 2.0 * 2.0 / ref["mean_baseline_s"]
        t = 0.0
        for _ in range(60):
            tier = "fast" if rng.random() < 0.20 else "batch"
            bodies.append(
                _job(
                    rng,
                    pool,
                    tier,
                    rng.randint(32, 64),
                    rng.choice([8, 16]),
                    ALL_LINEAR,
                    rng.choice([1e-4, 2e-4]),
                    1,
                    rng.choice([1, 2]),
                    256,
                )
            )
            arrivals.append(t)
            t += rng.expovariate(rate)
    else:
        raise ValueError(name)
    works = [_work(b) for b in bodies]
    mean_work = sum(works) / len(works)
    return [
        PlannedJob(a, b, ref["mean_baseline_s"] * w / mean_work)
        for a, b, w in zip(arrivals, bodies, works, strict=True)
    ]


def fast_deadline(est_baseline_s: float) -> float:
    return max(60.0, 3.0 * est_baseline_s)


def geometric_mean(values: list[float]) -> float:
    return math.exp(sum(math.log(max(v, 1e-9)) for v in values) / len(values))
