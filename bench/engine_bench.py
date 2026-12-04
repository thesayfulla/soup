"""Engine throughput / memory profile on one GPU (python -m bench.engine_bench).

Measures, on the real Qwen3-0.6B in fp16:
* the baseline-style single-job PEFT loop (tokens/s, s/job),
* the shared multi-LoRA engine with K concurrent jobs (tokens/s, peak memory),
so the speed-up from sharing can be read off directly. Prints JSON lines.
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.core.config import Settings
from app.training.dataset import TrainJobSpec
from app.training.formatting import tokenize_example
from app.training.model import inject_multi_lora, prepare_base_model
from app.training.trainer import JobRuntime, MultiLoRATrainer
from bench.data import ALL_LINEAR, load_pool, sample_user
from bench.reference import train_reference

MODEL = "Qwen/Qwen3-0.6B"


def make_body(rng, pool, n, r=16, bs=8, max_len=512, targets=ALL_LINEAR, epochs=1):
    ex, _ = sample_user(pool, n, rng)
    return {
        "tier": "batch",
        "lora": {"r": r, "alpha": 2 * r, "targets": targets},
        "train": {
            "lr": 2e-4,
            "epochs": epochs,
            "batch_size": bs,
            "max_len": max_len,
            "seed": rng.randrange(2**31),
        },
        "examples": ex,
    }


def spec_from(body, tok, job_id):
    t = body["train"]
    return TrainJobSpec(
        job_id=job_id,
        tier=body["tier"],
        arrival=0.0,
        deadline=0.0,
        rank=body["lora"]["r"],
        alpha=float(body["lora"]["alpha"]),
        targets=tuple(body["lora"]["targets"]),
        lr=t["lr"],
        epochs=t["epochs"],
        batch_size=t["batch_size"],
        seed=t["seed"],
        examples=[tokenize_example(tok, e, t["max_len"]) for e in body["examples"]],
    )


def bench_engine(trainer, specs, round_tokens) -> dict:
    jobs = [JobRuntime.create(s, trainer.settings.init_loss_scale) for s in specs]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    tokens = 0
    rounds = 0
    while not all(j.finished for j in jobs):
        rows, budget = [], round_tokens
        for job in jobs:
            if job.finished or budget <= 0:
                continue
            trainer.materialize(job)
            picked = trainer.plan_rows(job, budget, first=not rows)
            budget -= sum(r.example.length for r in picked)
            rows.extend(picked)
        tokens += sum(r.example.length for r in rows)
        trainer.run_round(rows)
        trainer.finalize_steps(trainer.jobs_with_complete_steps(jobs))
        rounds += 1
    torch.cuda.synchronize()
    dt = time.time() - t0
    for j in jobs:
        j.adapter = None
    return {
        "seconds": round(dt, 2),
        "tokens": tokens,
        "tokens_per_s": round(tokens / dt, 1),
        "s_per_job": round(dt / len(specs), 2),
        "rounds": rounds,
        "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--examples", type=int, default=112)
    p.add_argument("--round-tokens", type=int, nargs="+", default=[8192])
    p.add_argument("--micro-batch-tokens", type=int, nargs="+", default=[4096])
    p.add_argument("--lora-dtype", nargs="+", default=["float16", "float32"])
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--skip-reference", action="store_true")
    args = p.parse_args()

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    tok = AutoTokenizer.from_pretrained(MODEL)
    pool = load_pool(0)
    rng = random.Random(0)
    bodies = [
        make_body(rng, pool, args.examples, r=args.rank, bs=args.batch_size, max_len=args.max_len)
        for _ in range(max(args.concurrency))
    ]

    if not args.skip_reference:
        base = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.float16, attn_implementation="sdpa"
        ).to(dev)
        base.requires_grad_(False)
        times, toks = [], 0
        for body in bodies[:2]:
            model, dt, n = train_reference(base, tok, body)
            times.append(dt)
            toks += n
            model.unload()
        print(
            json.dumps(
                {
                    "bench": "baseline_style_single_job",
                    "s_per_job": round(sum(times) / len(times), 2),
                    "tokens_per_s": round(toks / sum(times), 1),
                }
            ),
            flush=True,
        )
        del base
        torch.cuda.empty_cache()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16, attn_implementation="sdpa"
    )
    model = prepare_base_model(model, dev)
    holder, geoms = inject_multi_lora(model)
    specs = [spec_from(b, tok, f"j{i}") for i, b in enumerate(bodies)]
    for dtype in args.lora_dtype:
        for mbt in args.micro_batch_tokens:
            for rt in args.round_tokens:
                settings = Settings(
                    round_tokens=rt, micro_batch_tokens=mbt, lora_compute_dtype=dtype
                )
                trainer = MultiLoRATrainer(model, holder, geoms, dev, settings, 151643)
                bench_engine(trainer, specs[:1], rt)  # warm-up
                for k in args.concurrency:
                    res = bench_engine(trainer, specs[:k], rt)
                    res.update(
                        bench="engine",
                        concurrency=k,
                        round_tokens=rt,
                        micro_batch_tokens=mbt,
                        lora_dtype=dtype,
                        padding_eff=round(
                            trainer.stats.real_tokens / max(1, trainer.stats.padded_tokens), 3
                        ),
                    )
                    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
