"""Preview of the harness QUALITY gate in a few minutes (Kaggle, GPUs free).

Uses the harness kit's own code end to end, minus HTTP and timing:

1. ``soup_ref.build_scenarios`` with ``reference.json``'s open seed -> the exact jobs
   (examples AND the 32 held-out validation examples) the harness sends;
2. a sample of them is trained with OUR engine, all jobs of a scenario sharing every
   round like in the service, then exported with our PEFT export code;
3. every adapter is scored by ``stand_quality.run_eval`` (= ``soup_ref.eval_worker``:
   PeftModel.from_pretrained, Soup formatting, fp16 autocast);
4. delta = loss - mean of the reference's seed losses, judged by
   ``stand_quality.judge`` with contest.json's tolerances (mean <= +0.01 per scenario,
   max <= +0.10 per adapter).

The service never reads the kit (brief 5.3): this is offline tooling only.

    python -m bench.harness_quality --kit /kaggle/input/<harness-kit> \\
        --per-scenario 8 --out /kaggle/working/hq
    # A/B a setting, e.g. the fp16 loss scale (hypothesis 11):
    python -m bench.harness_quality --kit ... --init-loss-scale 1024 --out /kaggle/working/hq-1024
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch


def _train_group(trainer, specs, round_tokens: int, log) -> tuple[dict, dict]:
    """Shared rounds until every job finishes. Returns (job_id -> JobRuntime, errors)."""
    from app.training.trainer import JobRuntime

    jobs = [JobRuntime.create(s, trainer.settings.init_loss_scale) for s in specs]
    errors: dict[str, str] = {}
    active = list(jobs)
    t0 = time.time()
    while active:
        rows, budget = [], round_tokens
        for job in active:
            if budget <= 0:
                break
            trainer.materialize(job)
            picked = trainer.plan_rows(job, budget, first=not rows)
            budget -= sum(r.example.length for r in picked)
            rows.extend(picked)
        trainer.run_round(rows)
        for res in trainer.finalize_steps(trainer.jobs_with_complete_steps(active)):
            if res.error is not None:
                errors[res.job.job_id] = res.error
                log(f"  FAILED {res.job.job_id}: {res.error}")
        active = [j for j in active if not j.finished and j.job_id not in errors]
    torch.cuda.synchronize()
    log(f"  trained {len(specs)} jobs in {time.time() - t0:.1f}s")
    return {j.job_id: j for j in jobs if j.job_id not in errors}, errors


def main() -> None:  # noqa: C901
    p = argparse.ArgumentParser()
    p.add_argument("--kit", required=True, help="harness kit dir (soup_ref.py, reference.json)")
    p.add_argument("--out", required=True)
    p.add_argument("--per-scenario", type=int, default=8, help="jobs per scenario (0 = all)")
    p.add_argument("--scenarios", default="steady,burst,hetero,tiny")
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--init-loss-scale", type=float, default=None)
    p.add_argument("--round-tokens", type=int, default=None)
    p.add_argument("--micro-batch-tokens", type=int, default=None)
    p.add_argument("--lora-dtype", default=None, choices=["auto", "float32", "float16"])
    args = p.parse_args()

    kit = str(Path(args.kit).resolve())
    sys.path.insert(0, kit)  # spawn children inherit sys.path, so eval workers find it too
    import soup_ref as S  # noqa: E402
    from stand_quality import MAX_TOL, MEAN_TOL, judge, run_eval  # noqa: E402

    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from app.core.config import Settings
    from app.training.export import adapter_config_bytes, adapter_weights_bytes
    from app.training.model import inject_multi_lora, prepare_base_model
    from app.training.trainer import MultiLoRATrainer
    from bench.engine_bench import spec_from

    log = S.log
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref = json.load(open(os.path.join(kit, "reference.json")))
    model_path = snapshot_download(S.MODEL)

    # ---------------------------------------------------------------- jobs
    fit = S.Fitter(model_path)
    sc = S.build_scenarios(S.load_dolly(), fit, False, seed=ref["seed"])
    rng = random.Random(args.sample_seed)
    picked: dict[str, list[dict]] = {}
    for name in args.scenarios.split(","):
        js = [j for j in sc[name] if j["job_id"] in ref["jobs"]]
        if args.per_scenario and len(js) > args.per_scenario:
            js = rng.sample(js, args.per_scenario)
        picked[name] = js
    log("jobs:", {k: len(v) for k, v in picked.items()})

    # ---------------------------------------------------------------- train (ours)
    overrides = {
        k: v
        for k, v in {
            "init_loss_scale": args.init_loss_scale,
            "round_tokens": args.round_tokens,
            "micro_batch_tokens": args.micro_batch_tokens,
            "lora_compute_dtype": args.lora_dtype,
        }.items()
        if v is not None
    }
    settings = Settings.from_env(**overrides)
    log("settings:", {k: getattr(settings, k) for k in
                      ("init_loss_scale", "round_tokens", "micro_batch_tokens",
                       "lora_compute_dtype")})
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float16, attn_implementation="sdpa"
    )
    model = prepare_base_model(model, dev)
    holder, geoms = inject_multi_lora(model)
    trainer = MultiLoRATrainer(model, holder, geoms, dev, settings, tok.pad_token_id)

    adir = out / "adapters"
    items, failed, train_s = [], {}, {}
    for name, js in picked.items():
        log(f"[{name}] training {len(js)} jobs together")
        specs = [spec_from(j, tok, j["job_id"]) for j in js]
        t0 = time.time()
        done, errors = _train_group(trainer, specs, settings.round_tokens, log)
        train_s[name] = round(time.time() - t0, 1)
        failed.update(errors)
        for j in js:
            job = done.get(j["job_id"])
            if job is None:
                continue
            d = adir / j["job_id"]
            d.mkdir(parents=True, exist_ok=True)
            (d / "adapter_config.json").write_bytes(
                adapter_config_bytes(
                    rank=j["lora"]["r"],
                    alpha=float(j["lora"]["alpha"]),
                    targets=tuple(job.spec.targets),
                    base_model_name=S.MODEL,
                )
            )
            (d / "adapter_model.safetensors").write_bytes(
                adapter_weights_bytes(job.adapter.peft_state_dict())
            )
            items.append({"key": j["job_id"], "dir": str(d), "val": j["val"],
                          "max_len": j["train"]["max_len"]})
            job.adapter = None
    overflow_redos = trainer.stats.overflow_redos
    del trainer, model, holder
    torch.cuda.empty_cache()  # the kit's eval wants the GPUs free

    # ---------------------------------------------------------------- evaluate (kit)
    log(f"evaluating {len(items)} adapters with the kit's eval_worker")
    ev = run_eval(items, model_path, str(out), "hq")
    per = {}
    for it in items:
        k, r, rj = it["key"], ev.get(it["key"], {}), ref["jobs"][it["key"]]
        if "loss" not in r:
            per[k] = {"error": r.get("error", "not evaluated")}
            continue
        ref_mean = sum(rj["loss_seeds"]) / len(rj["loss_seeds"])
        per[k] = {"loss": r["loss"], "ref_mean": ref_mean, "delta": r["loss"] - ref_mean,
                  "base_loss": rj["base_loss"]}
    scenario_of = {k: v["scenario"] for k, v in ref["jobs"].items()}
    verdict = judge(per, scenario_of, MEAN_TOL, MAX_TOL, missing=list(failed))
    verdict.update(settings={k: getattr(settings, k) for k in overrides} or "defaults",
                   overflow_redos=overflow_redos, train_s=train_s, failed=failed)
    json.dump(verdict, open(out / "harness_quality.json", "w"), indent=1)
    print("\n| Scenario | n | mean Δ | max Δ | over max | pass |")
    print("|---|---|---|---|---|---|")
    for name, b in verdict["by_scenario"].items():
        md, xd = b["mean_delta"], b["max_delta"]
        print(f"| {name} | {b['n_scored']}/{b['n']} | "
              f"{'—' if md is None else f'{md:+.4f}'} | {'—' if xd is None else f'{xd:+.4f}'} | "
              f"{b['n_over_max']} | {'yes' if b['pass'] else 'NO'} |")
    print(f"\nquality gate (sample): {'PASS' if verdict['pass'] else 'FAIL'}; "
          f"overflow redos {overflow_redos}; failures {verdict['failures'][:10]}")


if __name__ == "__main__":
    main()
