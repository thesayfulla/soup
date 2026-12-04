"""Test helpers: build engines on the tiny model and an independent PEFT reference."""

from __future__ import annotations

from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from soup_cli.data.loss_mask import build_assistant_only_labels
from transformers import AutoModelForCausalLM

from app.core.config import Settings
from app.training.dataset import StepPlan, TrainJobSpec
from app.training.formatting import alpaca_to_messages, tokenize_example
from app.training.lora import ADAMW_BETAS, ADAMW_EPS, ADAMW_WEIGHT_DECAY, MAX_GRAD_NORM
from app.training.model import inject_multi_lora, prepare_base_model
from app.training.trainer import JobRuntime, MultiLoRATrainer

CPU = torch.device("cpu")
PAD_ID = 151643


def make_spec(
    tokenizer,
    examples: list[dict],
    *,
    job_id: str,
    rank: int = 4,
    targets: tuple[str, ...] = ("q_proj", "v_proj"),
    lr: float = 2e-4,
    epochs: int = 1,
    batch_size: int = 4,
    max_len: int = 256,
    seed: int = 0,
    tier: str = "batch",
) -> TrainJobSpec:
    return TrainJobSpec(
        job_id=job_id,
        tier=tier,
        arrival=0.0,
        deadline=360.0,
        rank=rank,
        alpha=2.0 * rank,
        targets=targets,
        lr=lr,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        examples=[tokenize_example(tokenizer, ex, max_len) for ex in examples],
    )


def make_trainer(model_dir: Path, settings: Settings | None = None) -> MultiLoRATrainer:
    settings = settings or Settings(devices="cpu", init_loss_scale=1.0)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    model = prepare_base_model(model, CPU)
    holder, geoms = inject_multi_lora(model)
    return MultiLoRATrainer(model, holder, geoms, CPU, settings, PAD_ID)


def train_jobs_shared(
    trainer: MultiLoRATrainer, specs: list[TrainJobSpec], round_tokens: int
) -> tuple[list[JobRuntime], dict[str, list[float]]]:
    """Drive the engine like a worker: all unfinished jobs share every round."""
    jobs = [JobRuntime.create(s, trainer.settings.init_loss_scale) for s in specs]
    losses: dict[str, list[float]] = {s.job_id: [] for s in specs}
    for _ in range(100_000):
        if all(j.finished for j in jobs):
            break
        rows = []
        budget = round_tokens
        for job in jobs:
            if job.finished:
                continue
            trainer.materialize(job)
            picked = trainer.plan_rows(job, budget, first=not rows)
            budget -= sum(r.example.length for r in picked)
            rows.extend(picked)
        trainer.run_round(rows)
        for res in trainer.finalize_steps(trainer.jobs_with_complete_steps(jobs)):
            if res.completed and res.loss is not None:
                losses[res.job.job_id].append(res.loss)
    else:
        raise AssertionError("training did not terminate")
    return jobs, losses


def peft_reference(
    model_dir: Path,
    tokenizer,
    examples: list[dict],
    spec: TrainJobSpec,
    init_state: dict[str, torch.Tensor],
    max_len: int,
) -> tuple[dict[str, torch.Tensor], list[float]]:
    """Independent implementation: PEFT LoRA + HF loss + torch AdamW + clip_grad_norm_.

    Uses the full (untrimmed) reference tokenisation, attention masks and HF's own
    shifted cross-entropy, i.e. none of the engine's code paths.
    """
    base = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    cfg = LoraConfig(
        r=spec.rank,
        lora_alpha=int(spec.alpha),
        target_modules=list(spec.targets),
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, cfg)
    sd = {
        k.replace(".lora_A.weight", ".lora_A.default.weight").replace(
            ".lora_B.weight", ".lora_B.default.weight"
        ): v
        for k, v in init_state.items()
    }
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert not [m for m in missing if "lora_" in m]

    built = [
        build_assistant_only_labels(alpaca_to_messages(ex), tokenizer, max_length=max_len)
        for ex in examples
    ]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=spec.lr, betas=ADAMW_BETAS, eps=ADAMW_EPS, weight_decay=ADAMW_WEIGHT_DECAY
    )
    plan = StepPlan(len(examples), spec.batch_size, spec.epochs, spec.seed)
    losses: list[float] = []
    for step in range(plan.total_steps):
        rows = [built[i] for i in plan.indices(step)]
        width = max(len(r["input_ids"]) for r in rows)
        ids = torch.full((len(rows), width), PAD_ID, dtype=torch.long)
        att = torch.zeros((len(rows), width), dtype=torch.long)
        lab = torch.full((len(rows), width), -100, dtype=torch.long)
        for b, r in enumerate(rows):
            n = len(r["input_ids"])
            ids[b, :n] = torch.tensor(r["input_ids"])
            att[b, :n] = 1
            lab[b, :n] = torch.tensor(r["labels"])
        for p in params:
            p.grad = torch.zeros_like(p)
        if (lab[:, 1:] != -100).sum() == 0:
            opt.step()  # no answer token in the step: zero gradient, step still taken
            opt.zero_grad()
            continue
        out = model(input_ids=ids, attention_mask=att, labels=lab)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
        opt.step()
        opt.zero_grad()
        losses.append(out.loss.item())
    state = {
        name.replace(".default", ""): p.detach().clone()
        for name, p in model.named_parameters()
        if "lora_" in name
    }
    return state, losses
