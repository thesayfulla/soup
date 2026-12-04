"""A baseline-style single-job trainer and the harness-style validation loss.

Approximates the organisers' baseline as described in the brief: one job at a
time, PEFT LoRA (fp32 adapter weights + AdamW states) on an fp16 base, steps of
``batch_size`` padded examples, HF's masked cross-entropy, clip 1.0, constant lr.
The real baseline code is not public; this is our stand-in for A/B comparisons.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from soup_cli.data.loss_mask import build_assistant_only_labels

from app.training.dataset import StepPlan
from app.training.formatting import alpaca_to_messages

PAD = 151643


def build_rows(tokenizer, examples: list[dict], max_len: int) -> list[dict]:
    return [
        build_assistant_only_labels(alpaca_to_messages(e), tokenizer, max_length=max_len)
        for e in examples
    ]


def _batch(rows: list[dict], device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width = max(len(r["input_ids"]) for r in rows)
    ids = torch.full((len(rows), width), PAD, dtype=torch.long)
    att = torch.zeros((len(rows), width), dtype=torch.long)
    lab = torch.full((len(rows), width), -100, dtype=torch.long)
    for b, r in enumerate(rows):
        n = len(r["input_ids"])
        ids[b, :n] = torch.tensor(r["input_ids"])
        att[b, :n] = 1
        lab[b, :n] = torch.tensor(r["labels"])
    return ids.to(device), att.to(device), lab.to(device)


def train_reference(base, tokenizer, body: dict, *, init_state: dict | None = None) -> tuple:
    """Train one job like the baseline. Returns (peft_model, seconds, tokens)."""
    lora, train = body["lora"], body["train"]
    cfg = LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        target_modules=lora["targets"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    torch.manual_seed(train["seed"])
    model = get_peft_model(base, cfg)
    if init_state is not None:
        sd = {
            k.replace(".lora_A.weight", ".lora_A.default.weight").replace(
                ".lora_B.weight", ".lora_B.default.weight"
            ): v
            for k, v in init_state.items()
        }
        model.load_state_dict(sd, strict=False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=train["lr"], betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    rows = build_rows(tokenizer, body["examples"], train["max_len"])
    plan = StepPlan(len(rows), train["batch_size"], train["epochs"], train["seed"])
    dev = next(base.parameters()).device
    torch.cuda.synchronize()
    t0 = time.time()
    tokens = 0
    for step in range(plan.total_steps):
        batch = [rows[i] for i in plan.indices(step)]
        ids, att, lab = _batch(batch, dev)
        tokens += int(att.sum())
        for p in params:
            p.grad = torch.zeros_like(p)
        if (lab[:, 1:] != -100).any():
            out = model(input_ids=ids, attention_mask=att, labels=lab)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
    torch.cuda.synchronize()
    return model, time.time() - t0, tokens


@torch.no_grad()
def validation_loss(model, tokenizer, examples: list[dict], *, max_len: int) -> float:
    """Mean loss per answer token over the examples (harness-style, brief 4.5).

    ``max_len`` must be the job's ``train.max_len``: the harness truncates the
    validation examples exactly like the training ones (``soup_ref.eval_worker``).
    """
    dev = next(model.parameters()).device
    total, count = 0.0, 0
    for row in build_rows(tokenizer, examples, max_len):
        ids = torch.tensor([row["input_ids"]], device=dev)
        lab = torch.tensor(row["labels"][1:], device=dev)
        logits = model(input_ids=ids).logits[0, :-1].float()
        mask = lab != -100
        if mask.any():
            total += torch.nn.functional.cross_entropy(
                logits[mask], lab[mask], reduction="sum"
            ).item()
            count += int(mask.sum())
    return total / max(1, count)


def load_adapter(base, adapter_dir: str | Path):
    return PeftModel.from_pretrained(base, str(adapter_dir))
