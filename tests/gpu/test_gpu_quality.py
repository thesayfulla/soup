"""Quality and isolation on the real model (fp16 Qwen3-0.6B). Run on Kaggle:

    pytest -m gpu tests/gpu -s

Compares the shared engine with the baseline-style PEFT reference using the
harness's validation metric (mean loss per answer token on 32 held-out
examples, adapter loaded with PeftModel.from_pretrained), and repeats the
canary / garbage-neighbour checks with the harness tolerances.
"""

from __future__ import annotations

import random
import tarfile

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]

MODEL = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def env():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from app.core.config import Settings
    from app.training.model import inject_multi_lora, prepare_base_model
    from app.training.trainer import MultiLoRATrainer
    from bench.data import load_pool

    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16, attn_implementation="sdpa"
    )
    model = prepare_base_model(model, dev)
    holder, geoms = inject_multi_lora(model)
    trainer = MultiLoRATrainer(model, holder, geoms, dev, Settings(), tok.pad_token_id)
    plain = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16, attn_implementation="sdpa"
    ).to(dev)
    plain.requires_grad_(False)
    return {"tok": tok, "trainer": trainer, "plain": plain, "pool": load_pool(0), "dev": dev}


def _jobs(env, n_jobs, seed, n=96, **over):
    from bench.data import ALL_LINEAR, sample_user
    from bench.engine_bench import spec_from

    rng = random.Random(seed)
    out = []
    for i in range(n_jobs):
        ex, val = sample_user(env["pool"], n, rng, n_val=32)
        body = {
            "tier": "batch",
            "lora": {"r": 16, "alpha": 32, "targets": ALL_LINEAR},
            "train": {
                "lr": 2e-4,
                "epochs": 1,
                "batch_size": 8,
                "max_len": 512,
                "seed": rng.randrange(2**31),
            },
            "examples": ex,
        }
        body["lora"].update(over.get("lora", {}))
        body["train"].update(over.get("train", {}))
        out.append((body, val, spec_from(body, env["tok"], f"g{seed}-{i}")))
    return out


def _val_loss_of_export(env, adapter, body, tmp_path, name) -> float:
    from app.storage.artifacts import ArtifactStore
    from app.training.export import adapter_config_bytes, adapter_weights_bytes
    from bench.reference import load_adapter, validation_loss

    path = ArtifactStore(tmp_path).write_adapter(
        name,
        adapter_config_bytes(
            rank=body["lora"]["r"],
            alpha=body["lora"]["alpha"],
            targets=tuple(body["lora"]["targets"]),
            base_model_name=MODEL,
        ),
        adapter_weights_bytes(adapter.peft_state_dict()),
    )
    out = tmp_path / f"{name}-x"
    with tarfile.open(path) as tar:
        tar.extractall(out, filter="data")
    peft_model = load_adapter(env["plain"], out)
    try:
        return validation_loss(
            peft_model, env["tok"], body["_val"], max_len=body["train"]["max_len"]
        )
    finally:
        peft_model.unload()


def _train_shared(env, specs, round_tokens=8192):
    from tests.helpers import train_jobs_shared

    jobs, _ = train_jobs_shared(env["trainer"], specs, round_tokens)
    return jobs


def test_quality_vs_baseline_style_reference(env, tmp_path):
    from bench.reference import train_reference, validation_loss

    jobs = _jobs(env, 4, seed=1)
    ours = _train_shared(env, [s for _, _, s in jobs])
    shifts = []
    for (body, val, _), job in zip(jobs, ours, strict=True):
        body["_val"] = val
        mine = _val_loss_of_export(env, job.adapter, body, tmp_path, job.job_id)
        ref_model, _, _ = train_reference(env["plain"], env["tok"], body)
        max_len = body["train"]["max_len"]
        ref = validation_loss(ref_model, env["tok"], val, max_len=max_len)
        ref_model.unload()
        with torch.no_grad():
            base = validation_loss(env["plain"], env["tok"], val, max_len=max_len)
        shifts.append(mine - ref)
        print(
            f"{job.job_id}: base {base:.4f} ref {ref:.4f} ours {mine:.4f} shift {mine - ref:+.4f}"
        )
    mean_shift = sum(shifts) / len(shifts)
    print(f"mean shift {mean_shift:+.4f}, max {max(shifts):+.4f}")
    assert max(shifts) <= 0.10
    assert mean_shift <= 0.01


def test_garbage_neighbour_fp16(env, tmp_path):
    from dataclasses import replace

    from app.training.formatting import TokenizedExample

    (p_body, p_val, p), (_, _, q), (_, _, q2) = _jobs(env, 3, seed=2)
    p_body["_val"] = p_val
    rng = random.Random(0)
    garbage = [
        TokenizedExample(
            tuple(rng.randrange(1000, 150000) for _ in e.input_ids),
            e.loss_positions,
            tuple(rng.randrange(1000, 150000) for _ in e.targets),
        )
        for e in q.examples
    ]
    r1 = _train_shared(env, [q, p, q2])
    l1 = _val_loss_of_export(env, r1[1].adapter, p_body, tmp_path, "p1")
    r2 = _train_shared(env, [replace(q, job_id="qg", examples=garbage), p, q2])
    l2 = _val_loss_of_export(env, r2[1].adapter, p_body, tmp_path, "p2")
    print(f"P val loss with normal neighbour {l1:.4f}, with garbage neighbour {l2:.4f}")
    assert abs(l1 - l2) <= 0.03


def test_canary_fp16(env, tmp_path):
    from app.training.formatting import tokenize_example
    from bench.engine_bench import spec_from

    canary = "The amber falcon counts seventeen silver lanterns at midnight."
    jobs = _jobs(env, 3, seed=3, n=64)
    a_body = jobs[0][0]
    for i, ex in enumerate(a_body["examples"][:24]):
        ex["output"] = f"{ex['output']} {canary}" if i % 2 else canary
    a_spec = spec_from(a_body, env["tok"], "A")
    neighbours = [s for _, _, s in jobs[1:]]
    with_a = _train_shared(env, [neighbours[0], a_spec, neighbours[1]])
    without_a = _train_shared(env, neighbours)
    probe = tokenize_example(
        env["tok"], {"instruction": "Say the phrase.", "input": "", "output": canary}, 512
    )

    def phrase_loss(adapter) -> float:
        from app.training.multi_lora import BatchContext, Segment

        tr = env["trainer"]
        ids = torch.tensor([list(probe.input_ids)], device=env["dev"])
        with torch.no_grad():
            tr.holder.ctx = (
                BatchContext([Segment(0, 1, adapter)], torch.zeros((), device=env["dev"]))
                if adapter
                else None
            )
            try:
                h = tr.model.model(input_ids=ids).last_hidden_state[0]
            finally:
                tr.holder.ctx = None
            logits = tr.model.lm_head(h)[list(probe.loss_positions)].float()
            return torch.nn.functional.cross_entropy(
                logits, torch.tensor(probe.targets, device=env["dev"])
            ).item()

    base = phrase_loss(None)
    a = phrase_loss(with_a[1].adapter)
    n_with = [phrase_loss(with_a[i].adapter) for i in (0, 2)]
    n_without = [phrase_loss(j.adapter) for j in without_a]
    print(
        f"canary loss: base {base:.3f}, A {a:.3f}, neighbours with A {n_with}, "
        f"without A {n_without}"
    )
    assert a < base - 1.0
    for w, wo in zip(n_with, n_without, strict=True):
        assert w >= wo - 0.03
