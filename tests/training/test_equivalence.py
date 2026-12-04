"""Shared multi-LoRA training == independent per-adapter training.

The reference is an independent implementation (PEFT LoRA layers, HF's own
shifted cross-entropy with attention masks, ``clip_grad_norm_`` and AdamW). Both
run in fp32 on CPU from identical initial adapter weights, so any difference in
the loss mask, step-loss normalisation, gradient accumulation, isolation,
clipping or optimizer would show up as a mismatch.
"""

from __future__ import annotations

import pytest
import torch

from app.core.config import Settings
from app.training.lora import AdapterState
from tests.conftest import make_examples
from tests.helpers import make_spec, make_trainer, peft_reference, train_jobs_shared

pytestmark = pytest.mark.slow


def _init_state(trainer, spec):
    return AdapterState(
        job_id="init",
        rank=spec.rank,
        alpha=spec.alpha,
        targets=spec.targets,
        geoms=trainer.geoms,
        seed=spec.seed,
        lr=spec.lr,
        device="cpu",
    ).peft_state_dict()


def _assert_close(a: dict, b: dict, atol: float = 2e-6, rtol: float = 2e-4) -> None:
    assert a.keys() == b.keys()
    for k in a:
        torch.testing.assert_close(a[k], b[k], atol=atol, rtol=rtol, msg=k)


@pytest.mark.parametrize("micro_batch_tokens", [4096, 96])
def test_shared_training_matches_independent_peft_reference(
    tiny_model_dir, qwen_tokenizer, micro_batch_tokens
):
    # micro_batch_tokens=96 forces every step to be split over several
    # micro-batches and rounds (gradient accumulation path).
    settings = Settings(devices="cpu", init_loss_scale=1.0, micro_batch_tokens=micro_batch_tokens)
    trainer = make_trainer(tiny_model_dir, settings)
    jobs_def = [
        # heterogeneous: ranks, targets, batch sizes (incl. partial last batch), epochs, max_len
        dict(
            job_id="a",
            rank=4,
            targets=("q_proj", "v_proj"),
            batch_size=3,
            epochs=2,
            seed=11,
            max_len=256,
            lr=2e-4,
            n=7,
        ),
        dict(
            job_id="b",
            rank=8,
            targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
            batch_size=4,
            epochs=1,
            seed=22,
            max_len=64,
            lr=1e-4,
            n=9,
        ),
        dict(
            job_id="c",
            rank=2,
            targets=("o_proj", "down_proj"),
            batch_size=1,
            epochs=1,
            seed=33,
            max_len=128,
            lr=2e-4,
            n=4,
        ),
    ]
    examples = {d["job_id"]: make_examples(d["n"], seed=d["seed"]) for d in jobs_def}
    specs = []
    for d in jobs_def:
        d = dict(d)
        n = d.pop("n")
        assert len(examples[d["job_id"]]) == n
        specs.append(make_spec(qwen_tokenizer, examples[d["job_id"]], **d))

    inits = {s.job_id: _init_state(trainer, s) for s in specs}
    jobs, losses = train_jobs_shared(trainer, specs, round_tokens=300)
    assert all(j.finished for j in jobs)

    for job, d in zip(jobs, jobs_def, strict=True):
        assert job.step == job.plan.total_steps
        ref_state, ref_losses = peft_reference(
            tiny_model_dir,
            qwen_tokenizer,
            examples[job.job_id],
            job.spec,
            inits[job.job_id],
            d["max_len"],
        )
        ours = job.adapter.peft_state_dict()
        # the adapter really trained
        assert any(not torch.equal(ours[k], inits[job.job_id][k]) for k in ours)
        _assert_close(ours, ref_state)
        assert losses[job.job_id] == pytest.approx(ref_losses, rel=1e-4, abs=1e-5)


def test_shared_equals_alone(tiny_model_dir, qwen_tokenizer):
    """A job trained next to neighbours ends bit-for-bit close to the same job alone."""
    trainer = make_trainer(tiny_model_dir)
    p = make_spec(qwen_tokenizer, make_examples(8, 5), job_id="p", seed=5, batch_size=2)
    n1 = make_spec(qwen_tokenizer, make_examples(10, 6), job_id="n1", seed=6, rank=8)
    n2 = make_spec(qwen_tokenizer, make_examples(5, 7), job_id="n2", seed=7, batch_size=5)
    alone, _ = train_jobs_shared(trainer, [p], round_tokens=10_000)
    shared, _ = train_jobs_shared(trainer, [n1, p, n2], round_tokens=10_000)
    _assert_close(
        alone[0].adapter.peft_state_dict(),
        shared[1].adapter.peft_state_dict(),
        atol=1e-6,
        rtol=1e-5,
    )
