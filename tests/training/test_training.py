"""Training semantics on the tiny model (fp32, CPU)."""

from __future__ import annotations

import tarfile

import pytest
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from app.core.config import Settings
from app.storage.artifacts import ArtifactStore
from app.training.export import adapter_config_bytes, adapter_weights_bytes
from app.training.formatting import tokenize_example
from app.training.multi_lora import BatchContext, Segment
from app.training.trainer import JobRuntime
from tests.conftest import make_examples
from tests.helpers import make_spec, make_trainer, train_jobs_shared

pytestmark = pytest.mark.tokenizer


def test_base_model_stays_frozen(tiny_model_dir, qwen_tokenizer):
    trainer = make_trainer(tiny_model_dir)
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    spec = make_spec(
        qwen_tokenizer,
        make_examples(6, 1),
        job_id="a",
        lr=1e-2,
        targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    )
    train_jobs_shared(trainer, [spec], round_tokens=4096)
    assert all(not p.requires_grad for p in trainer.model.parameters())
    after = trainer.model.state_dict()
    for k, v in before.items():
        assert torch.equal(v, after[k]), k


def test_lora_gets_gradients_and_adamw_updates(tiny_model_dir, qwen_tokenizer):
    trainer = make_trainer(tiny_model_dir)
    spec = make_spec(qwen_tokenizer, make_examples(4, 2), job_id="a", batch_size=4)
    job = JobRuntime.create(spec, 1.0)
    trainer.materialize(job)
    a0 = {k: v.clone() for k, v in job.adapter.A.items()}
    rows = trainer.plan_rows(job, 10_000, first=True)
    trainer.run_round(rows)
    for name in job.adapter.B:
        # B starts at zero, so at step 1 only B receives gradient (dL/dA = s (g B)^T x = 0)
        assert job.adapter.grad_B[name].abs().sum() > 0, name
        assert torch.count_nonzero(job.adapter.grad_A[name]) == 0, name
    (res,) = trainer.finalize_steps(trainer.jobs_with_complete_steps([job]))
    assert res.completed and job.step == 1
    state = job.adapter.optimizer.state[job.adapter.param]
    assert int(state["step"]) == 1 and state["exp_avg"].abs().sum() > 0
    assert torch.count_nonzero(job.adapter.param.grad) == 0  # zeroed after the step
    for name in job.adapter.B:
        assert job.adapter.B[name].abs().sum() > 0  # moved off zero
        # A also moves (weight decay) but only slightly
        assert not torch.equal(job.adapter.A[name], a0[name])


def test_step_loss_is_mean_over_answer_tokens(tiny_model_dir, qwen_tokenizer):
    """First-step loss (B=0 => base model) equals HF's own masked CE on the batch."""
    trainer = make_trainer(tiny_model_dir)
    examples = make_examples(5, 3)
    spec = make_spec(qwen_tokenizer, examples, job_id="a", batch_size=5)
    _, losses = train_jobs_shared(trainer, [spec], round_tokens=10_000)

    base = AutoModelForCausalLM.from_pretrained(tiny_model_dir, dtype=torch.float32)
    total, count = 0.0, 0
    for ex in examples:
        t = tokenize_example(qwen_tokenizer, ex, 256)
        ids = torch.tensor([list(t.input_ids)])
        logits = base(input_ids=ids).logits[0].float()
        ce = torch.nn.functional.cross_entropy(
            logits[list(t.loss_positions)], torch.tensor(t.targets), reduction="sum"
        )
        total += ce.item()
        count += t.n_loss_tokens
    assert losses["a"][0] == pytest.approx(total / count, rel=1e-5)


def test_every_job_trains_from_scratch(tiny_model_dir, qwen_tokenizer):
    trainer = make_trainer(tiny_model_dir)
    ex = make_examples(6, 4)
    first, _ = train_jobs_shared(
        trainer, [make_spec(qwen_tokenizer, ex, job_id="x", seed=9)], round_tokens=4096
    )
    second, _ = train_jobs_shared(
        trainer, [make_spec(qwen_tokenizer, ex, job_id="y", seed=9)], round_tokens=4096
    )
    s1, s2 = first[0].adapter.peft_state_dict(), second[0].adapter.peft_state_dict()
    for k in s1:
        assert torch.equal(s1[k], s2[k])  # same job twice -> same result, no reuse


def test_learning_reduces_loss(tiny_model_dir, qwen_tokenizer):
    trainer = make_trainer(tiny_model_dir)
    spec = make_spec(
        qwen_tokenizer,
        make_examples(4, 5),
        job_id="a",
        batch_size=4,
        epochs=20,
        lr=2e-3,
        rank=8,
        targets=("q_proj", "v_proj", "o_proj", "down_proj"),
    )
    _, losses = train_jobs_shared(trainer, [spec], round_tokens=4096)
    assert len(losses["a"]) == 20
    assert losses["a"][-1] < losses["a"][0] - 0.5


def test_overflow_step_is_recomputed_not_skipped(tiny_model_dir, qwen_tokenizer, monkeypatch):
    trainer = make_trainer(tiny_model_dir, Settings(devices="cpu", init_loss_scale=1024.0))
    spec = make_spec(qwen_tokenizer, make_examples(8, 6), job_id="a", batch_size=4)
    from app.training import lora

    calls = {"n": 0}
    real = lora.AdapterState.grad_norm

    def flaky(self):
        calls["n"] += 1
        return torch.tensor(float("inf")) if calls["n"] == 1 else real(self)

    monkeypatch.setattr(lora.AdapterState, "grad_norm", flaky)
    jobs, losses = train_jobs_shared(trainer, [spec], round_tokens=4096)
    job = jobs[0]
    assert job.step == job.plan.total_steps == 2
    assert len(losses["a"]) == 2
    assert job.overflows_total == 1 and job.loss_scale == 512.0
    assert int(job.adapter.optimizer.state[job.adapter.param]["step"]) == 2


def test_exported_adapter_loads_with_peft_and_matches_engine(
    tiny_model_dir, qwen_tokenizer, tmp_path
):
    trainer = make_trainer(tiny_model_dir)
    spec = make_spec(
        qwen_tokenizer,
        make_examples(6, 7),
        job_id="a",
        lr=5e-3,
        rank=4,
        targets=("q_proj", "v_proj", "gate_proj", "down_proj"),
    )
    jobs, _ = train_jobs_shared(trainer, [spec], round_tokens=4096)
    adapter = jobs[0].adapter
    path = ArtifactStore(tmp_path).write_adapter(
        "a",
        adapter_config_bytes(
            rank=4, alpha=8.0, targets=spec.targets, base_model_name=str(tiny_model_dir)
        ),
        adapter_weights_bytes(adapter.peft_state_dict()),
    )
    out = tmp_path / "unpacked"
    with tarfile.open(path) as tar:
        tar.extractall(out, filter="data")

    base = AutoModelForCausalLM.from_pretrained(tiny_model_dir, dtype=torch.float32)
    peft_model = PeftModel.from_pretrained(base, out)
    peft_model.eval()

    ex = tokenize_example(qwen_tokenizer, make_examples(1, 99)[0], 256)
    ids = torch.tensor([list(ex.input_ids)])
    with torch.no_grad():
        peft_logits = peft_model(input_ids=ids).logits
        # engine forward with the same adapter on the same row
        trainer.holder.ctx = BatchContext([Segment(0, 1, adapter)], torch.zeros(()))
        try:
            hidden = trainer.model.model(input_ids=ids).last_hidden_state
        finally:
            trainer.holder.ctx = None
        ours = trainer.model.lm_head(hidden)
    torch.testing.assert_close(ours, peft_logits, atol=1e-4, rtol=1e-4)
    with peft_model.disable_adapter(), torch.no_grad():
        plain = peft_model(input_ids=ids).logits
    assert (plain - peft_logits).abs().max() > 1e-3  # the adapter actually changes outputs
