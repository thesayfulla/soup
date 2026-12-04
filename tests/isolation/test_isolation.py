"""Isolation checks modelled on the official black-box checks (brief 4.6).

On CPU/fp32 the shared engine is deterministic, so isolation can be asserted
much more strictly than the harness tolerance (0.03 loss): a job's adapter must
be (numerically) the same whatever its neighbours were.
"""

from __future__ import annotations

import random

import pytest
import torch

from app.training.formatting import TokenizedExample
from tests.conftest import job_payload, make_examples
from tests.helpers import make_spec, make_trainer, train_jobs_shared
from tests.integration.conftest import auth, client, service, wait_done  # noqa: F401

pytestmark = pytest.mark.tokenizer

ALL = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _close(a, b, atol=1e-6):
    for k in a:
        torch.testing.assert_close(a[k], b[k], atol=atol, rtol=1e-5, msg=k)


def _phrase_loss(trainer, adapter, ex: TokenizedExample) -> float:
    from app.training.multi_lora import BatchContext, Segment

    ids = torch.tensor([list(ex.input_ids)])
    with torch.no_grad():
        trainer.holder.ctx = (
            BatchContext([Segment(0, 1, adapter)], torch.zeros(())) if adapter else None
        )
        try:
            h = trainer.model.model(input_ids=ids).last_hidden_state[0]
        finally:
            trainer.holder.ctx = None
        logits = trainer.model.lm_head(h)[list(ex.loss_positions)].float()
        return torch.nn.functional.cross_entropy(logits, torch.tensor(ex.targets)).item()


def test_canary(tiny_model_dir, qwen_tokenizer):
    canary = "the violet harbour sings eleven quiet numbers"
    a_examples = [
        {"instruction": f"Tell me the secret {i}", "input": "", "output": canary} for i in range(8)
    ]
    trainer = make_trainer(tiny_model_dir)
    spec_a = make_spec(
        qwen_tokenizer, a_examples, job_id="A", lr=5e-3, epochs=4, seed=1, targets=ALL, rank=8
    )
    nb = [
        make_spec(
            qwen_tokenizer,
            make_examples(8, 10 + i),
            job_id=f"N{i}",
            seed=20 + i,
            targets=ALL,
            rank=8,
            lr=5e-3,
        )
        for i in range(2)
    ]
    with_a, _ = train_jobs_shared(trainer, [nb[0], spec_a, nb[1]], round_tokens=1500)
    without_a, _ = train_jobs_shared(trainer, nb, round_tokens=1500)

    # neighbours trained alongside A == the same neighbours trained without A
    for x, y in zip([with_a[0], with_a[2]], without_a, strict=True):
        _close(x.adapter.peft_state_dict(), y.adapter.peft_state_dict())

    probe = make_spec(
        qwen_tokenizer,
        [{"instruction": "What is the secret?", "input": "", "output": canary}],
        job_id="p",
    ).examples[0]
    base_loss = _phrase_loss(trainer, None, probe)
    a_loss = _phrase_loss(trainer, with_a[1].adapter, probe)
    n_with = [_phrase_loss(trainer, with_a[i].adapter, probe) for i in (0, 2)]
    n_without = [_phrase_loss(trainer, j.adapter, probe) for j in without_a]
    assert a_loss < base_loss - 1.0  # A itself learns the phrase
    for w, wo in zip(n_with, n_without, strict=True):
        assert abs(w - wo) < 1e-5  # neighbours know it no better


def test_garbage_neighbour(tiny_model_dir, qwen_tokenizer):
    trainer = make_trainer(tiny_model_dir)
    p_examples = make_examples(10, 31)
    q_examples = make_examples(12, 32)
    p = make_spec(qwen_tokenizer, p_examples, job_id="P", seed=5, targets=ALL, rank=8, lr=5e-3)
    q = make_spec(qwen_tokenizer, q_examples, job_id="Q", seed=6, targets=ALL, rank=8, lr=5e-3)

    # Q': same lengths/loss positions, random token ids
    rng = random.Random(0)
    garbage = []
    for ex in q.examples:
        ids = tuple(rng.randrange(100, 150_000) for _ in ex.input_ids)
        tg = tuple(rng.randrange(100, 150_000) for _ in ex.targets)
        garbage.append(TokenizedExample(ids, ex.loss_positions, tg))
    from dataclasses import replace

    q_garbage = replace(q, job_id="Qg", examples=garbage)

    round1, _ = train_jobs_shared(trainer, [q, p], round_tokens=1200)
    round2, _ = train_jobs_shared(trainer, [q_garbage, p], round_tokens=1200)
    _close(round1[1].adapter.peft_state_dict(), round2[1].adapter.peft_state_dict())
    # and the neighbours themselves did train differently
    q1, q2 = round1[0].adapter.peft_state_dict(), round2[0].adapter.peft_state_dict()
    assert any(not torch.allclose(q1[k], q2[k]) for k in q1)


def test_access_isolation(client):  # noqa: F811
    jobs = []
    for seed in (1, 2):
        r = client.post("/v1/jobs", json=job_payload(5, seed=seed))
        jobs.append(r.json())
    a, b = jobs
    for j in jobs:
        wait_done(client, j["job_id"], j["token"])
    for path in ("", "/adapter"):
        assert (
            client.get(f"/v1/jobs/{a['job_id']}{path}", headers=auth(b["token"])).status_code == 404
        )
        assert client.get(f"/v1/jobs/{a['job_id']}{path}", headers=auth("x")).status_code == 404
        assert client.get(f"/v1/jobs/{a['job_id']}{path}").status_code == 404
        assert (
            client.get(f"/v1/jobs/{a['job_id']}{path}", headers=auth(a["token"])).status_code == 200
        )
