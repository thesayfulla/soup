"""Alpaca -> Qwen3 chat formatting, assistant-only labels, and the step plan."""

import math

import pytest
from soup_cli.data.loss_mask import build_assistant_only_labels

from app.training.dataset import StepPlan
from app.training.formatting import alpaca_to_messages, labels_to_example, tokenize_example


def test_alpaca_to_messages_joins_instruction_and_input():
    msgs = alpaca_to_messages({"instruction": "Summarise", "input": "Some text", "output": "Ok"})
    assert msgs == [
        {"role": "user", "content": "Summarise\nSome text"},
        {"role": "assistant", "content": "Ok"},
    ]
    assert alpaca_to_messages({"instruction": "Hi", "input": "", "output": "Yo"})[0] == {
        "role": "user",
        "content": "Hi",
    }
    assert (
        alpaca_to_messages({"instruction": "Hi", "input": None, "output": "Yo"})[0]["content"]
        == "Hi"
    )


def test_extra_fields_do_not_add_a_system_turn():
    msgs = alpaca_to_messages({"instruction": "a", "output": "b", "system": "evil"})
    assert [m["role"] for m in msgs] == ["user", "assistant"]


@pytest.mark.tokenizer
def test_qwen3_template_and_trained_span(qwen_tokenizer):
    ex = {"instruction": "What is 2+2?", "input": "Be brief.", "output": "Four."}
    tok = tokenize_example(qwen_tokenizer, ex, max_len=512)
    full = build_assistant_only_labels(alpaca_to_messages(ex), qwen_tokenizer, max_length=512)
    assert qwen_tokenizer.decode(full["input_ids"]) == (
        "<|im_start|>user\nWhat is 2+2?\nBe brief.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\nFour.<|im_end|>\n"
    )
    # trained tokens: role header, empty think block, answer, <|im_end|> (+ template newline)
    assert qwen_tokenizer.decode(list(tok.targets)) == (
        "<|im_start|>assistant\n<think>\n\n</think>\n\nFour.<|im_end|>\n"
    )
    # shifted form: position t predicts targets; input stops at the last predicting token
    for p, t in zip(tok.loss_positions, tok.targets, strict=True):
        assert full["labels"][p + 1] == t
        assert full["input_ids"][p + 1] == t
    assert tok.length == tok.loss_positions[-1] + 1 == len(full["input_ids"]) - 1
    n_ref = sum(1 for lab in full["labels"][1:] if lab != -100)
    assert tok.n_loss_tokens == n_ref


@pytest.mark.tokenizer
def test_truncation_keeps_prompt_and_can_remove_answer(qwen_tokenizer):
    long_input = " ".join(["word"] * 300)
    ex = {"instruction": "Repeat", "input": long_input, "output": "done"}
    tok = tokenize_example(qwen_tokenizer, ex, max_len=128)
    assert tok.n_loss_tokens == 0 and tok.length == 0  # answer fully truncated
    ex2 = {"instruction": "Repeat", "input": "short", "output": " ".join(["x"] * 400)}
    tok2 = tokenize_example(qwen_tokenizer, ex2, max_len=128)
    assert tok2.length == 127 and tok2.n_loss_tokens > 50  # last kept token is only a target


def test_labels_to_example_manual():
    ids = [10, 11, 12, 13, 14, 15]
    labels = [-100, -100, -100, 13, 14, -100]
    ex = labels_to_example(ids, labels)
    assert ex.loss_positions == (2, 3) and ex.targets == (13, 14)
    assert ex.input_ids == (10, 11, 12, 13)


@pytest.mark.parametrize("n,bs,epochs", [(10, 4, 1), (10, 4, 2), (32, 8, 2), (7, 1, 1), (5, 16, 2)])
def test_step_plan_covers_every_example_each_epoch(n, bs, epochs):
    plan = StepPlan(n, bs, epochs, seed=123)
    assert plan.total_steps == math.ceil(n / bs) * epochs
    steps = [plan.indices(k) for k in range(plan.total_steps)]
    per_epoch = plan.steps_per_epoch
    for e in range(epochs):
        chunk = steps[e * per_epoch : (e + 1) * per_epoch]
        assert sorted(i for s in chunk for i in s) == list(range(n))
        assert all(len(s) == bs for s in chunk[:-1])
        assert len(chunk[-1]) == n - bs * (per_epoch - 1)  # remainder in the last step
    with pytest.raises(IndexError):
        plan.indices(plan.total_steps)


def test_step_plan_depends_only_on_seed():
    a = [StepPlan(20, 3, 2, seed=5).indices(k) for k in range(14)]
    b = [StepPlan(20, 3, 2, seed=5).indices(k) for k in range(14)]
    c = [StepPlan(20, 3, 2, seed=6).indices(k) for k in range(14)]
    assert a == b and a != c
    assert a[:7] != a[7:]  # reshuffled every epoch
