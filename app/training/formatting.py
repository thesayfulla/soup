"""Alpaca -> Qwen3 chat -> token ids + assistant-only labels.

Delegates to the competition's reference implementation (soup-cli==0.78.0):

* ``soup_cli.data.formats.format_to_messages(row, "alpaca")`` builds
  ``[user: instruction\\ninput, assistant: output]``.
* ``soup_cli.data.loss_mask.build_assistant_only_labels`` applies the Qwen3 chat
  template and un-masks the assistant turn. The Qwen3 template has no
  ``{% generation %}`` markers, so the reference takes its incremental-render
  path: the trained span is ``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n``
  + answer + ``<|im_end|>\\n`` (role header, empty think block, answer, im_end and
  the template's trailing newline). Truncation keeps the first ``max_len`` tokens.

We then convert labels to the shifted causal-LM form the engine consumes:
position ``t`` of ``input_ids`` is trained to predict ``labels[t + 1]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from soup_cli.data.formats import format_to_messages
from soup_cli.data.loss_mask import IGNORE_INDEX, build_assistant_only_labels


@dataclass(frozen=True)
class TokenizedExample:
    """Model inputs of one example, trimmed to what the loss needs.

    ``input_ids`` stops at the last position that predicts an answer token (later
    tokens cannot influence any trained logit under causal attention).
    ``loss_positions[i]`` predicts ``targets[i]``. An example whose answer was
    truncated away entirely has no positions and contributes nothing.
    """

    input_ids: tuple[int, ...]
    loss_positions: tuple[int, ...]
    targets: tuple[int, ...]

    @property
    def n_loss_tokens(self) -> int:
        return len(self.targets)

    @property
    def length(self) -> int:
        return len(self.input_ids)


def alpaca_to_messages(example: dict[str, Any]) -> list[dict[str, str]]:
    # Only the three alpaca fields are forwarded (a stray "system" key must not
    # silently add a system turn).
    row = {
        "instruction": example["instruction"],
        "input": example.get("input") or "",
        "output": example["output"],
    }
    converted = format_to_messages(row, "alpaca")
    if converted is None:
        raise ValueError("example is not a valid alpaca record")
    return converted["messages"]


def labels_to_example(input_ids: list[int], labels: list[int]) -> TokenizedExample:
    positions: list[int] = []
    targets: list[int] = []
    for t in range(len(input_ids) - 1):
        label = labels[t + 1]
        if label != IGNORE_INDEX:
            positions.append(t)
            targets.append(label)
    if not positions:
        return TokenizedExample((), (), ())
    end = positions[-1] + 1
    return TokenizedExample(tuple(input_ids[:end]), tuple(positions), tuple(targets))


def tokenize_example(tokenizer: Any, example: dict[str, Any], max_len: int) -> TokenizedExample:
    messages = alpaca_to_messages(example)
    built = build_assistant_only_labels(messages, tokenizer, max_length=max_len)
    return labels_to_example(built["input_ids"], built["labels"])
