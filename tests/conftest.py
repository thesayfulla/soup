"""Shared fixtures.

CPU tests never download Qwen3-0.6B weights. They use the real Qwen3 tokenizer
(~11 MB, cached by huggingface_hub after the first run) with a tiny randomly
initialised Qwen3 model of the same architecture.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import pytest
import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TOKENIZER_ID = "Qwen/Qwen3-0.6B"


def _load_tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(TOKENIZER_ID)
    except Exception as exc:  # no network and no cache
        pytest.skip(f"Qwen3 tokenizer unavailable: {exc}")


@pytest.fixture(scope="session")
def qwen_tokenizer():
    return _load_tokenizer()


def tiny_qwen3_config(vocab_size: int):
    from transformers import Qwen3Config

    return Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=4096,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        attention_dropout=0.0,
        pad_token_id=151643,
        eos_token_id=151645,
        bos_token_id=151643,
    )


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory, qwen_tokenizer) -> Path:
    """A saved tiny Qwen3 (random weights) + the real tokenizer."""
    from transformers import Qwen3ForCausalLM

    torch.manual_seed(1234)
    model = Qwen3ForCausalLM(tiny_qwen3_config(len(qwen_tokenizer)))
    # Larger-than-default init so the tiny model produces non-trivial gradients.
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                p.normal_(0.0, 0.08)
    out = tmp_path_factory.mktemp("tiny_qwen3")
    model.save_pretrained(out)
    qwen_tokenizer.save_pretrained(out)
    return out


WORDS = [
    "alpha",
    "beta",
    "gamma",
    "delta",
    "river",
    "mountain",
    "cloud",
    "data",
    "model",
    "train",
    "token",
    "adapter",
    "green",
    "blue",
    "fast",
    "slow",
    "quiet",
    "loud",
    "paper",
    "code",
    "stone",
    "light",
    "music",
    "window",
    "garden",
]


def make_examples(n: int, seed: int, *, min_words: int = 3, max_words: int = 40) -> list[dict]:
    rng = random.Random(seed)

    def sentence() -> str:
        return " ".join(rng.choice(WORDS) for _ in range(rng.randint(min_words, max_words)))

    out = []
    for i in range(n):
        out.append(
            {
                "instruction": f"Task {i}: {sentence()}",
                "input": sentence() if rng.random() < 0.5 else "",
                "output": sentence(),
            }
        )
    return out


def job_payload(n: int = 12, *, tier: str = "fast", seed: int = 7, **train) -> dict:
    t = {"lr": 2e-4, "epochs": 1, "batch_size": 4, "max_len": 256, "seed": seed}
    t.update(train)
    return {
        "job_id": "client-label",
        "tier": tier,
        "lora": {"r": 4, "alpha": 8, "targets": ["q_proj", "v_proj"]},
        "train": t,
        "examples": make_examples(n, seed),
    }
