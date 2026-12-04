"""Request schema of POST /v1/jobs.

Bounds are sanity limits (reject nonsense with 400), deliberately wider than the
scenario ranges in the brief so a legitimate job is never rejected.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.config import LORA_TARGET_MODULES

_ALL_LINEAR_ALIASES = {"all-linear", "all_linear", "all"}
_ATTENTION_ALIASES = {"all-attention", "attention"}


class Example(BaseModel):
    model_config = ConfigDict(extra="ignore")

    instruction: str
    input: str | None = ""
    output: str


class LoraSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    r: int = Field(ge=1, le=256)
    alpha: float = Field(gt=0, le=4096)
    targets: list[str] = Field(min_length=1)

    @field_validator("targets", mode="before")
    @classmethod
    def _expand_targets(cls, value: object) -> object:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return value
        expanded: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("targets must be strings")
            name = item.strip()
            if name.lower() in _ALL_LINEAR_ALIASES:
                expanded.extend(LORA_TARGET_MODULES)
            elif name.lower() in _ATTENTION_ALIASES:
                expanded.extend(LORA_TARGET_MODULES[:4])
            else:
                # Accept dotted suffixes such as "self_attn.q_proj".
                expanded.append(name.rsplit(".", 1)[-1])
        unknown = sorted({t for t in expanded if t not in LORA_TARGET_MODULES})
        if unknown:
            raise ValueError(f"unsupported LoRA targets: {unknown}")
        # Canonical module order, no duplicates.
        return [t for t in LORA_TARGET_MODULES if t in set(expanded)]


class TrainSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")

    lr: float = Field(gt=0, le=1.0)
    epochs: int = Field(ge=1, le=20)
    batch_size: int = Field(ge=1, le=1024)
    max_len: int = Field(ge=8, le=8192)
    seed: int


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    job_id: str | None = None  # client-side label only; the service assigns its own id
    tier: Literal["fast", "batch"]
    lora: LoraSpec
    train: TrainSpec
    examples: list[Example] = Field(min_length=1, max_length=10_000)
